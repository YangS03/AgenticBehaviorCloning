"""MuJoCo-Warp (GPU) backend for the yam-screw scene: the per-step task logic of logic.py as one Warp kernel, and a
drop-in replacement of the physics loop of control.Control.sim, so that the CPU expert runs closed-loop on GPU physics.

    python expert.py 0 nominal --gpu          # the expert on MJWarp, world 0
    gpu.Sim(m, d, info, nworld=N)             # N worlds: .ctrl (device), .block(n), .pull(d, logic, world)
    gpu.Sim(m, d, info, nworld=N, scenes=[params.sample(rng_i) for i in range(N)])    # one random scene per world
    sim.reset(worlds, scenes)                 # new draws in some worlds, from their start state; no recompile

Per control tick: the expert's joint_target waypoints -> device, then one CUDA graph: control.Stack.command (the
waypoints ramped over the tick), DEC x (stack substep: interpolation -> ctrl, gravity feed-forward; logic kernel;
mjw.step), then world 0 comes back to the
CPU MjData (qpos, qvel, ctrl, eq_active, time, logic state; mj_forward) for the expert's kinematics and checks.
The contact and constraint buffers are sized by params.NCONMAX / params.NJMAX (per world).
"""
import copy
import dataclasses
import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src.math import quat_to_mat

import params as P
import scene as S

wp.config.quiet = True
# Contacts on MJWarp (README, GPU): pairs with a sphere or capsule are analytic or run GJK on the bare segment, and
# resolve any depth. Other convex pairs go through EPA, whose start polytope (mujoco_warp collision_gjk.py, _polytope2/3)
# is dropped when one of its faces is closer than sqrt(MIN_DIST2) = 10 um to the origin (a constant, not an option;
# ccd_tolerance and ccd_iterations do not change it). A shallow flat contact of a cylinder geom (end on a cylinder,
# side on a box or mesh) is then not reported below 10 to 20 um, where MuJoCo C reports 0.01 um; meshes and boxes are
# reported. So the scene has no such pair: the plug is a sphere top under a disc at the screw tip, the other round
# parts are prisms (scene._cylinders).
# GAP (detection gap, margin 0) is kept for experiments; it only turns "no contact" into a contact at dist 0.
GAP = 0.0
BTN_ON, MAG_RANGE, LEAD = P.BTN_ON, P.MAG_RANGE, P.LEAD
ENGAGE_FORCE, ENGAGE_TILT_DEG, ENGAGE_SPIN, ENGAGE_PHASE_DEG = P.ENGAGE_FORCE, P.ENGAGE_TILT_DEG, P.ENGAGE_SPIN, P.ENGAGE_PHASE_DEG
# a restart (Sim.reset) writes these Data arrays per world
STATE = ('time', 'qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied', 'eq_active', 'mocap_pos',
         'mocap_quat', 'sensordata')
FRAMES = ('x', 'geom_x', 'site_x', 'cam_x', 'light_x')


def _state_fields(dd, d, nworld):
    """What a restart sets per world from the CPU start state: the state (STATE) and the frames (FRAMES: body, geom,
    site, camera, light poses). mjw.step does not recompute the frames of bodies welded to the world (the board, its
    seat and their geoms), so a new board pose comes in with its frames. solver_niter (MjData: per island) carries
    over into the next solve, so it is set as put_data sets it."""
    out = []
    for f in dataclasses.fields(dd):
        a = getattr(dd, f.name)
        if (f.name in STATE or f.name.startswith(FRAMES)) and isinstance(a, wp.array) and a.ndim and a.shape[0] == nworld:
            if isinstance(getattr(d, f.name, None), (np.ndarray, float)) and np.size(getattr(d, f.name)) == a.numpy()[0].size:
                out.append(f.name)
    return tuple(out) + ('solver_niter',)


@wp.struct
class LogicIds:
    btn: int
    motor: int
    spindle: int
    bit: int
    socket: int
    bit_end: int
    alpha: float


@wp.func
def _wrap(a: float):
    return a - 2.0 * wp.pi * wp.floor((a + wp.pi) / (2.0 * wp.pi))


@wp.kernel
def logic_step(
    ids: LogicIds, omega: wp.array(dtype=float), magnet: wp.array(dtype=float), plug: wp.array(dtype=int), screw: wp.array(dtype=int), screw_v: wp.array(dtype=int), touch: wp.array(dtype=int),
    th_s: wp.array(dtype=wp.vec2i), th_phi: wp.array(dtype=wp.vec2i), weld: wp.array2d(dtype=int),
    xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), xipos: wp.array2d(dtype=wp.vec3),
    site_xpos: wp.array2d(dtype=wp.vec3), sensordata: wp.array2d(dtype=float), time: wp.array(dtype=float),
    qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float),
    xfrc: wp.array2d(dtype=wp.spatial_vector), eq_active: wp.array2d(dtype=bool),
    f: wp.array2d(dtype=float), screw_in: wp.array2d(dtype=int), t_engage: wp.array2d(dtype=float), mag: wp.array2d(dtype=float),
):
    w = wp.tid()
    # 1. button -> motor
    pressed = qpos[w, ids.btn] > BTN_ON
    ctrl[w, ids.motor] = wp.where(pressed, -omega[w], 0.0)
    # 2. magnet
    Rs = quat_to_mat(xquat[w, ids.spindle])
    n = -wp.vec3(Rs[0, 2], Rs[1, 2], Rs[2, 2])
    pb = site_xpos[w, ids.bit_end]
    r = pb - site_xpos[w, ids.socket]
    gap = wp.dot(r, n)
    lat = wp.length(r - gap * n)
    mag[w, 0] = gap
    mag[w, 1] = lat
    F = wp.vec3(0.0)
    if gap > -0.0005 and gap < MAG_RANGE and lat < 0.0015:
        F = -n * magnet[w] * (1.0 - wp.max(gap, 0.0) / MAG_RANGE)
    xfrc[w, ids.bit] = wp.spatial_vector(F, wp.cross(pb - xipos[w, ids.bit], F))
    xfrc[w, ids.spindle] = wp.spatial_vector(-F, wp.cross(pb - xipos[w, ids.spindle], -F))
    # 3. logical thread
    for i in range(3):
        f[w, i] += ids.alpha * (sensordata[w, touch[i]] - f[w, i])
        if screw_in[w, i] >= 0 or f[w, i] < ENGAGE_FORCE:
            continue
        Rp = quat_to_mat(xquat[w, plug[i]])
        hole = xpos[w, plug[i]]
        for j in range(3):
            if screw_in[w, 0] == j or screw_in[w, 1] == j or screw_in[w, 2] == j:
                continue
            if wp.length(xpos[w, screw[j]] - hole) > 0.0015:
                continue
            R = quat_to_mat(xquat[w, screw[j]])
            cz = R[0, 2] * Rp[0, 2] + R[1, 2] * Rp[1, 2] + R[2, 2] * Rp[2, 2]
            tilt = wp.degrees(wp.acos(wp.clamp(cz, -1.0, 1.0)))
            wz = qvel[w, screw_v[j] + 5]
            Rrel = wp.transpose(Rp) * R
            psi = _wrap(wp.atan2(Rrel[1, 0], Rrel[0, 0]) + qpos[w, th_phi[i][0]])
            if tilt <= ENGAGE_TILT_DEG and wz < -ENGAGE_SPIN and wp.abs(psi) < wp.radians(ENGAGE_PHASE_DEG):
                qpos[w, th_phi[i][0]] = psi
                qpos[w, th_s[i][0]] = LEAD * psi
                qvel[w, th_phi[i][1]] = wz
                qvel[w, th_s[i][1]] = LEAD * wz
                eq_active[w, weld[i, j]] = True
                screw_in[w, i] = j
                t_engage[w, i] = time[w]
                break


class Sim:
    """MJWarp worlds of the scene. All worlds share one compiled model; what differs between scenes (scene.FIELDS:
    board pose, thread start angles, frictions, thread friction, motor torque, button spring, start poses) is a
    per-world model row, and the logic parameters (motor speed, magnet) are per-world arrays.

    scenes=None: every world is the scene of `info['p']` and starts from `d` (as it is). scenes=[Params] * nworld:
    world w is scenes[w] (same structure as m, any draw of params.sample) and starts from its start state
    (scene.reset). reset(worlds, scenes) puts new scenes into some worlds and restarts them; nothing is recompiled.
    """

    def __init__(self, m, d, info, nworld=1, nconmax=None, njmax=None, gap=GAP, scenes=None):
        self.m, self.info, self.nworld = m, info, nworld
        mg = copy.copy(m)                           # the CPU model stays as it is
        col = (mg.geom_contype != 0) | (mg.geom_conaffinity != 0)
        mg.geom_gap[col] = gap
        self.mm = mjw.put_model(mg, batch_sizes={f: nworld for f in S.FIELDS})
        self.dd = mjw.put_data(m, d, nworld=nworld, nconmax=nconmax or P.NCONMAX, njmax=njmax or P.NJMAX)
        self.fields = {f: getattr(mg, f)[None].repeat(nworld, 0) for f in S.FIELDS}    # host copy of the per-world rows
        ids = LogicIds()
        ids.btn, ids.motor, ids.spindle, ids.bit = info['btn'], info['motor'], info['spindle'], info['bit']
        ids.socket, ids.bit_end = info['socket'], info['bit_end']
        ids.alpha = m.opt.timestep / P.FORCE_FILTER
        self.omega, self.magnet = wp.zeros(nworld, dtype=float), wp.zeros(nworld, dtype=float)
        iarr = lambda x: wp.array(np.asarray(x, np.int32), dtype=int)
        self.const = [ids, self.omega, self.magnet, iarr(info['plug_body']), iarr(info['screw_body']), iarr(info['screw_v']), iarr(info['touch']),
                      wp.array(np.asarray(info['th_s'], np.int32), dtype=wp.vec2i), wp.array(np.asarray(info['th_phi'], np.int32), dtype=wp.vec2i),
                      wp.array(np.asarray(info['weld'], np.int32), dtype=int, ndim=2)]
        self.f = wp.zeros((nworld, 3), dtype=float)
        self.screw_in = wp.array(np.full((nworld, 3), -1, np.int32), dtype=int, ndim=2)
        self.t_engage = wp.zeros((nworld, 3), dtype=float)
        self.mag = wp.zeros((nworld, 2), dtype=float)
        self.ctrl = wp.array(np.tile(d.ctrl.astype(np.float32), (nworld, 1)), dtype=float, ndim=2)
        self.stack, self.targets = None, None      # control.Stack and its (nworld, 14) waypoints: the stack drives the robot
        self.graphs = {}
        self.maxcon = 0
        self._cm, self._cd = copy.copy(m), mujoco.MjData(m)    # CPU scratch for start states
        self.scenes = [info['p']] * nworld
        self.state = _state_fields(self.dd, d, nworld)
        if scenes is None:
            self._set_scenes(range(nworld), self.scenes)
        else:
            if len(scenes) != nworld:
                raise ValueError(f'{len(scenes)} scenes for {nworld} worlds')
            self.reset(range(nworld), scenes)

    def _set_scenes(self, worlds, scenes):
        """Model rows and logic parameters of these worlds."""
        worlds = list(worlds)
        om, mg = self.omega.numpy(), self.magnet.numpy()
        for w, p in zip(worlds, scenes):
            for f, (rows, vals) in S.model_fields(self.m, self.info, p).items():
                self.fields[f][w][rows] = vals
            om[w], mg[w] = p.rpm * 2 * math.pi / 60, p.magnet
            self.scenes[w] = p
        for f, a in self.fields.items():
            getattr(self.mm, f).assign(a.astype(np.float32))
        self.omega.assign(om)
        self.magnet.assign(mg)

    def reset(self, worlds, scenes):
        """Worlds `worlds` become `scenes` (one Params each) and restart from their start state, as a fresh
        scene.compile_scene + scene.reset would; the other worlds are not touched."""
        worlds, scenes = list(worlds), list(scenes)
        self._load(worlds, scenes, self.state)
        for a, v in ((self.f, 0.0), (self.screw_in, -1), (self.t_engage, 0.0), (self.mag, 0.0)):
            x = a.numpy()
            x[worlds] = v
            a.assign(x)
        c = self.ctrl.numpy()
        c[worlds] = self.dd.ctrl.numpy()[worlds]
        self.ctrl.assign(c)

    def set_scenes(self, worlds, scenes):
        """Worlds `worlds` become `scenes` but keep their state: model rows, logic parameters and the frames of the
        world-fixed bodies (board, seat). For a caller that then writes its own state (qpos, qvel, ...) into these
        worlds and runs mjw.forward, which recomputes every other frame."""
        self._load(list(worlds), list(scenes), tuple(k for k in self.state if k.startswith(FRAMES)))

    def _load(self, worlds, scenes, fields):
        """Scene rows of these worlds, and `fields` of their Data from the CPU start state of the scene."""
        self._set_scenes(worlds, scenes)
        dd, cm, cd = self.dd, self._cm, self._cd
        state = {k: getattr(dd, k).numpy() for k in fields}
        for w, p in zip(worlds, scenes):
            for f, (rows, vals) in S.model_fields(self.m, self.info, p).items():
                getattr(cm, f)[rows] = vals
            S.reset(cm, cd, dict(self.info, p=p))
            for k in fields:
                v = getattr(cd, k)
                state[k][w] = v[0] if k == 'solver_niter' else np.reshape(v, state[k][w].shape)
        for k in fields:
            getattr(dd, k).assign(state[k])

    def cpu_model(self, world):
        """CPU MjModel and info of world `world` (scene.for_scene), e.g. for an expert that pulls this world."""
        return S.for_scene(self.m, self.info, self.scenes[world])

    def _steps(self, n):
        dd = self.dd
        if self.stack is None:
            wp.copy(dd.ctrl, self.ctrl)
        else:
            self.stack.command(self.targets, steps=n)
        for _ in range(n):
            if self.stack is not None:
                self.stack.before_substep(dd)
            wp.launch(logic_step, dim=self.nworld, inputs=self.const + [dd.xpos, dd.xquat, dd.xipos, dd.site_xpos, dd.sensordata, dd.time,
                                                                         dd.qpos, dd.qvel, dd.ctrl, dd.xfrc_applied, dd.eq_active,
                                                                         self.f, self.screw_in, self.t_engage, self.mag])
            mjw.step(self.mm, dd)

    def block(self, n):
        """ctrl (all actuators but the motor, which the logic sets) -> n x (logic + physics step)."""
        if n not in self.graphs:
            self._steps(n)                              # compiles the kernels; this call also advances the state
            wp.synchronize()
            self.graphs[n] = None
            return
        if self.graphs[n] is None:
            with wp.ScopedCapture() as cap:                # records only: the steps run at the launch below
                self._steps(n)
            self.graphs[n] = cap.graph
        wp.capture_launch(self.graphs[n])

    def snapshot(self):
        """Host copy of what pull reads, for all worlds."""
        dd = self.dd
        h = {k: getattr(dd, k).numpy() for k in ('qpos', 'qvel', 'ctrl', 'eq_active', 'xfrc_applied', 'time')}
        h.update(f=self.f.numpy(), screw_in=self.screw_in.numpy(), t_engage=self.t_engage.numpy(), mag=self.mag.numpy(),
                 nacon=int(dd.nacon.numpy()[0]))
        return h

    def pull(self, d, logic=None, world=0, m=None):
        """World `world` -> CPU MjData (and logic.Logic state), then mj_forward with m (default: the model of Sim;
        give the world's own model, cpu_model, when the worlds differ)."""
        self.pull_host(self.snapshot(), d, logic, world, m)

    def pull_host(self, h, d, logic=None, world=0, m=None):
        """pull from a snapshot."""
        d.qpos[:], d.qvel[:], d.ctrl[:] = h['qpos'][world], h['qvel'][world], h['ctrl'][world]
        d.eq_active[:], d.xfrc_applied[:] = h['eq_active'][world], h['xfrc_applied'][world]
        d.time = float(h['time'][world])
        mujoco.mj_forward(m or self.m, d)
        self.maxcon = max(self.maxcon, h['nacon'] // self.nworld)
        if logic is not None:
            logic.f[:] = h['f'][world]
            si, te = h['screw_in'][world], h['t_engage'][world]
            logic.screw_in = [None if j < 0 else int(j) for j in si]
            logic.t_engage = [None if j < 0 else float(t) for j, t in zip(si, te)]
            logic.gap, logic.lat = (float(x) for x in h['mag'][world])


def attach(control, **kw):
    """Make control.Control.sim run its physics on MJWarp (one world), the robot driven by the control stack."""
    import control as C
    sim = Sim(control.m, control.d, control.info, **kw)
    sim.stack = C.Stack(control.m, control.info, sim.dd.ctrl.flatten(), sim.nworld)
    sim.targets = wp.zeros((sim.nworld, len(sim.stack.acts)), dtype=float)

    def run(n, targets):
        d = control.d
        sim.targets.assign(np.tile(targets, (sim.nworld, 1)))
        sim.block(n)
        sim.pull(d, control.logic)
        control.pressed = bool(d.qpos[control.info['btn']] > P.BTN_ON)
        control.nstep += n
        for h in control.hooks:
            h(control)
        control.maxcon = max(control.maxcon, sim.maxcon)
        if not np.all(np.isfinite(d.qpos)):
            raise FloatingPointError('non-finite state on the GPU')
    control.backend = run
    return sim
