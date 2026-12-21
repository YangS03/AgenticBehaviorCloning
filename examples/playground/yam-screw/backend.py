"""ScrewBackend: the yam-screw worlds as a Backend (base.contracts.learning.backend) of the shared RL env
(ars.app.learning.tasks.goal.env.RLEnv). No ARS scene: the raw MuJoCo-Warp model of scene.py, gpu.py's logic kernel
(button -> motor, bit magnet, logical thread) and the control stack of control.py (JointSetpoints of the 14 robot
channels + the arms' gravity feed-forward), as the lineage env.ScrewEnv ran them.

    backend = ScrewBackend(model, params, worlds=16, device='cuda:0', stage='bit_into_driver')
    env = RLEnv(task, rl, reset_set, worlds=16, device='cuda:0', cache=None, gamma=.99, backend=backend)

Per control step (one physics step of 0.5 ms; RLEnv's decimation 40 = one 20 ms policy period): stack substep
(interpolation -> ctrl, gravity feed-forward), logic kernel, mjw.step, the free-body contact signals; n control steps are
one captured Warp graph. The action robot's 14 stack channels (both arms' joints and grippers) are all action channels
(Actuation.arm): a delta action moves each channel by at most its speed limit x the policy period, as the lineage env.
write_rows is device only: torch writes into the Warp state, then a captured mjw.forward (no host sync, no eager forward).
The view's body_q is [x y z qx qy qz qw] and body_qd [linear, angular] at the body origin in the world frame (the
recordings' layout; ResetSet rows of this task store body_q as MuJoCo's [x y z qw qx qy qz], derived from joint_q).
The goal (success.py): three screws flush, or the stage's predicate; its error is the progress potential's distance to
the end. Observation fields of the task state: tcp.pair (both grasp sites), screws.state, tool.state, board.pose.
"""
import types

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import control as C
import gpu as G
import params as P
import scene as S
import success as SU
from ars.app.learning.init_state.recordings import mujoco_bodies, mujoco_layout
from ars.app.learning.tasks.goal.raw_backend import raw_capacity, raw_health, take_overflow, write_selected
from ars.app.learning.tasks.goal.rewards import GoalResult
from ars.base.contracts.learning.backend import Actuation
from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS, MUJOCO_WARP_STEP_CARRY

LOGIC = {'logic_f': 'f', 'screw_in': 'screw_in', 't_engage': 't_engage', 'magnet': 'mag'}   # reset column -> Sim array
# What a world's next step reads before it writes it: the logic kernel's kinematics and sensors, the gravity
# feed-forward's qfrc_gravcomp, mjw.step's velocity-stage carry; and the view (body pack, sites) the goal reads.
CARRY = ('xpos', 'xquat', 'xipos', 'site_xpos', 'site_xquat', 'sensordata', 'qfrc_gravcomp', 'subtree_com',
         *MUJOCO_WARP_STEP_CARRY, 'body_q', 'body_qd')


@wp.kernel
def _contact_signals(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int), dist: wp.array(dtype=float),
                     geom: wp.array(dtype=wp.vec2i), free: wp.array(dtype=int), robot: wp.array(dtype=int),
                     depth: wp.array(dtype=float), touch: wp.array(dtype=int), count: wp.array(dtype=int)):
    """Per world: contacts of the step, deepest contact involving a free body (peak), a robot geom on a free body."""
    i = wp.tid()
    if i >= nacon[0]:
        return
    w, g = worldid[i], geom[i]
    wp.atomic_add(count, w, 1)
    fa, fb = free[g[0]], free[g[1]]
    if fa == 0 and fb == 0:
        return
    wp.atomic_max(depth, w, -dist[i])
    if (robot[g[0]] != 0 and fb != 0) or (robot[g[1]] != 0 and fa != 0):
        touch[w] = 1


@wp.kernel
def _bodies(xpos: wp.array2d(dtype=wp.vec3), xquat: wp.array2d(dtype=wp.quat), cvel: wp.array2d(dtype=wp.spatial_vector),
            subtree_com: wp.array2d(dtype=wp.vec3), rootid: wp.array(dtype=int),
            body_q: wp.array3d(dtype=float), body_qd: wp.array3d(dtype=float)):
    """body_q [x y z qx qy qz qw] and body_qd [linear, angular] at the body origin, world frame, of bodies 1.. (MuJoCo
    mj_objectVelocity of the XBODY, as the recordings)."""
    w, j = wp.tid()
    b = j + 1
    p, q = xpos[w, b], xquat[w, b]
    ang = wp.spatial_top(cvel[w, b])
    lin = wp.spatial_bottom(cvel[w, b]) + wp.cross(ang, p - subtree_com[w, rootid[b]])
    for k in range(3):
        body_q[w, j, k] = p[k]
        body_qd[w, j, k] = lin[k]
        body_qd[w, j, 3 + k] = ang[k]
    body_q[w, j, 3] = q[1]
    body_q[w, j, 4] = q[2]
    body_q[w, j, 5] = q[3]
    body_q[w, j, 6] = q[0]


class ScrewBackend:
    columns = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'ctrl', 'eq_active', *LOGIC, 'time', 'qacc_warmstart')
    execution = None

    def __init__(self, model, params, *, worlds, device, stage=None, nconmax=None, njmax=None, use_cuda_graph=True,
                 scene_sha256=None):
        """model: the compiled MjModel of scene.compile_scene(params, robot XML) (or its saved .mjb); stage: None (the
        full task) or one of success.STAGES; nconmax / njmax: MuJoCo-Warp contacts / constraint rows per world."""
        if stage is not None and stage not in SU.STAGES:
            raise ValueError(f'stage {stage!r}: the yam-screw backend implements {SU.STAGES}')
        self.m, self.stage, self.scene_sha256 = model, stage, scene_sha256
        self.worlds, self.device = W, dev = int(worlds), torch.device(device)
        self.graphs_on = use_cuda_graph and dev.type == 'cuda'
        self.info = info = S.index(model, params)
        d = mujoco.MjData(model)
        S.reset(model, d, info)
        self.wp_device = wp.get_device(str(dev))
        with wp.ScopedDevice(self.wp_device):
            self.sim = G.Sim(model, d, info, nworld=W, nconmax=nconmax, njmax=njmax)
            self.stack = C.Stack(model, info, self.sim.dd.ctrl.flatten(), W)
            self._signals(model, info)
        self.control_hz = 1. / float(model.opt.timestep)
        self._index(model, info)
        self.program = _Program(self)
        self._graphs = {}

    # ------------------------------------------------------------ indices, buffers, views
    def _signals(self, m, info):
        dd, W = self.sim.dd, self.worlds
        free_roots = {int(m.jnt_bodyid[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
        free = np.isin(m.body_rootid[m.geom_bodyid], list(free_roots)) | np.isin(m.geom_bodyid, list(free_roots))
        robot = np.zeros(m.ngeom, np.int32)
        robot[sorted(info['robot_geoms'])] = 1
        self._geom_free = wp.array(free.astype(np.int32), dtype=int)
        self._geom_robot = wp.array(robot, dtype=int)
        self._depth, self._touch, self._count = wp.zeros(W, dtype=float), wp.zeros(W, dtype=int), wp.zeros(W, dtype=int)
        self._rootid = wp.array(m.body_rootid.astype(np.int32), dtype=int)
        self._body_q = wp.zeros((W, m.nbody - 1, 7), dtype=float)
        self._body_qd = wp.zeros((W, m.nbody - 1, 6), dtype=float)
        self._free_roots = free_roots

    def _index(self, m, info):
        dev = self.device
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=dev)
        sim, dd = self.sim, self.sim.dd
        v = wp.to_torch
        self.v = dict(qpos=v(dd.qpos), qvel=v(dd.qvel), ctrl=v(dd.ctrl), xpos=v(dd.xpos), xquat=v(dd.xquat),
                      site_xpos=v(dd.site_xpos), site_xquat=v(dd.site_xquat), eq_active=v(dd.eq_active), time=v(dd.time),
                      qacc_warmstart=v(dd.qacc_warmstart), f=v(sim.f), screw_in=v(sim.screw_in), t_engage=v(sim.t_engage),
                      mag=v(sim.mag), qfrc_applied=v(dd.qfrc_applied), xfrc_applied=v(dd.xfrc_applied),
                      con_geom=v(dd.contact.geom).view(-1, 2), con_world=v(dd.contact.worldid), nacon=v(dd.nacon),
                      **{k: v(getattr(dd, k)) for k in ('xipos', 'sensordata', 'qfrc_gravcomp', 'subtree_com', *MUJOCO_WARP_STEP_CARRY)})
        rg = torch.zeros(m.ngeom, dtype=torch.bool, device=dev)
        rg[t(sorted(info['robot_geoms']))] = True
        self.ix = type('Index', (), dict(
            board=info['board'], screw_body=t(info['screw_body']), plug_body=t(info['plug_body']), th_phi=t([q for q, _ in info['th_phi']]),
            spindle=info['spindle'], bit_end=info['bit_end'], socket=info['socket'], geom_robot=rg,
            geom_bit=torch.as_tensor(m.body_rootid[m.geom_bodyid] == info['bit'], device=dev),
            grasp_site=t([info[f'{a}_grasp'] for a in S.ARMS]), driver=info['driver'], bit=info['bit'], btn=info['btn'],
            spin=info['spin'], hole_offset=torch.tensor([[0., (k - 1) * P.CELL, 0.] for k in range(3)], device=dev)))
        self._view = dict(body_q=v(self._body_q), body_qd=v(self._body_qd), joint_q=self.v['qpos'], joint_qd=self.v['qvel'],
                          ctrl=self.v['ctrl'])
        self._carry = {k: torch.empty_like(self._carried(k)) for k in CARRY}

    # ------------------------------------------------------------ stream order (as WorldExecution)
    def _after_torch(self):
        if self.device.type == 'cuda':
            self.wp_device.stream.wait_stream(wp.stream_from_torch(torch.cuda.current_stream(self.device)))

    def _before_torch(self):
        if self.device.type == 'cuda':
            torch.cuda.current_stream(self.device).wait_stream(wp.stream_to_torch(self.wp_device.stream))

    def _run(self, key, body):
        """body() eagerly the first time (kernel compile), then as a captured Warp graph."""
        self._after_torch()
        with wp.ScopedDevice(self.wp_device):
            if not self.graphs_on or key not in self._graphs:
                body()
                if self.graphs_on:
                    self._graphs[key] = None
            else:
                if self._graphs[key] is None:
                    with wp.ScopedCapture() as capture:
                        body()
                    self._graphs[key] = capture.graph
                wp.capture_launch(self._graphs[key])
        self._before_torch()

    def _pack_bodies(self):
        dd = self.sim.dd
        wp.launch(_bodies, dim=(self.worlds, self.m.nbody - 1),
                  inputs=[dd.xpos, dd.xquat, dd.cvel, dd.subtree_com, self._rootid, self._body_q, self._body_qd])

    # ------------------------------------------------------------ Backend
    def actuation(self, robot, tcp, speed_fraction):
        m, info, sp = self.m, self.info, self.stack.sp
        if robot != 'robot':
            raise ValueError(f'action.robot {robot!r}: the yam-screw robot is "robot" (both YAM arms)')
        if speed_fraction is not None:
            names, speed, accel, *_ = C.limits(m, info, speed_fraction)
            sp.set_limits(speed, accel)
            self.stack.speed, self.stack.accel = speed, accel
        rated = C.limits(m, info, 1.)[1]
        names = list(sp.names)
        joint = lambda a: m.joint(int(m.actuator_trnid[m.actuator(a).id, 0])).name   # every channel drives one joint
        joints = [joint(a) for a in names]
        robot_joints = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith(tuple(a + '__' for a in S.ARMS))]
        limits = np.full(m.nv, np.inf)
        for a, r in zip(names, rated):
            if not a.endswith('gripper'):   # a gripper input is a finger position; the pack declares no finger speed
                limits[m.jnt_dofadr[m.joint(joint(a)).id]] = r
        site = {'default': 'left__grasp_site', 'left': 'left__grasp_site', 'right': 'right__grasp_site'}.get(tcp, tcp)
        s = m.site(site)
        body = lambda b: int(b) - 1     # view index: bodies without the world
        return Actuation(
            setpoints=sp, arm=tuple(names), joints=tuple(joints), gripper=(),
            actuators={a: m.actuator(a).id for a in names}, ranges={a: tuple(map(float, m.actuator(a).ctrlrange)) for a in names},
            coordinates={j: int(m.jnt_qposadr[m.joint(j).id]) for j in robot_joints},
            dofs={j: int(m.jnt_dofadr[m.joint(j).id]) for j in robot_joints}, tcp_body=body(s.bodyid[0]),
            tcp_local=tuple(map(float, s.pos)) + tuple(float(x) for x in np.asarray(s.quat)[[1, 2, 3, 0]]), substeps=1,
            free_bodies={body(b): dict(com=tuple(map(float, m.body_ipos[b]))) for b in sorted(self._free_roots)},
            robot_bodies=frozenset(body(b) for b in range(1, m.nbody) if m.body(b).name.startswith(tuple(a + '__' for a in S.ARMS))),
            velocity_limits=tuple(float(x) for x in limits))

    def layout(self):
        return mujoco_layout(self.m)

    def _steps(self, n):
        sim, dd, stack = self.sim, self.sim.dd, self.stack
        self._depth.zero_()
        self._touch.zero_()
        for _ in range(n):
            stack.before_substep(dd)
            wp.launch(G.logic_step, dim=self.worlds, inputs=sim.const + [
                dd.xpos, dd.xquat, dd.xipos, dd.site_xpos, dd.sensordata, dd.time, dd.qpos, dd.qvel, dd.ctrl, dd.xfrc_applied,
                dd.eq_active, sim.f, sim.screw_in, sim.t_engage, sim.mag])
            mjw.step(sim.mm, dd)
            self._count.zero_()
            wp.launch(_contact_signals, dim=int(dd.naconmax), inputs=[
                dd.nacon, dd.contact.worldid, dd.contact.dist, dd.contact.geom, self._geom_free, self._geom_robot,
                self._depth, self._touch, self._count])
        self._pack_bodies()

    def step(self, control_steps):
        self._run(('step', int(control_steps)), lambda: self._steps(int(control_steps)))

    def _forward(self):
        mjw.forward(self.sim.mm, self.sim.dd)
        self._pack_bodies()

    def reset_row(self, world=0):
        """Capture one world in reset-set file order, with body kinematics at its saved joint state."""
        self._before_torch()
        names = dict(joint_q='qpos', joint_qd='qvel', ctrl='ctrl', eq_active='eq_active',
                     qacc_warmstart='qacc_warmstart', **LOGIC)
        row = {column: self.v[name][world].detach().cpu().numpy().copy() for column, name in names.items()}
        row['time'] = self.v['time'][world].detach().cpu().numpy().reshape(1).astype(np.float64)
        pose, velocity = mujoco_bodies(self.m, row['joint_q'], row['joint_qd'], row['ctrl'])
        row['body_q'], row['body_qd'] = pose.ravel(), velocity.ravel()
        row['control_state'] = self.stack.state_rows()[world].T.copy()
        return row

    def write_rows(self, rows, *, worlds=None, mask=None):
        """Reset rows into the given (index tensor, rows in its order) or masked (bool (W,), rows for all W) worlds: joint
        state, ctrl, weld flags, logic state, time and the solver warm start; applied forces and the velocity-stage
        carry (MUJOCO_WARP_STEP_CARRY) cleared; then a captured mjw.forward (MuJoCo-Warp has no per-world forward: it
        runs in every world, RLEnv calls this every step, mostly with an empty mask) and the other worlds get back what
        the next step reads before it writes it (CARRY), so their motion is the one without a reset elsewhere. The
        stack then holds the rows' ctrl in the written worlds. Device only."""
        self._before_torch()
        v = self.v
        if mask is None:
            mask = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
            mask[worlds] = True
        keep = lambda x: (~mask).view(-1, *[1] * (x.dim() - 1))
        for name, saved in self._carry.items():
            saved.copy_(self._carried(name))

        def put(name, value):
            write_selected(v[name], value, worlds=worlds, mask=mask)

        put('qpos', rows['joint_q'])
        put('qvel', rows['joint_qd'])
        put('ctrl', rows['ctrl'])
        put('eq_active', rows['eq_active'] > .5)
        for column, name in LOGIC.items():
            put(name, rows[column].round() if column == 'screw_in' else rows[column])
        put('time', rows['time'][:, 0])
        put('qacc_warmstart', rows['qacc_warmstart'])
        for name in ('qfrc_applied', 'xfrc_applied', *MUJOCO_WARP_STEP_CARRY):
            v[name].masked_fill_(mask.view(-1, *[1] * (v[name].dim() - 1)), 0)
        for g in self.stack.gff:   # the feed-forward's last contribution to qfrc_applied, cleared with it
            if g.last is not None:
                wp.to_torch(g.last).view(self.worlds, -1).masked_fill_(mask[:, None], 0)
        self._run('forward', self._forward)
        for name, saved in self._carry.items():
            now = self._carried(name)
            now.copy_(torch.where(keep(now), saved, now))
        self.stack.sp.hold(mask=mask)

    def _carried(self, name):
        return self._view[name] if name in ('body_q', 'body_qd') else self.v[name]

    def view(self):
        self._before_torch()
        return self._view

    def health(self):
        self._before_torch()
        v, dd = self.v, self.sim.dd
        nonfinite = ~(torch.isfinite(v['qpos']).all(1) & torch.isfinite(v['qvel']).all(1))
        # MuJoCo-Warp only ORs overflow bits in: consume them here (once per policy step, as cable-tie), or one overflow
        # would end every later episode of that world again (reward.fault truncate)
        overflow = take_overflow(wp.to_torch(dd.overflow), MUJOCO_CAPACITY_BITS)
        return raw_health(overflow, nonfinite=nonfinite, depth=wp.to_torch(self._depth),
                          robot_contact=wp.to_torch(self._touch), count=wp.to_torch(self._count),
                          iterations=wp.to_torch(dd.solver_niter),
                          cap=torch.full((self.worlds,), int(self.sim.mm.opt.iterations), dtype=torch.int32, device=self.device))

    def features(self):
        return SU.features(self.v, self.ix, self.stage)

    def success(self):
        """(W,) bool: the goal's success predicate on the current state."""
        return SU.success(self.features(), self.stage)

    def goal(self, view, time_s):
        success = SU.success(self.features(), self.stage)
        return GoalResult(success=success, reward=success.double(),
                          errors=torch.zeros((self.worlds, 0), dtype=torch.float64, device=self.device))

    def potential(self, view):
        return SU.error(self.features(), self.stage)

    def reset_goal(self, worlds):
        pass   # the goal has no timers or latches

    def capacity(self):
        dd = self.sim.dd
        return raw_capacity(wp.to_torch(dd.nefc), njmax=dd.njmax, naconmax=dd.naconmax, worlds=self.worlds)

    def close(self):
        self._graphs.clear()

    # ------------------------------------------------------------ optional hooks
    def fields(self):
        """Observation fields of the task state (the lineage env's _observe): both grasp sites, the screws, the driver
        and bit, the board."""
        W, ix, v = self.worlds, self.ix, self.v
        rot6 = lambda R: R[..., :, :2].reshape(*R.shape[:-2], 6)

        def tcp_pair(view):
            f = self.features()
            site = v['site_xpos'][:, ix.grasp_site]
            return torch.cat([site.reshape(W, 6), rot6(f['site_xmat'][:, ix.grasp_site]).reshape(W, 12)], 1)

        def screws(view):
            f = self.features()
            mid = f['holes'][:, 1]
            sp = v['xpos'][:, ix.screw_body] - mid[:, None]
            return torch.cat([sp.reshape(W, 9), f['xmat'][:, ix.screw_body][..., :, 2].reshape(W, 9), f['engaged'].float(),
                              f['h'] * 100, f['turns'], v['f'] / P.ENGAGE_FORCE], 1)

        def tool(view):
            f = self.features()
            mid, x = f['holes'][:, 1], f['xmat']
            spin = v['qpos'][:, ix.spin[0]]
            return torch.cat([v['xpos'][:, ix.driver] - mid, rot6(x[:, ix.driver]),
                              torch.stack([spin.sin(), spin.cos(), v['qvel'][:, ix.spin[1]] * 0.01, v['qpos'][:, ix.btn] / P.BTN_TRAVEL], 1),
                              v['xpos'][:, ix.bit] - mid, rot6(x[:, ix.bit]), f['gap_lat'] * 100, f['bit_in'][:, None].float()], 1)

        def board(view):
            b = SU.quat2mat(v['xquat'][:, ix.board])
            return torch.cat([v['xpos'][:, ix.board], b[:, :2, 0]], 1)

        return {'tcp.pair': ('proprio', tcp_pair), 'screws.state': ('world', screws), 'tool.state': ('world', tool),
                'board.pose': ('world', board)}


def task_of(document):
    """RLEnv's task argument for this backend (it reads terminate_on_success only) from the task folder's task.json."""
    return types.SimpleNamespace(terminate_on_success=bool(document.get('terminate_on_success', True)), document=document)


class _Program:
    """The batched goal surface RLEnv reads (GoalProgram's): goal subject bodies (the screws and the bit, view indices),
    no interval errors."""

    def __init__(self, backend):
        self.b = backend
        self.subjects = sorted(int(i) - 1 for i in [*backend.info['screw_body'], backend.info['bit']])

    def errors(self, body_q, joint_q, joint_qd):
        return torch.zeros((self.b.worlds, 0), dtype=torch.float64, device=self.b.device)

    @property
    def centre(self):
        return torch.zeros((self.b.worlds, 0), dtype=torch.float64, device=self.b.device)
