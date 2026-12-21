"""FlexTieBackend: the hand-held flex cable tie (v3 model: flex strap + logical lock) on MuJoCo-Warp as a Backend of the
shared RL env (ars.app.learning.tasks.goal.env.RLEnv; base.contracts.learning.backend). The shell owns actions, resets, reward, limits, faults and statistics.

Physics: scene.compile_scene of the nominal tie (dt 0.5 ms, discrete integrator, elliptic cone, impratio 100,
contact-only grasps) with the ABC kit gantry and the recordings' linear-gripper arms (CT_ROBOT_XML overrides), opt.iterations = solver_iterations, Newton from the warm
start. The logical lock (flex_wratchet, the algorithm of ratchet.py) runs before every substep; its tendon limits are
per-world model fields. One control step of RLEnv = one physics substep (control_hz 2000): the policy period is the
spec's decimation (50 = 25 ms).

Control: flex_control.Stack, world.physics.control.setpoints.JointSetpoints over the 14 actuator channels (left
joint1..6, left gripper, right joint1..6, right gripper) plus the packs' gravity feed-forward, run before every substep
inside the captured step graph. Actuation lists all 14 channels as delta joint channels (each gripper its own
channel, as the recordings and the expert drive them), no shared gripper action.

Reset rows (init_state.recordings with recorded.TieRecorded): qpos, qvel, ctrl, lock (latched, advance, bias, pawl
column j), the solver warm start and the flex plastic strain are written device-only, the stack holds the rows' ctrl
(RLEnv then resumes the recorded ramps from control_state), and one forward of all worlds replays a captured graph.

View: body_q (bodies, 7) [x y z qw qx qy qz] (MuJoCo order, the reset rows' convention: recordings.mujoco_bodies),
body_qd (bodies, 6) [linear, angular] of the body origins in the world frame, joint_q = qpos, joint_qd = qvel, ctrl.
After a step the body poses are those MuJoCo computed at the start of the last substep (as in flex_env).

Success (success.py): candidates (teeth latched, thread gripper released and clear, strap in the slot) confirmed by
the expert hold test on a compact twin of the candidate worlds (confirm; slots confirm_slots, every confirm_every
policy steps).
"""
import dataclasses
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHARED = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'ctrl')
EXTRA = ('lock', 'qacc_warmstart', 'plastic')
DEFAULTS = dict(solver_iterations=50, solver_tolerance=None, nconmax=1024, njmax=1200, check_every=20, success_teeth=5,
                success_more_teeth=False, success_force_n=10.0, hold_s=1.0, hold_ramp_s=0.1, release_open=0.25,
                release_clear_m=0.015, advance_cap_m=0.05, hold_worlds=None)

# The task's modules, imported from this folder; the generic names (scene, params, success) are kept out of
# sys.modules, where another task's modules of the same name may live (load this file by path, under its own name).
_MODULES = ('flex_gpu_settings', 'params', 'tie_mjcf', 'ratchet', 'flex_tie', 'scene', 'flex_wratchet', 'flex_control', 'success', 'recorded')
_PRIVATE = ('params', 'scene', 'success', 'recorded')
_LOADED = {}


def tie(name):
    """The task module ``name`` (flex_gpu_settings first: it sets the GPU contact impedance before flex_tie reads it)."""
    if not _LOADED:
        saved = {n: sys.modules.pop(n) for n in _MODULES if n in sys.modules}
        sys.path.insert(0, str(HERE))
        try:
            for n in _MODULES:
                _LOADED[n] = importlib.import_module(n)
        finally:
            while str(HERE) in sys.path:
                sys.path.remove(str(HERE))
            for n in _PRIVATE:
                sys.modules.pop(n, None)
            sys.modules.update({n: m for n, m in saved.items() if n in _PRIVATE})
    return _LOADED[name]


def build_model(robot_xml=None):
    """(MjModel, MjData at the assembly_home keyframe, scene info, ratchet.Ratchet with its rest arc measured) of the
    nominal tie: flex_expert.make(0, 'nominal') without the expert."""
    import mujoco
    S, F, P = tie('scene'), tie('flex_tie'), tie('params')
    import tempfile
    with tempfile.TemporaryDirectory() as cache:
        m, info = S.compile_scene(P.nominal(), S.Layout(), o=F.FlexOptions(),
                                  robot_xml=robot_xml or os.environ.get('CT_ROBOT_XML'), cache=cache)
    d = mujoco.MjData(m)
    k = m.key('assembly_home').id
    mujoco.mj_resetDataKeyframe(m, d, k)
    d.ctrl[:] = m.key_ctrl[k]
    mujoco.mj_forward(m, d)
    rat = F.make_ratchet(m, info['flex'], info['p'])
    rat.measure(d)
    return m, d, info, rat


def quat2mat(q):
    """Rotation matrices of (..., 4) w x y z quaternions."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def _same_stream(stack):
    """Drop the setpoints' torch <-> Warp stream waits: torch already runs on the Warp stream (FlexWarp.__init__), so
    they order nothing, and the temporary wp.stream_from_torch wrapper they make of Warp's own stream unregisters that
    stream when it is garbage-collected (Warp 1.19 Stream.__del__), after which the next graph capture fails with
    'Warp error: unknown stream'."""
    stack.sp._after_torch = lambda tensor: None
    stack.sp._before_torch = lambda: None
    return stack


_kernels = {}


def kernels():
    """Health kernels of the step graph: per-world peak contact depth and solver iterations over the substeps, the
    contact count of the last substep."""
    if not _kernels:
        import warp as wp

        @wp.kernel
        def contact_peak(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int), dist: wp.array(dtype=float),
                         depth: wp.array(dtype=float), count: wp.array(dtype=int)):
            i = wp.tid()
            if i >= nacon[0]:
                return
            w = worldid[i]
            wp.atomic_max(depth, w, -dist[i])
            wp.atomic_add(count, w, 1)

        @wp.kernel
        def iteration_peak(niter: wp.array(dtype=int), peak: wp.array(dtype=int)):
            w = wp.tid()
            peak[w] = wp.max(peak[w], niter[w])

        _kernels.update(contact_peak=contact_peak, iteration_peak=iteration_peak)
    return _kernels


class FlexWarp:
    """MuJoCo-Warp model + data of W identical-model worlds, the control stack and the lock state on the device, step
    graphs."""

    def __init__(self, m, d, info, rat, worlds, nconmax, njmax, device, iterations, tolerance=None, hold_worlds=None):
        import mujoco_warp as mjw
        import warp as wp
        WR, C = tie('flex_wratchet'), tie('flex_control')
        self.mjw, self.wp, self.m, self.info = mjw, wp, m, info
        self.n, self.device = worlds, device
        self.twin_n = min(worlds, int(hold_worlds or worlds))        # hold-test twin slots (candidates per check)
        m.opt.iterations, m.opt.ls_iterations = iterations, max(m.opt.ls_iterations, iterations)
        if tolerance:
            m.opt.tolerance = tolerance
        with wp.ScopedDevice(device):
            # torch work runs on Warp's stream of this device: torch writes into Warp arrays and Warp kernels / graphs
            # are ordered without explicit syncs (graph capture needs a non-default stream, which Warp's is).
            torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream(device)))
            self.model = mjw.put_model(m)
            self.model.tendon_range = wp.array(np.tile(m.tendon_range[None].astype(np.float32), (worlds, 1, 1)), dtype=wp.vec2)
            self.model.opt.warn_overflow = 0     # mjw prints each overflow in-kernel on every substep; health() reports them
            # Newton from the warm start: same optimum, skips the unconverged qacc_smooth PCG; bend rig then matches MuJoCo C
            self.model.opt.run_qacc_smooth = False
            self.data = mjw.put_data(m, d, nworld=worlds, nconmax=nconmax, njmax=njmax)
            self.lock = WR.WRatchet(rat, worlds, self.model)
            # the substep (one ramp per policy period: RLEnv sets steps = decimation x substeps itself)
            self.stack = _same_stream(C.Stack(m, info, self.data.ctrl.flatten(), worlds, m.opt.timestep, 1))
            self.depth = wp.zeros(worlds, dtype=float)
            self.contacts = wp.zeros(worlds, dtype=int)
            self.iterations = wp.zeros(worlds, dtype=int)
            self.twin = self.twin_lock = self.twin_stack = None
        self.rat, self.nconmax, self.njmax = rat, nconmax, njmax
        self.graphs = {}

    def lock_view(self, lock=None):
        L = self.lock if lock is None else lock
        t = self.wp.to_torch
        return dict(latched=t(L.latched), advance=t(L.advance), bias=t(L.bias), j=t(L.j))

    def stack_view(self, stack=None, n=None):
        """{start, goal, step, steps, q, v}: (n = W, 14) torch views of a stack's interpolation state."""
        sp = (stack or self.stack).sp
        return {k: self.wp.to_torch(getattr(sp, '_' + k)).view(n or self.n, -1) for k in tie('flex_control').STATE_KEYS}

    def _capture(self, key, fn):
        if key not in self.graphs:
            wp = self.wp
            with wp.ScopedDevice(self.device):
                fn()                                   # compile outside the capture (one extra call, like env.py)
                wp.synchronize()
                with wp.ScopedCapture() as cap:
                    fn()
            self.graphs[key] = cap.graph
            return True
        return False

    def _health(self):
        K, wp, d = kernels(), self.wp, self.data
        wp.launch(K['contact_peak'], dim=int(d.naconmax), inputs=[d.nacon, d.contact.worldid, d.contact.dist, self.depth, self.contacts])
        wp.launch(K['iteration_peak'], dim=self.n, inputs=[d.solver_niter, self.iterations])

    def step(self, n):
        def run():
            self.depth.zero_()
            self.iterations.zero_()
            for _ in range(n):
                self.contacts.zero_()
                self.stack.before_substep_gpu(self.data)
                self.lock.launch(self.data)
                self.mjw.step(self.model, self.data)
                self._health()
        if not self._capture(('step', n), run):
            self.wp.capture_launch(self.graphs[('step', n)])

    def forward(self):
        """mjw.forward of all worlds as a captured graph: an eager call allocates the collision scratch (EPA,
        flex workspace; ~16 GB at 2048 worlds) anew from the pool on every reset, a graph keeps it from its first call."""
        with self.wp.ScopedDevice(self.device):
            if not self._capture(('forward',), lambda: self.mjw.forward(self.model, self.data)):
                self.wp.capture_launch(self.graphs[('forward',)])

    def take_overflow(self, data=None):
        """Per-world mjw OverflowType bits (torch) set since the last call, without ITERATIONS (Newton iteration cap,
        not a buffer or state fault); clears them."""
        from ars.app.learning.tasks.goal.raw_backend import take_overflow
        return take_overflow(self.wp.to_torch((self.data if data is None else data).overflow),
                             int(self.mjw.OverflowType.ALL & ~self.mjw.OverflowType.ITERATIONS))

    # -------------------------------------------------- hold test on a compact copy (twin) of the candidate worlds
    def _twin(self):
        import mujoco
        wp, mjw, n = self.wp, self.mjw, self.twin_n
        WR, C = tie('flex_wratchet'), tie('flex_control')
        if self.twin is None:
            self.twin = mjw.put_data(self.m, mujoco.MjData(self.m), nworld=n, nconmax=self.nconmax, njmax=self.njmax)
            self.twin_lock = WR.WRatchet(self.lock.rat, n, self.model)
            self.twin_stack = _same_stream(C.Stack(self.m, self.info, self.twin.ctrl.flatten(), n, self.m.opt.timestep, 1))
            self.twin_stack.sp.set_limits(self.stack.sp.speed_limits, self.stack.sp._accel.numpy())
            self.h_vb = wp.zeros((n, 4), dtype=int)
            self.h_nvb = wp.zeros(n, dtype=int)
            self.h_i = wp.zeros(1, dtype=int)

    def _gather(self, dst, src, idx):
        """dst world i = src world idx[i] for every per-world array of a Data struct (leading dimension nworld). The rest
        (contact and constraint buffers, counters) is rebuilt by the next step's collision and constraint passes."""
        t = self.wp.to_torch
        for f in dataclasses.fields(src):
            a = getattr(src, f.name)
            if isinstance(a, self.wp.array):
                b = getattr(dst, f.name)
                if a.ndim and a.shape[0] == self.n and b.shape[0] == self.twin_n:
                    t(b).copy_(t(a)[idx])
            elif dataclasses.is_dataclass(a):
                self._gather(getattr(dst, f.name), a, idx)

    def _hold_block(self, k, head, RC, force, ramp):
        wp, mjw, WR = self.wp, self.mjw, tie('flex_wratchet')

        def run():
            for _ in range(k):
                wp.launch(WR.hold_force, dim=self.twin_n, inputs=[self.twin.xpos, self.twin.xquat, self.twin.xipos, self.h_vb,
                          self.h_nvb, int(head), wp.mat33(*np.asarray(RC).ravel()), float(force), float(ramp / self.m.opt.timestep),
                          self.h_i, self.twin.xfrc_applied])
                self.twin_stack.before_substep_gpu(self.twin)
                self.twin_lock.launch(self.twin)
                mjw.step(self.model, self.twin)
                wp.launch(WR.inc, dim=1, inputs=[self.h_i])
        return run

    HOLD_BLOCK = 100              # substeps per captured hold-test graph (launched T / dt / HOLD_BLOCK times)

    def _hold_blocks(self, T):
        nstep = int(round(T / self.m.opt.timestep))
        if nstep % (2 * self.HOLD_BLOCK):
            raise ValueError(f'hold test of {nstep} substeps is not a whole even number of {self.HOLD_BLOCK}-substep blocks')
        return nstep // self.HOLD_BLOCK

    def warm_hold(self, head, RC, force, T, ramp):
        """Compile and capture the hold-test block graph (on the twin, test disabled: nvb = 0). The mid-test advance is
        read after half the blocks (the expert reads it at the half time)."""
        with self.wp.ScopedDevice(self.device):
            self._hold_blocks(T)
            self._twin()
            self._capture(('hold', self.HOLD_BLOCK), self._hold_block(self.HOLD_BLOCK, head, RC, force, ramp))

    def hold_test(self, idx, vb, nvb, T):
        """Run the expert hold test on copies of worlds idx (k <= twin_n, the twin's other slots repeat idx[-1] with the
        force off); returns (advance at T/2, lock view after, finite), each for the k worlds. vb (k, 4) int32 bodies the
        force is spread over, nvb (k,) their count (0 = no force). The twin lock shares the model's per-world tendon
        ranges (rows < twin_n); the main lock rewrites all rows at its next launch."""
        wp, k = self.wp, len(idx)
        if not 0 < k <= self.twin_n:
            raise ValueError(f'hold test of {k} worlds on a twin of {self.twin_n}')
        if ('hold', self.HOLD_BLOCK) not in self.graphs:
            raise RuntimeError('call warm_hold() first')
        pad = torch.cat([idx, idx[-1:].expand(self.twin_n - k)])
        with wp.ScopedDevice(self.device):
            self._gather(self.twin, self.data, pad)
            L, TL = self.lock_view(), self.lock_view(self.twin_lock)
            for f in L:
                TL[f].copy_(L[f][pad])
            S, TS = self.stack_view(), self.stack_view(self.twin_stack, self.twin_n)
            for f in S:                              # the robot keeps its commanded waypoints through the stack
                TS[f].copy_(S[f][pad])
            wp.to_torch(self.twin.xfrc_applied).zero_()
            wp.to_torch(self.h_vb)[:k] = vb
            wp.to_torch(self.h_nvb).zero_()
            wp.to_torch(self.h_nvb)[:k] = nvb
            self.h_i.zero_()
            blocks = self._hold_blocks(T)
            for i in range(blocks):
                wp.capture_launch(self.graphs[('hold', self.HOLD_BLOCK)])
                if i == blocks // 2 - 1:
                    mid = TL['advance'][:k].clone()
            after = {f: v[:k].clone() for f, v in TL.items()}
            finite = torch.isfinite(wp.to_torch(self.twin.qpos)[:k]).all(1)
        return mid, after, finite


class FlexTieBackend:
    """base.contracts.learning.backend.Backend of the nominal flex cable tie (module docstring). ``config``: the task
    profile's backend block (DEFAULTS)."""

    columns = SHARED + EXTRA
    execution = None

    def __init__(self, *, worlds, device, config=None, robot_xml=None):
        import mujoco
        cfg = {**DEFAULTS, **(config or {})}
        if unknown := set(cfg) - set(DEFAULTS):
            raise ValueError(f'cable-tie backend: unknown fields {sorted(unknown)}')
        self.cfg = cfg
        self.worlds, self.device = int(worlds), torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('the cable-tie backend runs on MuJoCo-Warp: a CUDA device')
        m, d, info, rat = build_model(robot_xml)
        self.m, self.info, self.rat = m, info, rat
        self.control_hz = 1.0 / m.opt.timestep
        self.phys = FlexWarp(m, d, info, rat, self.worlds, int(cfg['nconmax']), int(cfg['njmax']), str(self.device),
                             int(cfg['solver_iterations']), cfg['solver_tolerance'],
                             hold_worlds=cfg['hold_worlds'] or max(64, self.worlds // 8))
        self.goal_fns = tie('success').TieFeatures(m, info, rat, self.device, cfg)
        self.program = tie('success').TieProgram(int(info['tie_body']) - 1, self.worlds, self.device)
        self.confirm_every, self.confirm_slots = int(cfg['check_every']), self.phys.twin_n
        wp = self.phys.wp
        t = wp.to_torch
        d = self.phys.data
        self._raw = {f: t(getattr(d, f)) for f in ('qpos', 'qvel', 'ctrl', 'xpos', 'xquat', 'xipos', 'site_xpos', 'site_xquat',
                                                  'flexvert_xpos', 'cvel', 'subtree_com', 'qacc_warmstart', 'plastic')}
        nb = m.nbody - 1
        self._body_q = torch.zeros((self.worlds, nb, 7), device=self.device)
        self._body_qd = torch.zeros((self.worlds, nb, 6), device=self.device)
        self._root = torch.as_tensor(m.body_rootid[1:], dtype=torch.long, device=self.device)
        self._view = dict(body_q=self._body_q, body_qd=self._body_qd, joint_q=self._raw['qpos'], joint_qd=self._raw['qvel'],
                          ctrl=self._raw['ctrl'])
        self._teeth0 = torch.zeros(self.worlds, dtype=torch.long, device=self.device)
        self._acts = torch.as_tensor(self.phys.stack.acts, dtype=torch.long, device=self.device)
        self._zeros_f = torch.zeros(self.worlds, device=self.device)
        self._cap = torch.full((self.worlds,), int(m.opt.iterations), dtype=torch.int32, device=self.device)
        self.phys.warm_hold(self.goal_fns.head, rat.RC, float(cfg['success_force_n']), float(cfg['hold_s']), float(cfg['hold_ramp_s']))
        self.hold_stats = dict(checks=0, checked_worlds=0, hold_overflow=0)
        del mujoco

    # -- Backend surface
    def actuation(self, robot, tcp, speed_fraction):
        from ars.base.contracts.learning.backend import Actuation
        import mujoco
        C, m = tie('flex_control'), self.m
        stack = self.phys.stack
        if speed_fraction is not None and speed_fraction != stack.fraction:
            names, speed, accel, _, _ = C.limits(m, stack.acts, speed_fraction)
            stack.sp.set_limits(speed, accel)
            stack.fraction, stack.speed = speed_fraction, speed
        names = list(stack.names)
        joints = [m.joint(int(m.actuator_trnid[a, 0])).name for a in stack.acts]
        robot_joints = [j for j in range(m.njnt) if m.joint(j).name.split('__')[0] in tie('scene').ARMS]
        rated = np.full(m.nv, np.inf)
        packs = C._packs()
        import json
        for a, name in zip(stack.acts, names):
            instance, local = name.split('__', 1)
            row = json.loads((packs[instance] / 'part.json').read_text())['actuator_limits'][local]
            rated[m.jnt_dofadr[m.actuator_trnid[a, 0]]] = C._si(row['max_speed']['value'], row['speed_unit'])
        site = int(self.info['left_grasp'])
        free = {b - 1: dict(com=tuple(float(x) for x in m.body_ipos[b])) for b in range(1, m.nbody)
                if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE}
        w, x, y, z = (float(v) for v in m.site_quat[site])
        return Actuation(
            setpoints=stack.sp, arm=tuple(names), joints=tuple(joints), gripper=(),
            actuators={n: int(a) for n, a in zip(names, stack.acts)},
            ranges={n: tuple(float(v) for v in m.actuator_ctrlrange[a]) for n, a in zip(names, stack.acts)},
            coordinates={m.joint(j).name: int(m.jnt_qposadr[j]) for j in robot_joints},
            dofs={m.joint(j).name: int(m.jnt_dofadr[j]) for j in robot_joints},
            tcp_body=int(m.site_bodyid[site]) - 1, tcp_local=(*(float(v) for v in m.site_pos[site]), x, y, z, w), substeps=1,
            free_bodies=free, robot_bodies=frozenset(b - 1 for b in range(1, m.nbody) if m.body(b).name.split('__')[0] in tie('scene').ARMS),
            velocity_limits=tuple(float(v) for v in rated))

    def layout(self):
        from ars.app.learning.init_state.recordings import mujoco_layout
        return mujoco_layout(self.m)

    def step(self, control_steps):
        self.phys.step(int(control_steps))

    def write_rows(self, rows, *, worlds=None, mask=None):
        from ars.app.learning.tasks.goal.raw_backend import write_selected
        if (worlds is None) == (mask is None):
            raise ValueError('write_rows: worlds or mask')
        if not bool(mask.any() if worlds is None else len(worlds)):
            return        # RLEnv resets the done worlds every step: no forward (of all worlds) when none ended, as flex_env
        put = lambda dst, values: write_selected(dst, values, worlds=worlds, mask=mask)
        raw, L = self._raw, self.phys.lock_view()
        put(raw['qpos'], rows['joint_q'])
        put(raw['qvel'], rows['joint_qd'])
        put(raw['ctrl'], rows['ctrl'])
        put(raw['qacc_warmstart'], rows['qacc_warmstart'])
        if raw['plastic'].shape[1]:
            put(raw['plastic'], rows['plastic'])
        lock = rows['lock']
        for i, k in enumerate(('latched', 'advance', 'bias')):
            put(L[k], lock[:, i])
        put(L['j'], lock[:, 3].round())   # pawl column the recording's last ratchet pass found (observed, rewarded)
        # the stack holds the rows' inputs; RLEnv resumes the recorded ramps (control_state) on top
        held = raw['ctrl'].index_select(1, self._acts)
        if mask is None:
            mask = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
            mask[worlds] = True
        self.phys.stack.sp.hold(held.contiguous(), mask=mask)
        self.phys.forward()

    def reset_geometry(self):
        """Placement of the head carries all independent flex vertices with it."""
        from ars.app.learning.init_state.mujoco_reset_world import MujocoResetGeometry
        import mujoco
        flex = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_FLEX, 'tie_strap')
        return MujocoResetGeometry(self.m, {int(self.info['tie_body']) - 1: flex})

    def reset_row(self, world=0):
        """Independent host copy of one generated state, in reset-set file order (channels, FIELDS).

        MuJoCo-Warp reports body poses from before the final integration. Recompute body kinematics at
        the saved joint coordinates, as TieRecorded does, without advancing or mutating the live world.
        """
        from ars.app.learning.init_state.recordings import mujoco_bodies
        from ars.app.learning.init_state.control_state import FIELDS
        raw = self._raw
        def copy(tensor):
            return tensor[world].detach().cpu().numpy().copy()
        columns = {name: copy(raw[key]) for name, key in (
            ('joint_q', 'qpos'), ('joint_qd', 'qvel'), ('ctrl', 'ctrl'),
            ('qacc_warmstart', 'qacc_warmstart'), ('plastic', 'plastic'))}
        poses, velocities = mujoco_bodies(self.m, columns['joint_q'], columns['joint_qd'], columns['ctrl'])
        lock = self.phys.lock_view()
        stack = self.phys.stack_view()
        return dict(**columns, body_q=poses.ravel(), body_qd=velocities.ravel(),
                    lock=np.asarray([copy(lock[k]) for k in ('latched', 'advance', 'bias', 'j')], np.float32),
                    control_state=np.stack([copy(stack[k]) for k in FIELDS], axis=-1).astype(np.float32))

    def _kin(self):
        r = self._raw
        return dict(xpos=r['xpos'], xmat=quat2mat(r['xquat']), site_xpos=r['site_xpos'], site_xmat=quat2mat(r['site_xquat']),
                    flexvert_xpos=r['flexvert_xpos'])

    def view(self):
        r = self._raw
        self._body_q[..., :3].copy_(r['xpos'][:, 1:])
        self._body_q[..., 3:].copy_(r['xquat'][:, 1:])
        cvel = r['cvel'][:, 1:]                                         # [angular, linear] at the subtree COM of the root
        offset = r['xpos'][:, 1:] - r['subtree_com'][:, self._root]
        self._body_qd[..., :3].copy_(cvel[..., 3:] + torch.cross(cvel[..., :3], offset, dim=-1))
        self._body_qd[..., 3:].copy_(cvel[..., :3])
        return self._view

    def health(self):
        from ars.app.learning.tasks.goal.raw_backend import raw_health, take_overflow
        from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS
        t = self.phys.wp.to_torch
        bits = take_overflow(t(self.phys.data.overflow), MUJOCO_CAPACITY_BITS)
        return raw_health(bits, nonfinite=self._zeros_f, depth=t(self.phys.depth), robot_contact=self._zeros_f,
                          count=t(self.phys.contacts), iterations=t(self.phys.iterations), cap=self._cap)

    def _goal_state(self):
        g = self.goal_fns
        kin = self._kin()
        f = g.features(kin, self.phys.lock_view())
        open_frac, clear = g.released(kin, f, self.phys.stack.sp.target)
        return kin, f, open_frac, clear

    def candidates(self, view):
        """(W,) bool success candidates (success.py), to be confirmed by the hold test; graph-safe."""
        _, f, open_frac, clear = self._goal_state()
        return self.goal_fns.candidates(f, open_frac, clear, self._teeth0)

    def goal(self, view, time_s):
        return tie('success').TieGoal(self.candidates(view))

    def potential(self, view):
        _, f, open_frac, clear = self._goal_state()
        return self.goal_fns.potential(f, open_frac, clear)

    def reset_goal(self, worlds):
        teeth = self.goal_fns.features(self._kin(), self.phys.lock_view())['teeth']
        if worlds.dtype == torch.bool:
            self._teeth0.copy_(torch.where(worlds, teeth, self._teeth0))
        else:
            self._teeth0[worlds] = teeth[worlds]

    def confirm(self, worlds):
        """The expert hold test (flex_expert.FlexExpert.hold_test on the device, flex_env._success_test) of the given
        worlds (index tensor, at most confirm_slots) on the twin: 10 N on the strap 6 mm in front of the pawl point
        against the feed, the reaction on the head, hold_s with a hold_ramp_s ramp, the robot holding its waypoints.
        Returns (k,) bool: back <= HOLD_TOL_M behind the latch, still over the second half, finite. Eager; syncs."""
        S = tie('success')
        if len(worlds) == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        _, f, _, _ = self._goal_state()
        vb = self.goal_fns.hold_columns(f)[worlds].int()
        mid, after, finite = self.phys.hold_test(worlds, vb, torch.full_like(worlds, 4).int(), float(self.cfg['hold_s']))
        back = f['latched'][worlds] - after['advance']
        self.hold_stats['checks'] += 1
        self.hold_stats['checked_worlds'] += len(worlds)
        self.hold_stats['hold_overflow'] += int((self.phys.take_overflow(self.phys.twin)[:len(worlds)] != 0).sum())
        return (back <= S.HOLD_TOL_M) & ((mid - after['advance']).abs() < 1e-4) & finite

    def capacity(self):
        from ars.app.learning.tasks.goal.raw_backend import raw_capacity
        d = self.phys.data
        return raw_capacity(self.phys.wp.to_torch(d.nefc), njmax=d.njmax, naconmax=d.naconmax, worlds=self.worlds)

    # -- optional hooks
    def fields(self):
        g = self.goal_fns
        return {'tie.state': ('world', lambda view: g.state(self._kin(), g.features(self._kin(), self.phys.lock_view()))),
                'tie.grasp_sites': ('proprio', lambda view: g.grasp_sites(self._kin()))}

    def extra_faults(self, view):
        """A strap vertex faster than the shared body-speed bound (env.DIVERGED_BODY_V, 20 m/s): a QACC blow-up."""
        from ars.app.learning.tasks.goal.env import DIVERGED_BODY_V
        v = view['joint_qd'][:, self.goal_fns.vert_dofs].view(self.worlds, -1, 3)
        return torch.linalg.vector_norm(v, dim=2).amax(1) > DIVERGED_BODY_V

    def close(self):
        torch.cuda.set_stream(torch.cuda.default_stream(self.device))


# ---------------------------------------------------------------- the task profile (rl-task.json)
PROFILE = HERE / 'rl-task.json'


def profile(reset_set_sha256, path=PROFILE):
    """(task, rl, backend config) of the task profile: ``rl`` the validated ars.rl-task.v3 (its task.definition is the
    task document), ``task`` what RLEnv reads of a task (terminate_on_success), the config its "backend" block (not part
    of the rl-task schema: popped before validation)."""
    import json
    from types import SimpleNamespace
    from ars.app.learning.ppo.runner import rl_task
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    config = doc.pop('backend', {})
    definition = doc['task'].pop('definition')
    rl = rl_task(definition, doc, reset_set_sha256)
    return SimpleNamespace(terminate_on_success=bool(definition.get('terminate_on_success', True))), rl, config


def make_env(reset_set, *, worlds, device, gamma, seed=0, path=PROFILE, config=None, robot_xml=None):
    """RLEnv (ars.app.learning.tasks.goal.env) of the profile on a FlexTieBackend over ``reset_set`` (a ResetSet);
    ``config`` updates the profile's backend block."""
    from ars.app.learning.tasks.goal.env import RLEnv
    task, rl, profiled = profile(reset_set.sha256, path)
    backend = FlexTieBackend(worlds=worlds, device=device, config={**profiled, **(config or {})}, robot_xml=robot_xml)
    try:
        return RLEnv(task, rl, reset_set, worlds=worlds, device=device, cache=None, gamma=gamma, seed=seed, backend=backend)
    except Exception:
        backend.close()
        raise
