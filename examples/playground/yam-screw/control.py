"""Arm control for the scripted expert on the ARS control stack (world.physics.control): IK on a kinematic copy,
joint-space and straight-line moves for both arms at once.

tcp target -> IK (Arm.ik / Arm.solve) -> joint_target -> JointSetpoints (interpolation + speed / acceleration limit,
the stack's L3) -> the pack's MuJoCo position actuators + the real controller's gravity feed-forward (L4). Every robot
actuator is a channel of ONE JointSetpoints: left joint1..6, left gripper, right joint1..6, right gripper (channels()).
Nothing here writes ctrl; the expert only produces joint_target waypoints, one per control tick (DEC substeps), each
ramped over the tick (set(targets, steps=DEC)), exactly as an RL policy step is. Limits (Stack): the pack's datasheet
speed (part.json actuator_limits) x |d input / d joint| x speed_fraction (YS_SPEED_FRACTION, default the contract's
RL_SPEED_FRACTION), acceleration = speed / ACCEL_RAMP_S, range = the actuator ctrlrange (world.physics.control.raw.channel_limits);
gravity feed-forward = (controller.json gravity_factor - 1) x qfrc_gravcomp (raw.GravityFeedForward).

Moves are planned inside those limits: joint-space and straight-line moves keep their path and are stretched in time
until the stack does not have to cut them (stretch()); gripper ramps likewise. The pack's joint PD (kp 80) with joint
friction 0.3 N m and the controller's gravity factors (1.1 / 1.2: over-compensation in simulation) leave up to about
0.015 rad of static error (2-4 mm at the pads); the expert, being privileged, adds the expected static error of the PD to
its joint_target (joint_target()), so the grasp site settles to < 0.1 mm."""
import math
import os
from pathlib import Path

import mujoco
import numpy as np

import scene as S
from ars.base.contracts.robots.control import RL_SPEED_FRACTION

DEC = 8                      # sim steps per control tick (4 ms at dt 0.5 ms)
FRIC_EPS = 0.001             # rad
MARGIN = 0.9                 # moves use this fraction of the stack's speed and acceleration limits
REPO = Path(__file__).resolve().parents[3]
ARM_PACK = REPO / 'content/robots/arms/yam-v1-linear-4310/manifest.json'     # both arms (yam-abc-bimanual composition)
SPEED_FRACTION = float(os.environ.get('YS_SPEED_FRACTION', '0')) or RL_SPEED_FRACTION
STATE_KEYS = ('start', 'goal', 'step', 'steps', 'q', 'v')
GOAL, SETPOINT = STATE_KEYS.index('goal'), STATE_KEYS.index('q')


def channels(info):
    """Actuator ids of the stack channels: both arms, joints then gripper."""
    return [int(a) for arm in S.ARMS for a in list(info[f'{arm}_act']) + [info[f'{arm}_grip']]]


def arm_slice(arm):
    k = S.ARMS.index(arm)
    return slice(7 * k, 7 * k + 7)


def limits(m, info, fraction=SPEED_FRACTION):
    """(names, speed, accel, lower, upper, gravity factors) per channel, by world.physics.control.raw."""
    from ars.world.physics.control import raw
    pack = raw.pack_control(str(ARM_PACK))
    names, speed, accel = [], [], []
    for arm in S.ARMS:
        acts = channels(info)[arm_slice(arm)]
        local = [m.actuator(a).name.split('__', 1)[1] for a in acts]
        sp, ac = raw.channel_limits(m, acts, [pack['actuator_limits'][n] for n in local], fraction, prefix=arm + '__')
        names += [m.actuator(a).name for a in acts]
        speed += list(sp)
        accel += list(ac)
    rng = m.actuator_ctrlrange[channels(info)]
    return (names, np.asarray(speed, np.float32), np.asarray(accel, np.float32), rng[:, 0].astype(np.float32),
            rng[:, 1].astype(np.float32), pack['gravity_factors'])


class Stack:
    """JointSetpoints of the 14 robot channels in ``worlds`` worlds of one model on a flat float32 ctrl array
    (MJWarp: mjw Data.ctrl flattened; CPU: a Warp CPU array that before_substep copies into MjData.ctrl), plus the
    gravity feed-forward of both arms."""

    def __init__(self, m, info, ctrl, worlds, substeps=DEC, fraction=SPEED_FRACTION):
        from ars.base.contracts.robots.control import ACCEL_RAMP_S, speed_fraction
        from ars.world.physics.control import raw
        from ars.world.physics.control.setpoints import JointSetpoints
        self.acts = channels(info)
        self.fraction, self.accel_ramp_s = speed_fraction(fraction), ACCEL_RAMP_S
        self.names, self.speed, self.accel, self.lower, self.upper, factors = limits(m, info, self.fraction)
        index = np.asarray([[w * m.nu + a for a in self.acts] for w in range(worlds)], np.int32)
        self.sp = JointSetpoints(ctrl, index, self.speed, self.accel, self.lower, self.upper, m.opt.timestep, names=self.names)
        self.gff = [raw.GravityFeedForward(m, factors, prefix=arm + '__') for arm in S.ARMS]
        self.factors = factors
        self.substeps, self.worlds, self.dt = int(substeps), int(worlds), float(m.opt.timestep)

    def describe(self):
        return dict(stack='world.physics.control.setpoints.JointSetpoints', channels=list(self.names),
                    speed=self.speed.tolist(), accel=self.accel.tolist(), lower=self.lower.tolist(), upper=self.upper.tolist(),
                    speed_fraction=self.fraction, accel_ramp_s=self.accel_ramp_s, waypoint_substeps=self.substeps,
                    substep_dt=self.dt, gravity_feedforward={f'{a}__{j}': f for a in S.ARMS for j, f in self.factors.items()})

    def command(self, targets, steps=None):
        """One waypoint per world (worlds, 14): host values, a torch tensor or a wp.array (graph-capturable)."""
        self.sp.set(targets, steps=steps or self.substeps)

    def before_substep(self, data):
        """Interpolation -> ctrl, then the gravity feed-forward; data = mjw Data (all worlds) or MjData (CPU)."""
        self.sp.before_substep()
        if isinstance(data, mujoco.MjData):
            data.ctrl[self.acts] = self.sp.ctrl.numpy()[self.acts]
        for g in self.gff:
            g.apply(data)

    def state_rows(self):
        """(worlds, 6, 14) float32 interpolation state in STATE_KEYS order."""
        st = self.sp.state()
        return np.stack([st[k].reshape(self.worlds, -1).astype(np.float32) for k in STATE_KEYS], 1)

    def restore_rows(self, rows):
        rows = np.asarray(rows)
        self.sp.restore({k: (np.rint(rows[:, i]).astype(np.int32) if k in ('step', 'steps') else rows[:, i].astype(np.float32)).reshape(-1)
                         for i, k in enumerate(STATE_KEYS)})


def rot_err(R, Rd):
    q, qd, e = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    mujoco.mju_mat2Quat(qd, np.ascontiguousarray(Rd).ravel())
    mujoco.mju_negQuat(q, q)
    mujoco.mju_mulQuat(e, qd, q)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, e, 1.0)
    return v


def rotvec(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    q, R = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, v / a, a)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def frame(x, z):
    """Site rotation from its x axis (pad width direction) and z axis (approach); y = z cross x is the closing axis."""
    z = np.asarray(z, float) / np.linalg.norm(z)
    x = np.asarray(x, float)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


SEEDS = [np.zeros(6), np.array([0.6, 0.3, 0.3, 0, 0.5, 0]), np.array([-0.6, 0.3, 0.3, 0, -0.5, 0]), np.array([0, 0.8, 1.0, 0, 0, 0]),
         np.array([0, -0.4, -0.4, 0.5, 0, 0]), np.array([0.8, 0, 0, -0.8, 0.8, 1.0]), np.array([-0.8, 0, 0, 0.8, -0.8, -1.0]),
         np.array([0, 0.3, 0.6, 0, 0.8, 1.5]), np.array([0, 0.3, 0.6, 0, 0.8, -1.5]), np.array([0, 0.3, 0.6, 0, -0.8, 1.5]),
         np.array([0, 0.3, 0.6, 0, -0.8, -1.5])]


class Arm:
    def __init__(self, m, info, name):
        self.m, self.name = m, name
        self.site = info[f'{name}_grasp']
        self.qadr, self.vadr = np.array(info[f'{name}_qadr']), np.array(info[f'{name}_vadr'])
        self.act, self.grip_act = info[f'{name}_act'], info[f'{name}_grip']
        jid = [m.dof_jntid[v] for v in self.vadr]
        self.lo, self.hi = m.jnt_range[jid, 0] + 0.01, m.jnt_range[jid, 1] - 0.01
        self.k = mujoco.MjData(m)
        self.q = S.HOME.copy()
        self.grip = 0.03
        self.kp = m.actuator_gainprm[self.act, 0].copy()
        self.fl = m.dof_frictionloss[self.vadr].copy()
        self.gfactor = np.ones(6)                       # the real controller's gravity compensation factor per joint (Control)
        self.target = None                              # (p, R) being held
        self.held = []                                  # carried bodies: (qpos address, position and rotation in the site frame, geoms)

    def fk(self, q):
        self.k.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.k)
        return self.k.site_xpos[self.site].copy(), self.k.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, p, R, q0, iters=1, lam=1e-4):
        """DLS steps from q0 on the kinematic copy; returns (q, pos err, rot err)."""
        k, m = self.k, self.m
        k.qpos[self.qadr] = q0
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, k)
            mujoco.mj_comPos(m, k)
            ep = p - k.site_xpos[self.site]
            er = rot_err(k.site_xmat[self.site].reshape(3, 3), R)
            if np.linalg.norm(ep) < 1e-5 and np.linalg.norm(er) < 1e-4:
                break
            mujoco.mj_jacSite(m, k, jp, jr, self.site)
            J = np.vstack([jp[:, self.vadr], 0.2 * jr[:, self.vadr]])
            e = np.concatenate([ep, 0.2 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            k.qpos[self.qadr] = np.clip(k.qpos[self.qadr] + np.clip(dq, -0.15, 0.15), self.lo, self.hi)
        mujoco.mj_kinematics(m, k)
        ep = p - k.site_xpos[self.site]
        er = rot_err(k.site_xmat[self.site].reshape(3, 3), R)
        return k.qpos[self.qadr].copy(), float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def solve(self, p, R, q0=None):
        """Global IK: from q0 (default: current command) and from seeds; the reachable solution nearest to q0."""
        q0 = self.q if q0 is None else q0
        best = None
        for s in [q0] + [np.clip(S.HOME + s, self.lo, self.hi) for s in SEEDS]:
            q, e1, e2 = self.ik(p, R, s, iters=200)
            if e1 < 3e-4 and e2 < 3e-3:
                c = float(np.abs(q - q0).max())
                if best is None or c < best[0]:
                    best = (c, q)
                if s is q0 and c < 1.0:
                    break
        return None if best is None else best[1]


class Control:
    def __init__(self, m, d, info, logic):
        self.m, self.d, self.info, self.logic = m, d, info, logic
        self.arm = {a: Arm(m, info, a) for a in S.ARMS}
        self.maxcon, self.hooks, self.nstep = 0, [], 0
        self.pressed = False
        self.backend = None          # backend(n, targets): gpu.attach / gpu_batch put the MJWarp loop here; None = MuJoCo C below
        self.stack = None            # CPU control stack (built on the first CPU tick)
        _, self.speed, self.accel, self.lower, self.upper, factors = limits(m, info)
        for A in self.arm.values():
            A.gfactor = np.asarray([float(factors.get(m.joint(m.dof_jntid[v]).name.split('__', 1)[1], 1.0)) for v in A.vadr])
        self.tick = DEC * m.opt.timestep
        self.scratch = mujoco.MjData(m)
        self.leaving = set()                            # own-link pairs a move may leave (see move)
        self.own = {a: set(int(g) for g in info[f'{a}_geoms']) for a in S.ARMS}

    def attach(self, a, *bodies):
        """From now on the collision checks move these free bodies with the hand of arm a (it is holding them)."""
        m, A = self.m, self.arm[a]
        ps, Rs = self.site(a)
        for b in bodies:
            geoms = {g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == b}
            A.held.append((int(m.jnt_qposadr[m.body_jntadr[b]]), Rs.T @ (self.d.xpos[b] - ps), Rs.T @ self.d.xmat[b].reshape(3, 3), geoms))

    def detach(self, a):
        self.arm[a].held = []

    def carried(self, a, q):
        """World poses [(p, R)] of the bodies arm a holds, with the arm at joints q."""
        p, R = self.arm[a].fk(q)
        return [(p + R @ pr, R @ Rr) for _, pr, Rr, _ in self.arm[a].held]

    def _place(self, k, a, q):
        """Arm a at joints q in data k: fingers at their commanded opening, held bodies in the hand."""
        A = self.arm[a]
        k.qpos[A.qadr] = q
        k.qpos[self.info[f'{a}_fq']] = A.grip
        quat = np.zeros(4)
        for (adr, _, _, _), (p, R) in zip(A.held, self.carried(a, q)):
            mujoco.mju_mat2Quat(quat, np.ascontiguousarray(R).ravel())
            k.qpos[adr:adr + 3], k.qpos[adr + 3:adr + 7] = p, quat

    def hits(self, a, q, margin=0.004, own_only=False, others=None):
        """Names of geom pairs closer than `margin` between arm a at joints q (with what it holds) and everything
        else: the other arm, objects, the table, and the arm's own non-adjacent links. The rest of the world is the
        current state, except the arms in `others` {arm: q}, which are placed there with what they hold."""
        m, k = self.m, self.scratch
        mujoco.mj_copyData(k, m, self.d)
        for b, qb in (others or {}).items():
            self._place(k, b, qb)
        self._place(k, a, q)
        arm = self.own[a]
        held = set().union(*(h[3] for h in self.arm[a].held))
        own = self.info[f'{a}_geoms'] + sorted(held)
        old = m.geom_margin[own].copy()
        m.geom_margin[own] = margin
        mujoco.mj_fwdPosition(m, k)
        m.geom_margin[own] = old
        out = []
        for cn in k.contact[:k.ncon]:
            a1, a2 = cn.geom1 in arm, cn.geom2 in arm
            o1, o2 = a1 or cn.geom1 in held, a2 or cn.geom2 in held
            names = tuple(m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in (cn.geom1, cn.geom2))
            if o1 != o2 and cn.dist < margin and not own_only:
                out.append(names)
            elif a1 and a2 and cn.dist < 0.25 * margin and not all('pad' in n or 'finger' in n for n in names)                     and names not in self.leaving:
                out.append(names)                  # the arm against itself (links, camera)
        return out

    def arms_hit(self, q, margin=0.01):
        """True if the two arms at joints q {arm: q} come within `margin` of each other."""
        m, k = self.m, self.scratch
        mujoco.mj_copyData(k, m, self.d)
        for a, qa in q.items():
            k.qpos[self.arm[a].qadr] = qa
        own = [g for a in q for g in self.info[f'{a}_geoms']]
        old = m.geom_margin[own].copy()
        m.geom_margin[own] = margin / 2
        mujoco.mj_fwdPosition(m, k)
        m.geom_margin[own] = old
        sets = list(self.own.values())
        return any((cn.geom1 in sets[0] and cn.geom2 in sets[1]) or (cn.geom1 in sets[1] and cn.geom2 in sets[0]) for cn in k.contact[:k.ncon])

    def clear_path(self, a, qs, n=24, margin=0.004):
        """First obstacle on the joint-space polyline from the current command through qs, or None if it is clear."""
        q0 = self.arm[a].q
        for q1 in qs:
            for i in range(1, n + 1):
                h = self.hits(a, q0 + (q1 - q0) * i / n, margin)
                if h:
                    return h[0]
            q0 = q1
        return None

    def plan(self, a, goal, margin=0.008, tries=400, seed=0):
        """Collision-free joint path for arm a from its current command to `goal` with everything else where it is now:
        the straight line if it is clear, else RRT-connect in joint space, shortened. List of waypoints, or None."""
        A = self.arm[a]
        res = 0.06

        def free(q0, q1):
            n = max(1, int(np.abs(q1 - q0).max() / res))
            return all(not self.hits(a, q0 + (q1 - q0) * k / n, margin) for k in range(1, n + 1))

        start = A.q.copy()
        if self.hits(a, goal, margin):
            return None
        if free(start, goal):
            return [goal]
        rng = np.random.default_rng(seed)
        trees = [[(start, -1)], [(goal, -1)]]

        def extend(tree, q):
            i = int(np.argmin([np.abs(n[0] - q).max() for n in tree]))
            d = q - tree[i][0]
            new = tree[i][0] + d * min(1.0, 0.3 / max(np.abs(d).max(), 1e-9))
            if not free(tree[i][0], new):
                return None
            tree.append((new, i))
            return new

        def trace(tree, i):
            out = []
            while i >= 0:
                out.append(tree[i][0])
                i = tree[i][1]
            return out

        for it in range(tries):
            ta, tb = trees[it % 2], trees[1 - it % 2]
            new = extend(ta, rng.uniform(A.lo, A.hi))
            if new is None:
                continue
            while True:                                  # connect the other tree towards the new node
                got = extend(tb, new)
                if got is None:
                    break
                if np.abs(got - new).max() < 1e-9:
                    pa, pb = trace(ta, len(ta) - 1)[::-1], trace(tb, len(tb) - 1)
                    path = pa + pb[1:] if it % 2 == 0 else pb[::-1] + pa[::-1][1:]
                    k = 0
                    while k < len(path) - 2:             # shortcut
                        j = len(path) - 1
                        while j > k + 1 and not free(path[k], path[j]):
                            j -= 1
                        path = path[:k + 1] + path[j:]
                        k += 1
                    return path[1:]
        return None

    def site(self, a):
        A = self.arm[a]
        return self.d.site_xpos[A.site].copy(), self.d.site_xmat[A.site].reshape(3, 3).copy()

    def joint_target(self):
        """This tick's waypoint of the 14 stack channels: per arm the IK joints plus the joint PD's expected static error
        (the gravity load the controller leaves: qfrc_bias - factor x qfrc_gravcomp, and Coulomb friction toward the
        IK joints), divided by kp; then the gripper."""
        d, out = self.d, []
        for a in S.ARMS:
            A = self.arm[a]
            e = A.q - d.qpos[A.qadr]
            load = d.qfrc_bias[A.vadr] - A.gfactor * d.qfrc_gravcomp[A.vadr] + A.fl * np.tanh(e / FRIC_EPS)
            out.append(np.r_[A.q + load / A.kp, A.grip])
        return np.concatenate(out).astype(np.float32)

    def sim(self, n=DEC):
        d = self.d
        target = self.joint_target()
        if self.backend is not None:
            return self.backend(n, target)
        if self.stack is None:
            import warp as wp
            self.stack = Stack(self.m, self.info, wp.array(d.ctrl.astype(np.float32), dtype=float, device='cpu'), 1, DEC)
        self.stack.command(target[None], steps=n)
        for _ in range(n):
            self.stack.before_substep(d)
            self.pressed = self.logic.step(self.m, d)
            mujoco.mj_step(self.m, d)
            self.nstep += 1
            for h in self.hooks:
                h(self)
        self.maxcon = max(self.maxcon, d.ncon)

    def stretch(self, T, dq, profile=1.875, accel_profile=5.774):
        """Duration of a move with joint change dq (per channel of one arm, 6 or 7 values; or the largest change per unit of
        the path parameter) so that its time profile (peak speed = profile x dq / T, peak acceleration = accel_profile x
        dq / T^2: min-jerk 1.875 / 5.774, linear ramp 1 / 0) stays inside MARGIN x the stack limits."""
        dq = np.abs(np.asarray(dq, float))
        sl = slice(0, len(dq))
        T = max(T, profile * float((dq / (MARGIN * self.speed[sl])).max()))
        if accel_profile:
            T = max(T, math.sqrt(accel_profile * float((dq / (MARGIN * self.accel[sl])).max())))
        return T

    def servo(self, a, p, R):
        A = self.arm[a]
        A.target = (np.array(p, float), np.array(R, float))
        A.q, _, _ = A.ik(p, R, A.q, iters=2)

    def hold(self, T, until=None):
        """Keep both arms on their last targets for T seconds, or until the callback returns True."""
        for _ in range(max(1, int(T / (DEC * self.m.opt.timestep)))):
            for a, A in self.arm.items():
                if A.target is not None:
                    self.servo(a, *A.target)
            self.sim()
            if until is not None and until():
                return True
        return False

    def joints(self, goals, T, tick=None):
        """Joint-space min-jerk move: goals {arm: q}. `tick` replaces the plain simulation tick (it must call sim)."""
        q0 = {a: self.arm[a].q.copy() for a in goals}
        T = max(self.stretch(T, q - q0[a]) for a, q in goals.items())
        n = max(1, int(T / (DEC * self.m.opt.timestep)))
        for i in range(n):
            s = (i + 1) / n
            s = s * s * s * (10 - 15 * s + 6 * s * s)
            for a, q in goals.items():
                self.arm[a].q = q0[a] + s * (q - q0[a])
            (tick or self.sim)()
        for a in goals:
            A = self.arm[a]
            A.target = A.fk(A.q)

    def move(self, a, q, T, tol=0.03, tick=None):
        """Collision-checked joint move of arm a to q (plan); the other arm keeps its command, or is driven by `tick`
        (see joints). T is the time of the whole move if it is a straight line in joint space. Returns None, or the
        reason the move could not be done."""
        A = self.arm[a]
        # links of the arm already touching each other at the start (a folded wrist): the move may leave that contact
        self.leaving = {h for h in self.hits(a, A.q, 0.008, own_only=True)}
        try:
            for margin in (0.008, 0.004, 0.0015):
                path = self.plan(a, q, margin)
                if path is not None:
                    break
            else:
                h = self.hits(a, q, 0.0015) or [self.clear_path(a, [q], margin=0.0015)]
                return f'no clear path ({" | ".join(h[0]) if h[0] else "planner gave up"})'
        finally:
            self.leaving = set()
        full = float(np.abs(q - A.q).max()) + 1e-9
        for q1 in path:
            self.joints({a: q1}, max(0.4, T * float(np.abs(q1 - A.q).max()) / full), tick)
        for _ in range(300):                             # let the arm come to rest on the goal (up to 1.2 s)
            (tick or self.sim)()
            e = float(np.abs(self.d.qpos[A.qadr] - q).max())
            if e < 0.5 * tol:
                break
        return None if e < tol else f'pose not reached (joint error {e:.3f} rad)'

    def goto(self, a, p, R, T, settle=0.6, tol=0.002):
        """Global IK to (p, R), collision-checked joint move, settle. None, or the reason it could not be done."""
        A = self.arm[a]
        q = A.solve(np.asarray(p, float), R)
        if q is None:
            return 'out of reach'
        why = self.move(a, q, T)
        if why is None:
            A.target = (np.array(p, float), np.array(R, float))
            self.hold(settle)
            e = float(np.linalg.norm(self.site(a)[0] - p))
            why = None if e < tol else f'pose not reached ({e * 1e3:.1f} mm off)'
        return why

    def line(self, moves, T, settle=0.4, until=None):
        """Straight-line moves {arm: (p, R)} from the arms' current targets; orientation interpolated on the geodesic."""
        start = {a: self.arm[a].target for a in moves}
        rv = {a: rot_err(start[a][1], moves[a][1]) for a in moves}
        for a, (p, R) in moves.items():                  # joint change per unit path parameter along the straight line
            A, q, k = self.arm[a], self.arm[a].q.copy(), 16
            rate = np.zeros(6)
            for i in range(1, k + 1):
                s = i / k
                q1, _, _ = A.ik(start[a][0] + s * (np.asarray(p) - start[a][0]), rotvec(s * rv[a]) @ start[a][1], q, iters=20)
                rate = np.maximum(rate, np.abs(q1 - q) * k)
                q = q1
            T = self.stretch(T, rate)
        n = max(1, int(T / (DEC * self.m.opt.timestep)))
        for i in range(n):
            s = (i + 1) / n
            s = s * s * s * (10 - 15 * s + 6 * s * s)
            for a, (p, R) in moves.items():
                self.servo(a, start[a][0] + s * (np.asarray(p) - start[a][0]), rotvec(s * rv[a]) @ start[a][1])
            for a, A in self.arm.items():
                if a not in moves and A.target is not None:
                    self.servo(a, *A.target)
            self.sim()
            if until is not None and until():
                return True
        if settle:
            return self.hold(settle, until=until)
        return False

    def fine(self, a, err, tol, T=2.0, ki=0.04, rate=None, n_ok=15, vmax=0.02):
        """Integral servo on a measured error: every tick the target moves by ki * err() (world vector, m) plus
        rate * tick (a commanded drift, e.g. a slow descent). Stops when |err| < tol for n_ok ticks. Returns |err|.
        """
        A = self.arm[a]
        tick = DEC * self.m.opt.timestep
        ok = 0
        for _ in range(int(T / tick)):
            e = np.asarray(err(), float)
            p, R = A.target
            step = np.clip(ki * e, -vmax * tick, vmax * tick)
            if rate is not None:
                step = step + np.asarray(rate) * tick
            self.servo(a, p + step, R)
            for b, B in self.arm.items():
                if b != a and B.target is not None:
                    self.servo(b, *B.target)
            self.sim()
            ok = ok + 1 if np.linalg.norm(e) < tol else 0
            if ok >= n_ok and rate is None:
                break
        return float(np.linalg.norm(err()))

    def grip(self, a, q, T=0.5):
        A = self.arm[a]
        g0 = A.grip
        T = max(T, abs(q - g0) / (MARGIN * float(self.speed[arm_slice(a)][6])))
        n = max(1, int(T / (DEC * self.m.opt.timestep)))
        for i in range(n):
            A.grip = g0 + (q - g0) * (i + 1) / n
            for b, B in self.arm.items():
                if B.target is not None:
                    self.servo(b, *B.target)
            self.sim()

    def finger(self, a):
        return float(self.d.qpos[self.info[f'{a}_fq'][0]])
