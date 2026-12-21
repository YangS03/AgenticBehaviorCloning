"""Run-time law of the behaviour sidecar's mechanisms (base.contracts.scene.behavior.Mechanism) and its plain-MuJoCo form.

`MechanismRules.update(q, states)` runs once per control step with the joint positions it reads and the state values,
and returns what changed: detent drive targets, ratchet joint limits and lock friction. The Newton runtime
(ars.world.physics.effects.common.scene_rules.behavior.Behavior), the native MuJoCo scene (ars.world.scene.native_scene) and the mechanism checks
(agent_workflows_verified/checks/mechanisms.py) apply the same numbers to their models. friction_hold needs no run time
(compiled friction only).

`add_behavior_constraints`, `add_behavior_drives` and `NativeMechanisms` compile the sidecar onto a plain MuJoCo
model the way ARS compiles it for Newton. They live here, beside the law, so that planning scripts and the recon
checks share them without importing the physics runtime; mujoco is imported only when they are called.
"""
import math
from dataclasses import dataclass

from ars.base.contracts.scene.behavior import DETENT_DAMPING_S, HOLD_SOLIMP

# A detent's drive reaches hold_force 1/DETENT_CAPTURE of a gap away from a position and stays there up to the
# midpoint, so a load below hold_force leaves the joint in its click and one above it clicks the joint on.
DETENT_CAPTURE = 8.
# A joint with no MJCF range gets this finite range when a ratchet must move its limit (MuJoCo can only move a limit
# that exists at compile time).
RATCHET_FREE_RANGE = 1e4
RUNTIME_TYPES = ('detent', 'ratchet', 'lock')


def detent_gains(m):
    """(ke, kd) of a detent's position drive: hold_force over 1/DETENT_CAPTURE of the smallest gap."""
    ke = DETENT_CAPTURE * m.hold_force / m.spacing()
    return ke, m.damping if m.damping is not None else DETENT_DAMPING_S * ke


class MechanismRules:
    """joints: {joint name: (initial q, lower, upper, frictionloss)} as compiled, for every mechanism joint.
    `array` builds the ratchet stops (last tooth passed); the Newton runtime passes a numpy constructor so the stops
    are checkpointed with the behaviour state."""

    def __init__(self, mechanisms, joints, array=list):
        self.rows = tuple(m for m in mechanisms if m.type in RUNTIME_TYPES)
        self.joints = joints
        self.initial = [float(joints[m.joint][0]) for m in self.rows]
        self.stops = array(self.initial)
        self.applied = {}

    def reads(self):
        """Joints whose positions update() needs."""
        names = {m.joint for m in self.rows if m.type != 'lock'}
        return names | {m.when['joint'] for m in self.rows if m.when and 'joint' in m.when}

    def reset(self):
        self.stops[:] = self.initial
        self.applied.clear()

    def update(self, q, states):
        """{'targets' | 'limits' | 'friction': {joint: value}} holding only values that differ from the last call."""
        out = dict(targets={}, limits={}, friction={})
        for i, m in enumerate(self.rows):
            q0, lower, upper, friction = self.joints[m.joint]
            on = m.engaged(None if m.when is None else q[m.when['joint']] if 'joint' in m.when else states[m.when['state']])
            if m.type == 'detent':
                ke, _ = detent_gains(m)
                x = q[m.joint]
                cap = m.hold_force / ke
                out['targets'][m.joint] = x + min(max(m.nearest(x) - x, -cap), cap)
            elif m.type == 'ratchet':
                d, x = m.direction, q[m.joint]
                tooth = q0 + d * m.pitch * math.floor(d * (x - q0) / m.pitch + 1e-9)
                if not on or d * (tooth - self.stops[i]) > 0:
                    self.stops[i] = tooth
                stop = float(self.stops[i])
                out['limits'][m.joint] = (lower, upper) if not on else (max(lower, stop), upper) if d > 0 else (lower, min(upper, stop))
            else:
                out['friction'][m.joint] = m.hold_force if on else friction
        for kind, rows in out.items():
            for name in list(rows):
                key = (kind, name)
                if self.applied.get(key) == rows[name] or (kind == 'targets' and key in self.applied
                                                           and abs(self.applied[key] - rows[name]) < 1e-12):
                    del rows[name]
                else:
                    self.applied[key] = rows[name]
        return out


def add_behavior_constraints(world, behavior, joint=str, body=str):
    """Add the sidecar's equalities, screw-drive and friction-hold joint friction and ratchet limits to the MjSpec
    `world` as ARS compiles them (ars.world.physics.effects.common.scene_rules.behavior.build_behavior); `joint`/`body` map sidecar names to names in
    `world`. Returns the welds without relpose as (id, body1, body2): their relpose is the initial relative pose,
    filled in after compile."""
    import mujoco
    welds = []
    for c in behavior.constraints:
        coupled = c.type in ('joint', 'screw', 'gear')
        kind = mujoco.mjtEq.mjEQ_JOINT if coupled else dict(connect=mujoco.mjtEq.mjEQ_CONNECT, weld=mujoco.mjtEq.mjEQ_WELD)[c.type]
        data = [0.] * 12  # MuJoCo 3.17+: mjNEQDATA 12 (data[11] = weld auto-pose flag)
        data[:3] = c.anchor
        if coupled:
            j1, j2, data[:5] = c.coupling()
            objtype, n1, n2 = mujoco.mjtObj.mjOBJ_JOINT, joint(j1), joint(j2)
        else:
            objtype = mujoco.mjtObj.mjOBJ_BODY
            n1 = 'world' if c.body1 == 'world' else body(c.body1)
            n2 = body(c.body2)
        if c.type == 'weld':
            data[10] = c.torquescale
            if c.relpose is not None:
                x, y, z, w = c.relpose[3:]
                data[3:10] = [*c.relpose[:3], w, x, y, z]
            else:
                welds.append((c.id, n1, n2))
        e = world.add_equality(name=c.id, type=kind, objtype=objtype, name1=n1, name2=n2, active=c.active)
        e.data = [float(v) for v in data]
        if c.solref:
            e.solref = list(c.solref)
    for name, force in behavior.joint_friction().items():
        j = world.joint(joint(name))
        j.frictionloss = max(j.frictionloss, force)
        j.solimp_friction = list(HOLD_SOLIMP)
    for m in behavior.mechanisms:
        j = world.joint(joint(m.joint))
        if j is None or j.type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError(f'mechanism {m.id}: {m.joint} must be a hinge or slide')
        limited = j.limited == mujoco.mjtLimited.mjLIMITED_TRUE or (j.limited == mujoco.mjtLimited.mjLIMITED_AUTO and j.range[0] < j.range[1])
        if m.type == 'ratchet':
            if not limited:  # MuJoCo moves only a limit that exists at compile time
                j.limited, j.range = mujoco.mjtLimited.mjLIMITED_TRUE, [-RATCHET_FREE_RANGE, RATCHET_FREE_RANGE]
            j.solimp_limit = list(HOLD_SOLIMP)
    for drive in behavior.velocity_drives:
        name = joint(drive.joint)
        if world.joint(name).type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('behaviour drive requires a hinge or slide: ' + drive.joint)
        actuator = world.add_actuator(name='velocity/' + name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                      forcerange=[-drive.force_limit, drive.force_limit], forcelimited=1)
        actuator.set_to_velocity(drive.kv)
    if getattr(behavior, 'threads', ()):
        from ars.base.contracts.physics.threads import add_behavior_threads
        add_behavior_threads(world, behavior, body=body)
    return welds


def add_behavior_drives(m, d, behavior, joint=str):
    """Behaviour drives and detents on a compiled model as passive springs toward the current position (ARS: position
    actuators beside the joint's own MJCF spring, which Newton keeps as passive stiffness): the joint's stiffness k0
    becomes k0 + ke and its rest position the stiffness-weighted mean; extra damping kd. `joint` maps sidecar names to
    names in `m`. Returns {sidecar joint: Spring} for moving a target later (NativeMechanisms)."""
    import mujoco
    rows = [(x.joint, x.ke, x.kd) for x in behavior.drives if x.mode == 'position']
    rows += [(x.joint, *detent_gains(x)) for x in behavior.mechanisms if x.type == 'detent']
    springs = {}
    for name, ke, kd in rows:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint(name))
        a = m.jnt_qposadr[j]
        springs[name] = Spring(int(a), float(m.jnt_stiffness[j]), float(m.qpos_spring[a]), float(ke))
        m.jnt_stiffness[j] += ke
        m.dof_damping[m.jnt_dofadr[j]] += kd
        springs[name].aim(m, d.qpos[a])
    return springs


@dataclass(frozen=True)
class Spring:
    """A drive of stiffness `ke` sharing a joint (qpos address `adr`) with its own spring `k0` at rest `ref0`."""
    adr: int
    k0: float
    ref0: float
    ke: float

    def aim(self, m, target):
        m.qpos_spring[self.adr] = (self.k0 * self.ref0 + self.ke * float(target)) / (self.k0 + self.ke)


def drive_target(drive, speed, q, states):
    when = drive.when
    if when:
        value = q[when['joint']] if 'joint' in when else states[when['state']]
        if not (value > when['above'] if 'above' in when else value < when['below']):
            return 0.
    return speed


class NativeMechanisms:
    """The sidecar's run-time mechanisms (MechanismRules) on a compiled MjModel: call once per control step.
    Detent targets move the drive springs from add_behavior_drives, ratchets move jnt_range, locks set
    dof_frictionloss. State values for `when` are their initial values unless given (native scenes run no behaviour
    script)."""

    def __init__(self, m, d, behavior, springs, joint=str):
        import mujoco
        self.m, self.springs = m, springs
        rows = [x for x in behavior.mechanisms if x.type in RUNTIME_TYPES]
        names = {x.joint for x in rows} | {x.when['joint'] for x in rows if x.when and 'joint' in x.when}
        self.motors = [(drive, m.actuator('velocity/' + joint(drive.joint)).id) for drive in behavior.velocity_drives]
        names.update(d.when['joint'] for d, _ in self.motors if d.when and 'joint' in d.when)
        self.ids = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint(n)) for n in names}
        info = {}
        for n, j in self.ids.items():
            lower, upper = m.jnt_range[j] if m.jnt_limited[j] else (-math.inf, math.inf)
            info[n] = (float(d.qpos[m.jnt_qposadr[j]]), float(lower), float(upper), float(m.dof_frictionloss[m.jnt_dofadr[j]]))
        self.rules = MechanismRules(rows, info)
        self.read_joints = self.rules.reads() | {d.when['joint'] for d, _ in self.motors if d.when and 'joint' in d.when}
        self.states = {v.name: v.initial for v in behavior.state}
        self._drive(d, {n: d.qpos[m.jnt_qposadr[self.ids[n]]] for n in self.read_joints})

    def _drive(self, d, q):
        for drive, actuator in self.motors:
            d.ctrl[actuator] = drive_target(drive, drive.speed, q, self.states)

    def __call__(self, d):
        m = self.m
        q = {n: float(d.qpos[m.jnt_qposadr[self.ids[n]]]) for n in self.read_joints}
        self._drive(d, q)
        out = self.rules.update(q, self.states)
        for n, target in out['targets'].items():
            self.springs[n].aim(m, target)
        for n, limits in out['limits'].items():
            m.jnt_range[self.ids[n]] = limits
        for n, friction in out['friction'].items():
            m.dof_frictionloss[m.jnt_dofadr[self.ids[n]]] = friction
        return out
