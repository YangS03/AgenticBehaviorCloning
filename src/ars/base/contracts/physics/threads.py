"""Neutral run-time law for loose-body threaded engagement (base.contracts.scene.threads.ThreadedEngagement)
and its plain-MuJoCo form.

Zero Newton or Warp imports: pure pose/angle math and engagement state machine (`ThreadEngageRules`).
Cross-backend counterparts communicate only through this neutral pose/frame contract.
`add_behavior_threads` compiles the same carrier chain onto plain MuJoCo (`mujoco` imported lazily)."""
import math

from ars.base.contracts.scene.rules import unwrap_delta
from ars.base.contracts.scene.threads import HOLD_SOLIMP

# Turns tolerance below `turns` that counts as seated at the end stop.
SEAT_TOL_TURNS = 0.03
# Default weld/screw/friction constraint solref when not overridden (stiff, critically damped).
THREAD_SOLREF = (0.002, 1.0)
# Label prefix of every body, joint, shape and constraint a thread adds.
THREAD_PREFIX = '__thread/'
# Contact impedance of the first thread against an unengaged part.
STOP_SOLIMP = (0.99, 0.999, 0.0001, 0.5, 2.0)
# Carrier internal joint armatures: keeps slide/spin invweight0 well-conditioned so frictionloss and screw equality
# hold axial loads with < 0.02 mm compliance, while adding zero gravity and negligible reflected rotational inertia.
SLIDE_ARMATURE = 5.0
SPIN_ARMATURE = 2e-5
# Carrier phase-indexing joint gains & armature: stiffly locks arrival roll angle with zero spin-inertia penalty,
# and acts as an implicit, critically-damped torque sensor at the hard end stop (`tau = PHASE_KE * (q_phase - target)`).
PHASE_ARMATURE = 0.01
PHASE_KE = 200.0
PHASE_KD = 2.83

# State matrix columns per thread (saved verbatim in checkpoint array `native.behavior.threads`).
COL_ENGAGED = 0
COL_TURNS = 1
COL_SEATED = 2
COL_UNSCREWED = 3
COL_EVER_ENGAGED = 4
COL_IN_CAPTURE = 5
COL_CAPTURE_PHI = 6
COL_CAPTURE_ACC = 7
COL_TIGHTENED = 8
COL_SEAT_TORQUE = 9
COL_PHASE_TARGET = 10
COL_APPLIED_PHASE = 11
THREAD_STATE_COLS = 12


def quat_mul(a, b):
    """Multiply two xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_inv(q):
    """Inverse of a unit xyzw quaternion."""
    return (-q[0], -q[1], -q[2], q[3])


def quat_rot(q, v):
    """Rotate 3-vector `v` by unit xyzw quaternion `q`."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def thread_frame_quat(axis):
    """Deterministic unit xyzw quaternion whose local +Z equals unit 3-vector `axis`."""
    ax, ay, az = axis
    ref = (1.0, 0.0, 0.0) if abs(ax) < 0.9 else (0.0, 1.0, 0.0)
    dot = ref[0] * ax + ref[1] * ay + ref[2] * az
    ux, uy, uz = ref[0] - dot * ax, ref[1] - dot * ay, ref[2] - dot * az
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    ux, uy, uz = ux / un, uy / un, uz / un
    vx, vy, vz = ay * uz - az * uy, az * ux - ax * uz, ax * uy - ay * ux
    tr = ux + vy + az
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        qw = 0.25 * s
        qx = (vz - ay) / s
        qy = (ax - uz) / s
        qz = (uy - vx) / s
    elif ux > vy and ux > az:
        s = 2.0 * math.sqrt(max(1e-18, 1.0 + ux - vy - az))
        qw = (vz - ay) / s
        qx = 0.25 * s
        qy = (vx + uy) / s
        qz = (ax + uz) / s
    elif vy > az:
        s = 2.0 * math.sqrt(max(1e-18, 1.0 + vy - ux - az))
        qw = (ax - uz) / s
        qx = (vx + uy) / s
        qy = 0.25 * s
        qz = (ay + vz) / s
    else:
        s = 2.0 * math.sqrt(max(1e-18, 1.0 + az - ux - vy))
        qw = (uy - vx) / s
        qx = (ax + uz) / s
        qy = (ay + vz) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / n, qy / n, qz / n, qw / n)


def world_thread_frame(body_pose, end):
    """World (origin, xyzw quat) of `end`'s thread frame given `body_pose` [x,y,z,qx,qy,qz,qw]."""
    bp, bq = body_pose[:3], body_pose[3:7]
    off = quat_rot(bq, end.anchor)
    origin = (bp[0] + off[0], bp[1] + off[1], bp[2] + off[2])
    q = quat_mul(bq, thread_frame_quat(end.axis))
    return origin, q


def thread_relative_metrics(part_pose, cp_pose, spec):
    """Compute (axial_s, radial_r, align_angle_rad, rel_phi_rad) of `part`'s thread frame in `counterpart`'s frame.

    `axial_s` is positive along counterpart's screw-in advance axis (`a_c`).
    `rel_phi_rad` increases with positive right-hand rotation of `part` around `+a_c`."""
    p_c, q_c = world_thread_frame(cp_pose, spec.counterpart)
    p_p, q_p = world_thread_frame(part_pose, spec.part)
    a_c = quat_rot(q_c, (0.0, 0.0, 1.0))
    u_c = quat_rot(q_c, (1.0, 0.0, 0.0))
    v_c = quat_rot(q_c, (0.0, 1.0, 0.0))
    a_p = quat_rot(q_p, (0.0, 0.0, 1.0))
    u_p = quat_rot(q_p, (1.0, 0.0, 0.0))

    dx, dy, dz = p_p[0] - p_c[0], p_p[1] - p_c[1], p_p[2] - p_c[2]
    s = dx * a_c[0] + dy * a_c[1] + dz * a_c[2]
    rx, ry, rz = dx - s * a_c[0], dy - s * a_c[1], dz - s * a_c[2]
    r = math.sqrt(rx * rx + ry * ry + rz * rz)
    cos_a = max(-1.0, min(1.0, a_p[0] * a_c[0] + a_p[1] * a_c[1] + a_p[2] * a_c[2]))
    alpha = math.acos(cos_a)
    ux = u_p[0] * u_c[0] + u_p[1] * u_c[1] + u_p[2] * u_c[2]
    uy = u_p[0] * v_c[0] + u_p[1] * v_c[1] + u_p[2] * v_c[2]
    phi = math.atan2(uy, ux)
    return s, r, alpha, phi


def initial_carrier_state(part_pose, cp_pose, spec):
    """Initial (slide_q, spin_q, phase_q) for `spec` given initial poses of `part` and `counterpart`."""
    if spec.initial_turns <= 0.0:
        return (0.0, 0.0, 0.0)
    _, _, _, phi = thread_relative_metrics(part_pose, cp_pose, spec)
    slide_q = spec.initial_turns * spec.lead
    spin_q = spec.sign * spec.initial_turns * 2.0 * math.pi
    phase_q = phi - spin_q
    return (slide_q, spin_q, phase_q)


class ThreadEngageRules:
    """Per-control-step state machine for threaded engagement pairs.

    All persistent state lives inside `self.state` (`(len(threads), THREAD_STATE_COLS)` float array),
    so checkpointing `self.state` alone captures 100% of runtime state with zero hidden Python caches."""

    def __init__(self, threads, initial_phases=None, array=None):
        self.rows = tuple(threads)
        self.initial_phases = tuple(float(p) for p in (initial_phases or (0.0,) * len(self.rows)))
        factory = array if array is not None else (lambda shape: [[0.0] * shape[1] for _ in range(shape[0])])
        self.state = factory((len(self.rows), THREAD_STATE_COLS))
        self.reset()

    def reset(self):
        for i, spec in enumerate(self.rows):
            row = self.state[i]
            for j in range(THREAD_STATE_COLS):
                row[j] = 0.0
            phase = self.initial_phases[i]
            row[COL_PHASE_TARGET] = phase
            row[COL_APPLIED_PHASE] = phase
            if spec.initial_turns > 0.0:
                row[COL_ENGAGED] = 1.0
                row[COL_EVER_ENGAGED] = 1.0
                row[COL_TURNS] = float(spec.initial_turns)
                if spec.seat_torque is None and spec.initial_turns >= spec.turns - SEAT_TOL_TURNS:
                    row[COL_SEATED] = 1.0

    def update(self, part_poses, cp_poses, spin_qs, phase_qs=None, spin_rate=None):
        """Advance all thread engagement state machines by one control step.

        `spin_rate` (optional): `f(i)`, the part's angular velocity about the counterpart's axis relative to the
        counterpart [rad/s]; asked only when a pair is about to engage, because a part spinning past half a turn per
        step looks in its poses like one turning the other way.
        `phase_qs` (optional): current `T/phase` joint angles for implicit end-stop tightening-torque readout.
        Returns dict of sparse updates:
          - `eq_active`: `{i: bool}` when engagement toggles
          - `carrier_q`: `{i: (slide_q, spin_q, phase_q)}` when carrier joints must be indexed/reset
          - `phase_targets`: `{i: float}` when `T/phase` target changes
        """
        out = dict(eq_active={}, carrier_q={}, phase_targets={})
        for i, spec in enumerate(self.rows):
            row = self.state[i]
            sign = spec.sign
            if row[COL_ENGAGED] < 0.5:
                s, r, alpha, phi = thread_relative_metrics(part_poses[i], cp_poses[i], spec)
                in_cap = (abs(s) <= spec.capture_axial and r <= spec.capture_radial and alpha <= spec.capture_angle)
                if in_cap:
                    if row[COL_IN_CAPTURE] < 0.5:
                        row[COL_IN_CAPTURE] = 1.0
                        row[COL_CAPTURE_PHI] = phi
                        row[COL_CAPTURE_ACC] = 0.0
                        row[COL_PHASE_TARGET] = phi
                    else:
                        dphi = unwrap_delta(phi, row[COL_CAPTURE_PHI])
                        row[COL_CAPTURE_PHI] = phi
                        row[COL_CAPTURE_ACC] = max(0.0, row[COL_CAPTURE_ACC] + sign * dphi)
                        row[COL_PHASE_TARGET] = row[COL_PHASE_TARGET] + dphi

                    if row[COL_CAPTURE_ACC] >= spec.capture_turn and (spin_rate is None or sign * spin_rate(i) > 0.0):
                        s0 = min(max(s, 0.0), min(spec.capture_axial, 0.25 * spec.length))
                        turns0 = s0 / spec.lead
                        spin0 = sign * turns0 * 2.0 * math.pi
                        phase0 = phi - spin0
                        row[COL_ENGAGED] = 1.0
                        row[COL_EVER_ENGAGED] = 1.0
                        row[COL_UNSCREWED] = 0.0
                        row[COL_TURNS] = turns0
                        row[COL_SEATED] = 0.0
                        row[COL_TIGHTENED] = 0.0
                        row[COL_SEAT_TORQUE] = 0.0
                        row[COL_IN_CAPTURE] = 0.0
                        row[COL_CAPTURE_ACC] = 0.0
                        row[COL_PHASE_TARGET] = phase0
                        out['eq_active'][i] = True
                        out['carrier_q'][i] = (s0, spin0, phase0)
                else:
                    row[COL_IN_CAPTURE] = 0.0
                    row[COL_CAPTURE_ACC] = 0.0
            else:
                spin_q = float(spin_qs[i])
                turns_now = (sign * spin_q) / (2.0 * math.pi)
                if turns_now <= -spec.disengage_turns:
                    row[COL_ENGAGED] = 0.0
                    row[COL_TURNS] = 0.0
                    row[COL_SEATED] = 0.0
                    row[COL_UNSCREWED] = 1.0
                    row[COL_TIGHTENED] = 0.0
                    row[COL_SEAT_TORQUE] = 0.0
                    row[COL_IN_CAPTURE] = 0.0
                    row[COL_CAPTURE_ACC] = 0.0
                    out['eq_active'][i] = False
                    out['carrier_q'][i] = (0.0, 0.0, float(row[COL_PHASE_TARGET]))
                else:
                    row[COL_TURNS] = max(0.0, min(turns_now, spec.turns))
                    at_stop = turns_now >= spec.turns - SEAT_TOL_TURNS
                    if spec.seat_torque is not None:
                        if at_stop and phase_qs is not None:
                            tau = max(0.0, sign * PHASE_KE * (float(phase_qs[i]) - float(row[COL_PHASE_TARGET])))
                            row[COL_SEAT_TORQUE] = tau
                            if tau >= spec.seat_torque - 1e-9:
                                row[COL_TIGHTENED] = 1.0
                        else:
                            row[COL_SEAT_TORQUE] = 0.0
                            if not at_stop:
                                row[COL_TIGHTENED] = 0.0
                        row[COL_SEATED] = 1.0 if (at_stop and row[COL_TIGHTENED] > 0.5) else 0.0
                    else:
                        row[COL_SEAT_TORQUE] = 0.0
                        row[COL_SEATED] = 1.0 if at_stop else 0.0

            target_phase = float(row[COL_PHASE_TARGET])
            if abs(target_phase - float(row[COL_APPLIED_PHASE])) > 1e-12:
                out['phase_targets'][i] = target_phase
                row[COL_APPLIED_PHASE] = target_phase
        return out

    def states(self):
        """Scalar goal/snapshot readouts keyed by `<id>.{engaged,turns,seated,unscrewed[,torque]}`."""
        out = {}
        for i, spec in enumerate(self.rows):
            row = self.state[i]
            out[f'{spec.id}.engaged'] = float(row[COL_ENGAGED])
            out[f'{spec.id}.turns'] = float(row[COL_TURNS])
            out[f'{spec.id}.seated'] = float(row[COL_SEATED])
            out[f'{spec.id}.unscrewed'] = float(row[COL_UNSCREWED])
            if spec.seat_torque is not None:
                out[f'{spec.id}.torque'] = float(row[COL_SEAT_TORQUE])
        return out


def first_thread_stop(spec):
    """Contact geometry that stops an unengaged part at the thread mouth: (cylinder radius, cylinder half length,
    cylinder centre z on the carrier slide, sphere radius, sphere centres in the part's thread frame).

    The two collide with each other only. The carrier is locked at the mouth until engagement and then moves with the
    part, so the clearance between them stays open while the thread carries the load. The spheres stay close enough to
    the axis for a part tilted by `capture_angle` to touch within `capture_axial`."""
    clearance = 0.1 * min(spec.capture_axial, spec.lead)
    half = 0.5 * max(spec.length, spec.radius)
    ball = 0.1 * spec.radius
    reach = min(0.7 * spec.radius, 0.7 * spec.capture_axial / math.sin(min(spec.capture_angle, 0.5 * math.pi)))
    centres = tuple((x, y, -ball) for x, y in ((reach, 0.0), (0.0, reach), (-reach, 0.0), (0.0, -reach)))
    return spec.radius, half, clearance + half, ball, centres


def is_thread_part(label):
    """True for the hidden bodies and shapes a thread adds to a model: nothing to draw, and no contact to report."""
    return str(label).startswith(THREAD_PREFIX)


def thread_joint_names(thread_id):
    """Canonical internal carrier joint/equality names for a thread id."""
    p = f'{THREAD_PREFIX}{thread_id}'
    return dict(
        base=f'{p}/base',
        slide=f'{p}/slide',
        spin=f'{p}/spin',
        mount=f'{p}/mount',
        phase=f'{p}/phase',
        screw=f'{p}/screw',
        engage=f'{p}/engage',
        anchor=f'{p}/anchor',
        lock=f'{p}/lock',
        stop=f'{p}/stop',
        front=f'{p}/front',
    )


def add_behavior_threads(world, behavior, body=str):
    """Compile `behavior.threads` onto a plain MuJoCo `MjSpec` matching ARS Newton compilation."""
    if not behavior.threads:
        return
    import mujoco
    for spec in behavior.threads:
        names = thread_joint_names(spec.id)
        cp_name = 'world' if spec.counterpart.body == 'world' else body(spec.counterpart.body)
        part_name = body(spec.part.body)
        parent = world.worldbody if cp_name == 'world' else world.body(cp_name)
        q_c = thread_frame_quat(spec.counterpart.axis)
        q_p = thread_frame_quat(spec.part.axis)
        qc_wxyz = [q_c[3], q_c[0], q_c[1], q_c[2]]

        dis_s = spec.disengage_turns * spec.lead + 0.001
        dis_rad = spec.disengage_turns * 2.0 * math.pi + 0.05
        max_rad = spec.turns * 2.0 * math.pi
        spin_range = [-dis_rad, max_rad] if spec.sign > 0 else [-max_rad, dis_rad]

        b_slide = parent.add_body(name=names['slide'], pos=list(spec.counterpart.anchor), quat=qc_wxyz)
        b_slide.mass = 1e-3
        b_slide.inertia = [1e-5, 1e-5, 1e-5]
        j_sl = b_slide.add_joint(name=names['slide'], type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                                 limited=mujoco.mjtLimited.mjLIMITED_TRUE, range=[-dis_s, spec.length],
                                 armature=SLIDE_ARMATURE, frictionloss=spec.hold_force or 0.0)
        j_sl.solref_friction = list(THREAD_SOLREF)
        j_sl.solimp_friction = list(HOLD_SOLIMP)
        j_sl.solimp_limit = list(HOLD_SOLIMP)

        radius, half, centre, ball, balls = first_thread_stop(spec)
        b_slide.add_geom(name=names['stop'], type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=[0, 0, centre],
                         size=[radius, half, 0], contype=0, conaffinity=0, mass=0, group=3, rgba=[0, 0, 0, 0])
        for k, point in enumerate(balls):
            front = f"{names['front']}_{k}"
            pos = [a + b for a, b in zip(spec.part.anchor, quat_rot(q_p, point))]
            world.body(part_name).add_geom(name=front, type=mujoco.mjtGeom.mjGEOM_SPHERE, pos=pos, size=[ball, 0, 0],
                                           contype=0, conaffinity=0, mass=0, group=3, rgba=[0, 0, 0, 0])
            world.add_pair(geomname1=names['stop'], geomname2=front, condim=1, solref=list(THREAD_SOLREF),
                           solimp=list(STOP_SOLIMP))

        b_spin = b_slide.add_body(name=names['spin'])
        b_spin.mass = 1e-3
        b_spin.inertia = [1e-5, 1e-5, 1e-5]
        j_sp = b_spin.add_joint(name=names['spin'], type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                                limited=mujoco.mjtLimited.mjLIMITED_TRUE, range=spin_range,
                                damping=1e-3, armature=SPIN_ARMATURE, frictionloss=spec.spin_friction)
        j_sp.solref_friction = list(THREAD_SOLREF)
        j_sp.solimp_friction = list(HOLD_SOLIMP)
        j_sp.solimp_limit = list(HOLD_SOLIMP)

        b_mount = b_spin.add_body(name=names['mount'])
        b_mount.mass = 1e-3
        b_mount.inertia = [1e-5, 1e-5, 1e-5]
        b_mount.add_joint(name=names['phase'], type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1],
                          armature=PHASE_ARMATURE, damping=PHASE_KD)
        act = world.add_actuator(name=names['phase'], target=names['phase'], trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=PHASE_KE)

        eq_s = world.add_equality(name=names['screw'], type=mujoco.mjtEq.mjEQ_JOINT,
                                  objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=names['spin'], name2=names['slide'],
                                  active=True)
        eq_s.data = [*spec.screw_polycoef(), 0., 0., 0., 0., 0., 0., 0.]
        eq_s.solref = list(THREAD_SOLREF)
        eq_s.solimp = list(HOLD_SOLIMP)

        eq_l = world.add_equality(name=names['lock'], type=mujoco.mjtEq.mjEQ_JOINT,
                                  objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=names['slide'],
                                  active=spec.initial_turns <= 0.0)
        eq_l.data = [0.] * 12
        eq_l.solref = list(THREAD_SOLREF)
        eq_l.solimp = list(HOLD_SOLIMP)

        qi = quat_inv(q_p)
        ri = quat_rot(qi, (-spec.part.anchor[0], -spec.part.anchor[1], -spec.part.anchor[2]))
        eq_w = world.add_equality(name=names['engage'], type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=names['mount'], name2=part_name,
                                  active=spec.initial_turns > 0.0)
        eq_w.data = [0., 0., 0., ri[0], ri[1], ri[2], qi[3], qi[0], qi[1], qi[2], 1.0, 0.]
        eq_w.solref = list(spec.solref or THREAD_SOLREF)
        eq_w.solimp = list(HOLD_SOLIMP)
