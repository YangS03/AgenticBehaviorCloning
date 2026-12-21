"""Rows of the `trajectory` reset family (reset_sets.Builder), by params.state (TRAJECTORY_STATES).

`dynamic` (default): the expert's state at the sampled time as it is, moving: positions, velocities and the command
in effect (arm and gripper ctrl), with a small jitter that moves no velocity (arm joints and their commands by the same
offset, held objects rigidly with the TCP, the others in x/y and yaw). No relax and no settle: transient states (an
object tipping over, held up by momentum and contact) stay in the set. Such a row is checked from the row itself:
finite, initial penetration <= PENETRATION_M, the instant Goal not yet satisfied, and `check_steps` control steps with
the row's ctrl stay finite with body speeds under max_speed_m_s / max_angular_speed_rad_s (a state that explodes, not
one that moves; no tilt or support check: a tilt limit stood for "will settle").

Recovery rows (params.perturb, dynamic only; perturbations.py): the dynamic row pushed off by a rung of a size ladder
scaled by the expert's own motion, checked the same way (and, for a grasp offset, still held after hold_s).

`rest`: the expert's positions held at rest by the measured arm joints, jittered the same way, then the builder's
settle path (relax, rest validation, support and tilt).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.learning.reset_set import state_row

# params.state -> its own parameters: jitter (rad, m, deg); dynamic: control steps and speed limits of the check.
TRAJECTORY_STATES = {
    'dynamic': dict(joint_rad=.005, object_xy_m=.001, object_yaw_deg=2.5, check_steps=1, max_speed_m_s=10.,
                    max_angular_speed_rad_s=200., perturb=None),
    'rest': dict(joint_rad=.02, object_xy_m=.01, object_yaw_deg=15., relax_steps=100)}


def state_params(request, defaults, options):
    """(defaults, options) of a trajectory family request: those of its state; penetration_check is rest only."""
    state = request.get('state', defaults['state'])
    if state not in TRAJECTORY_STATES:
        raise ValueError(f'trajectory.state: one of {sorted(TRAJECTORY_STATES)}')
    options = options if state == 'rest' else {k: v for k, v in options.items() if k != 'penetration_check'}
    if request.get('events', defaults.get('events')) not in (None, False):
        from ars.app.learning.init_state import events
        request['events'] = events.params(request.get('events', defaults.get('events')))
    if request.get('perturb') not in (None, False):
        from ars.app.learning.init_state import perturbations
        if state != 'dynamic':
            raise ValueError('trajectory.perturb: dynamic rows only')
        request['perturb'] = perturbations.params(request['perturb'])
    return {**defaults, **TRAJECTORY_STATES[state]}, options


def write_row(builder, row):
    """Restore a row as RLEnv does: its coordinates, velocities and ctrl."""
    cols = builder.columns(row)
    builder.write(cols['joint_q'], cols['ctrl'], cols['joint_qd'])


def current_row(builder):
    """The builder's current state as a row, velocities kept."""
    return np.asarray(state_row(builder.e.snapshot(), builder.layout), np.float32)


def jitter(builder, q, ctrl, qd, params, rng, source, command):
    """Perturb the expert state (q, ctrl, qd) in place: command(dq) moves the arm joints (and their commands) by dq,
    held objects follow the TCP rigidly, the other task objects move in x/y and turn about their vertical. Returns the
    perturbation provenance."""
    from ars.app.learning.init_state.reset_sets import _pose
    builder.write(q, ctrl, qd)
    tcp0, poses = builder.tcp_pose(), builder.body_q()
    dq = rng.uniform(-params['joint_rad'], params['joint_rad'], len(builder.arm_q))
    command(dq)
    builder.write(q, ctrl, qd)
    tcp1 = builder.tcp_pose()
    delta = Rotation.from_quat(tcp1[3:]) * Rotation.from_quat(tcp0[3:]).inv()
    shifts = []
    for body in builder.objects:
        position, rotation = _pose(poses[body])
        if body in source['held']:
            moved, turned = tcp1[:3] + delta.apply(position - tcp0[:3]), delta * rotation
        else:
            moved = position + [*rng.uniform(-params['object_xy_m'], params['object_xy_m'], 2), 0.]
            turned = Rotation.from_euler('z', rng.uniform(-params['object_yaw_deg'], params['object_yaw_deg']), degrees=True) * rotation
        builder.place(q, body, moved, turned)
        shifts.append(float(np.linalg.norm(moved - position)))
    return dict(held=[builder.labels[b] for b in source['held']], joint_max_rad=float(np.abs(dq).max()),
                object_shift_m=max(shifts))


def rest_candidate(builder, params, rng, source):
    """(q, ctrl, info) of a rest row: the expert's positions, arm inputs = the measured (jittered) arm joints."""
    q, ctrl, info = builder.candidate('replay', params, rng, source['state'])
    def command(dq):
        builder.arm(q, ctrl, {name: q[c] + d for c, name, d in zip(builder.arm_q, builder.tcp['actuators'], dq)})
    info['perturbation'] = jitter(builder, q, ctrl, None, params, rng, source, command)
    return q, ctrl, info


def dynamic_candidate(builder, params, rng, source):
    """(q, qd, ctrl, perturbation) of a dynamic row: the expert state of `source` with its velocities and command."""
    if builder.board is not None:
        builder.board.nominal_pose()
    cols = builder.columns(np.asarray(state_row(source['state'], builder.layout), np.float32))
    q, qd, ctrl = (cols[c].astype(float) for c in ('joint_q', 'joint_qd', 'ctrl'))
    def command(dq):
        for coordinate, actuator, d in zip(builder.arm_q, builder.arm_u, dq):
            q[coordinate] += d
            ctrl[builder.actuators.index(actuator)] += d
    return q, qd, ctrl, jitter(builder, q, ctrl, qd, params, rng, source, command)


def board_offset(builder, q, ctrl, qd, held, rng):
    """Provenance ``fixed_body_offset`` of a trajectory row under spec.fixed_body_pose; every row gets one, so an RL
    reset never draws a board pose the row was not checked at. A row where the robot holds an object or touches a body
    the offset moves keeps the nominal board (Builder.board_pin). Any other row gets a drawn offset: the board group
    moves and the free bodies it carries move with it (pose and velocity, as root_pose.FixedBodyPose carries them),
    the robot stays; when that state penetrates more than PENETRATION_M the row keeps the nominal board instead.
    (q, ctrl, qd) is the written state; q and qd are edited in place and the result is left written."""
    from ars.app.learning.init_state.reset_sets import PENETRATION_M, _pose
    pinned = builder.board_pin(held)
    if builder.board is None or pinned:
        return pinned
    board, poses, q0, qd0 = builder.board, builder.body_q(), q.copy(), None if qd is None else qd.copy()
    board.apply(board.draw(rng))
    starts = {body: qd_start for body, _, _, qd_start, _ in builder.e.root_bodies().values()}
    for entry, spec in enumerate(board.entries):
        p, r = board.transform(entry)
        for body in builder.free:
            if not {builder.labels[body], builder.labels[body].split('/')[0]} & set(spec.get('carry', ())):
                continue
            position, rotation = _pose(poses[body])
            builder.place(q, body, p + r.apply(position), r * rotation)
            if qd is not None:
                s = starts[body]
                qd[s:s + 6] = np.concatenate((r.apply(qd[s:s + 3]), r.apply(qd[s + 3:s + 6])))
    builder.write(q, ctrl, qd)
    if builder.penetration() <= PENETRATION_M:
        return dict(fixed_body_offset=[list(o) for o in board.offsets])
    board.nominal_pose()
    q[:] = q0
    if qd is not None:
        qd[:] = qd0
    builder.write(q, ctrl, qd)
    return dict(fixed_body_offset=[[0., 0., 0.] for _ in board.entries])


def validate_dynamic(builder, row, params):
    """Measures of a dynamic row (penetration_m, speed_m_s, angular_speed_rad_s); raises Rejected. Restored from the
    row itself (as RLEnv restores it), not settled: the state may keep moving."""
    from ars.app.learning.init_state.reset_sets import PENETRATION_M, Rejected
    if not np.isfinite(row).all():
        raise Rejected('nonfinite')
    write_row(builder, row)
    penetration = builder.penetration()
    if penetration > PENETRATION_M:
        raise Rejected('penetration', penetration_m=penetration)
    builder.goal_verdict('trajectory', builder.e.snapshot(), params)
    builder.e.step(params['check_steps'])
    snapshot = builder.e.snapshot()
    velocity = np.asarray(snapshot['body_qd'], float)
    if not (np.isfinite(velocity).all() and np.isfinite(np.asarray(snapshot['body_q'], float)).all()):
        raise Rejected('nonfinite')
    speed = float(np.linalg.norm(velocity[:, :3], axis=1).max(initial=0.))
    spin = float(np.linalg.norm(velocity[:, 3:], axis=1).max(initial=0.))
    if speed > params['max_speed_m_s'] or spin > params['max_angular_speed_rad_s']:
        raise Rejected('exploded', speed_m_s=speed, angular_speed_rad_s=spin)
    return dict(penetration_m=penetration, speed_m_s=speed, angular_speed_rad_s=spin)


def perturbed_candidate(builder, params, rng, source):
    """(q, qd, ctrl, perturbation) of a recovery row (perturbations.py): the expert state of `source` pushed off by
    its rung."""
    from ars.app.learning.init_state import perturbations
    if builder.board is not None:
        builder.board.nominal_pose()
    cols = builder.columns(np.asarray(state_row(source['state'], builder.layout), np.float32))
    q, qd, ctrl = (cols[c].astype(float) for c in ('joint_q', 'joint_qd', 'ctrl'))
    perturbation = perturbations.perturb(builder, q, qd, ctrl, source, source['size'], params['perturb'], rng)
    return q, qd, ctrl, dict(held=[builder.labels[b] for b in source['held']], **perturbation)


def dynamic_row(builder, params, rng, source):
    """(row, perturbation) of one dynamic candidate before its checks (a recovery row when the source has a rung > 0);
    raises Rejected."""
    from ars.app.learning.init_state.reset_sets import Rejected
    try:
        candidate = perturbed_candidate if source.get('rung', 0) > 0 else dynamic_candidate
        q, qd, ctrl, perturbation = candidate(builder, params, rng, source)
        builder.write(q, ctrl, qd)
        perturbation.update(board_offset(builder, q, ctrl, qd, source['held'], rng))
        return current_row(builder), perturbation
    except FloatingPointError:
        raise Rejected('nonfinite') from None
    except RuntimeError as exc:
        raise Rejected('fault') from exc


def attempt_dynamic(builder, params, rng, source):
    """(row, provenance, measures) of one dynamic row (dynamic_row, then validate_dynamic and, for a grasp offset,
    the hold check); raises Rejected."""
    from ars.app.learning.init_state import perturbations
    from ars.app.learning.init_state.reset_sets import Rejected
    row, perturbation = dynamic_row(builder, params, rng, source)
    try:
        measures = validate_dynamic(builder, row, params)
        if source.get('rung', 0) > 0 and perturbation['space'] == 'grasp' and not perturbations.still_held(
                builder, row, source['held'], params['perturb']):
            raise Rejected('dropped')
    except FloatingPointError:
        raise Rejected('nonfinite') from None
    except RuntimeError as exc:
        raise Rejected('fault') from exc
    return row, dict(goal=False, **perturbation), measures
