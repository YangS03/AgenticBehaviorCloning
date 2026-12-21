"""Recovery perturbations of dynamic trajectory rows (RAP): the expert's state at time t, pushed off by a size that is a
multiple of how far the expert itself moves next. One ladder for every task: no per-task numbers.

Unit at a frame: how far the expert moves over the next `horizon_s` (TCP displacement for the robot, the largest object
displacement for the objects), at least `tcp_floor_m` and `object_floor` times the object's hull radius. A rung is a
multiple eps of the unit (params.eps); rung 0 is the unperturbed row of the trajectory family itself. Recovery rows are
taken every `stride_s` of trajectory time (0.2 s: every 5 Hz row), with at most `attempts` attempts per row.

Spaces (one drawn per attempt among those that apply at the frame):

    tcp:      the TCP moves by eps * unit_tcp in a random direction, same orientation (IK); held objects move with it
    object:   each free (not held) task object moves by eps * unit_object in a random x/y direction and turns about the
              vertical by the angle that moves its hull rim as far
    grasp:    a held object moves by eps * unit_tcp in a random direction relative to the fingers; it must still be
              held (still_held: it keeps its pose relative to the TCP while the arm is commanded to raise
              the TCP by tcp_floor_m for `hold_s`, gripper command kept)
    velocity: all joint velocities scale by U(0, 1 + eps / 4)

Rows are checked as every dynamic row is (trajectory_rows.validate_dynamic): finite, initial penetration <= 1 mm, the
Goal not satisfied, one control step without exploding. A rung that cannot be built at a frame within the attempt
budget is left out there (the build report counts rows per rung).
"""
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULTS = dict(eps=[.25, .5, 1., 2., 4.], horizon_s=.5, tcp_floor_m=.005, object_floor=.25, hold_s=.2,
                spaces=['tcp', 'object', 'grasp', 'velocity'], stride_s=.2, attempts=5)
SPACES = ('tcp', 'object', 'grasp', 'velocity')


def params(request):
    """Ladder parameters: DEFAULTS under the request (a dict, or True for the defaults)."""
    request = {} if request is True else dict(request)
    unknown = set(request) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'trajectory.perturb: unknown parameters {sorted(unknown)}')
    out = {**DEFAULTS, **request}
    if not out['eps'] or any(not e > 0 for e in out['eps']) or list(out['eps']) != sorted(out['eps']):
        raise ValueError('trajectory.perturb.eps: increasing positive multiples of the unit')
    if not out['stride_s'] > 0 or type(out['attempts']) is not int or out['attempts'] < 1:
        raise ValueError('trajectory.perturb: stride_s > 0 and attempts a positive integer')
    if not out['spaces'] or set(out['spaces']) - set(SPACES):
        raise ValueError(f'trajectory.perturb.spaces: a nonempty subset of {SPACES}')
    return out


def ladder(eps):
    """Rung sizes: 0 (the unperturbed row) then the eps multiples."""
    return [0., *map(float, eps)]


def units(times, tcp, objects, horizon_s, tcp_floor_m, object_floor_m):
    """(unit_tcp_m, unit_object_m) per frame: displacement over the next horizon_s (the last frame looks back), floored.
    times (n,), tcp (n, 3), objects (n, k, 3) at the same frames."""
    times, tcp, objects = np.asarray(times, float), np.asarray(tcp, float), np.asarray(objects, float)
    ahead = np.searchsorted(times, times + horizon_s).clip(max=len(times) - 1)
    behind = np.searchsorted(times, times - horizon_s).clip(min=0)
    other = np.where(ahead > np.arange(len(times)), ahead, behind)
    unit_tcp = np.linalg.norm(tcp[other] - tcp, axis=1)
    unit_object = np.linalg.norm(objects[other] - objects, axis=2).max(axis=1, initial=0.)
    return np.maximum(unit_tcp, tcp_floor_m), np.maximum(unit_object, object_floor_m)


def hull_radius(builder, body):
    """Largest distance of the body's collision hull from its centre of mass (m)."""
    from ars.app.learning.init_state import grasps
    from ars.world.physics.probes.inspection import body_geometry
    cache = builder.__dict__.setdefault('_rap_radius', {})
    if body not in cache:
        shapes = builder.body_geometry(body) if hasattr(builder, 'body_geometry') else body_geometry(builder.e, [body])[body]
        points = np.concatenate([h.points[h.vertices] for h in grasps.hulls(shapes)])
        cache[body] = float(np.linalg.norm(points - np.asarray(builder.free[body]['com'], float), axis=1).max())
    return cache[body]


def _direction(rng, planar=False):
    v = np.array([*rng.normal(size=2), 0. if planar else rng.normal()])
    return v / np.linalg.norm(v)


def spaces_at(params, source):
    """Spaces that apply at a frame: grasp needs a held object, object a free one."""
    out = []
    for space in params['spaces']:
        if space == 'grasp' and not source['held']:
            continue
        if space == 'object' and not source['free']:
            continue
        out.append(space)
    return out


def perturb(builder, q, qd, ctrl, source, size, params, rng):
    """Apply one perturbation of rung size `size` (multiple of the unit) to the expert state (q, qd, ctrl) in place;
    returns its provenance. Raises Rejected('ik') when the TCP target is out of reach."""
    from ars.app.learning.init_state.reset_sets import _pose
    space = source['space']
    unit_tcp, unit_object = source['unit_tcp_m'], source['unit_object_m']
    builder.write(q, ctrl, qd)
    poses, tcp0 = builder.body_q(), builder.tcp_pose()
    shift = 0.
    if space == 'tcp':
        target = tcp0[:3] + _direction(rng) * size * unit_tcp
        rotation = Rotation.from_quat(tcp0[3:])
        previous = {name: float(q[c]) for c, name in zip(builder.arm_q, builder.tcp['actuators'])}
        inputs = builder.solve(target, rotation, previous=previous)
        for coordinate, actuator, name in zip(builder.arm_q, builder.arm_u, builder.tcp['actuators']):
            ctrl[builder.actuators.index(actuator)] += inputs[name] - q[coordinate]
            q[coordinate] = inputs[name]
        builder.write(q, ctrl, qd)
        tcp1 = builder.tcp_pose()
        turn = Rotation.from_quat(tcp1[3:]) * Rotation.from_quat(tcp0[3:]).inv()
        for body in source['held']:
            position, orientation = _pose(poses[body])
            builder.place(q, body, tcp1[:3] + turn.apply(position - tcp0[:3]), turn * orientation)
        shift = float(np.linalg.norm(tcp1[:3] - tcp0[:3]))
    elif space == 'object':
        for body in source['free']:
            position, orientation = _pose(poses[body])
            step = size * unit_object
            yaw = rng.uniform(-1., 1.) * min(step / hull_radius(builder, body), np.pi / 4)
            builder.place(q, body, position + _direction(rng, planar=True) * step,
                          Rotation.from_euler('z', yaw) * orientation)
            shift = max(shift, step)
    elif space == 'grasp':
        body = source['held'][int(rng.integers(len(source['held'])))]
        position, orientation = _pose(poses[body])
        step = size * unit_tcp
        builder.place(q, body, position + _direction(rng) * step, orientation)
        shift = step
    elif space == 'velocity':
        scale = rng.uniform(0., 1. + size / 4.)
        qd *= scale
        shift = float(scale)
    else:
        raise ValueError(f'perturbation space {space!r}')
    return dict(space=space, eps=float(size), unit_tcp_m=float(unit_tcp), unit_object_m=float(unit_object),
                displacement=shift)


def hold_probe(builder, row, lift_m):
    """The hold check's input row: `row` with its arm command raised so that the TCP goes lift_m above where it is
    (IK, same orientation): the command moves by the joint change of a lift of lift_m plus however far the commanded
    TCP sits below the TCP (servo sag under load, or the hand pressing down), so the servo offset that carries the
    load is kept and a pressing command does not cancel the lift. Gripper and other commands, coordinates and
    velocities kept. Raises Rejected('ik') when the lifted position is out of reach."""
    from ars.app.learning.init_state.trajectory_rows import current_row, write_row
    write_row(builder, row)
    cols = builder.columns(row)
    q, qd, ctrl = (cols[c].astype(float) for c in ('joint_q', 'joint_qd', 'ctrl'))
    tcp = builder.tcp_pose()
    arm = [(c, builder.actuators.index(a), name) for c, a, name in zip(builder.arm_q, builder.arm_u, builder.tcp['actuators'])]
    commanded = q.copy()
    for c, u, _ in arm:
        commanded[c] = ctrl[u]
    builder.write(commanded, ctrl, qd)
    below = max(0., float(tcp[2] - builder.tcp_pose()[2]))
    previous = {name: float(q[c]) for c, _, name in arm}
    # position only: an arm that cannot hold the orientation within the IK tolerance (YAM: about .014 rad) still lifts
    inputs = builder.solve(tcp[:3] + [0., 0., lift_m + below], Rotation.from_quat(tcp[3:]), previous=previous,
                           position_only=True)
    for c, u, name in arm:
        ctrl[u] += inputs[name] - q[c]
    builder.write(q, ctrl, qd)
    return current_row(builder)


def hold_steps(execution, hold_s):
    """Control steps of the hold check."""
    return max(1, round(hold_s * execution.config.control_hz))


def attached(before, after, tcp_body, body, com, radius, lift_m):
    """Whether `body` kept its pose relative to the TCP over one hold check (body_q (bodies, 7) before and after it,
    the arm commanded to raise the TCP by lift_m): its centre of mass moved by at most ATTACHED_FRACTION * lift_m in the
    TCP body's frame (events.py's attached: relative motion under that fraction of the motion), and it turned by at
    most the angle that moves its hull rim (radius) as far. No contact or gripper geometry: fingers, suction, hooks
    and pressing holds alike; a held body that its engagement keeps from rising (and the TCP with it) stays attached,
    a body only resting on a support stays behind the lift, a dropped one falls."""
    from ars.app.learning.init_state.events import ATTACHED_FRACTION
    from ars.app.learning.init_state.reset_sets import _pose

    def relative(body_q):
        tcp_p, tcp_r = _pose(body_q[tcp_body])
        p, r = _pose(body_q[body])
        return tcp_r.inv().apply(p + r.apply(com) - tcp_p), tcp_r.inv() * r
    local0, turn0 = relative(before)
    local1, turn1 = relative(after)
    tolerance = ATTACHED_FRACTION * lift_m
    return bool(np.linalg.norm(local1 - local0) <= tolerance and (turn1 * turn0.inv()).magnitude() * radius <= tolerance)


def held_after(builder, before, after, held, lift_m):
    """attached for every `held` body between the body_q before and after one hold check (builder or MJWarp world)."""
    return all(attached(before, after, builder.tcp['body_index'], body, builder.free[body]['com'],
                        hull_radius(builder, body), lift_m) for body in held)


def run_probes(builder, rows, steps):
    """body_q of each row before and after `steps` control steps on the builder, and whether it stayed finite (the
    serial counterpart of batched_rows.RowChecks.hold)."""
    from ars.app.learning.init_state.trajectory_rows import write_row
    before, after, finite = [], [], []
    for row in rows:
        write_row(builder, row)
        before.append(builder.body_q())
        try:
            builder.e.step(steps)
            after.append(builder.body_q())
        except (FloatingPointError, RuntimeError):
            after.append(np.full_like(before[-1], np.nan))
        finite.append(bool(np.isfinite(after[-1]).all()))
    return np.array(before), np.array(after), np.array(finite)


def static_held(builder, rows, bodies, params, run=None):
    """[held bodies] of each row at a static moment, where motion cannot tell: the hold check (hold_probe lifts the
    TCP by params tcp_floor_m for params hold_s, other commands kept; attached). `run(probe_rows, steps)` -> (before,
    after, finite) steps the probes (default run_probes on the builder; a batched build passes its MJWarp worlds). A
    row whose lift has no IK holds nothing."""
    from ars.app.learning.init_state.reset_sets import Rejected
    probes, index = [], []
    for k, row in enumerate(rows):
        try:
            probes.append(hold_probe(builder, row, params['tcp_floor_m']))
            index.append(k)
        except Rejected:
            pass
    out = [[] for _ in rows]
    if probes:
        steps = hold_steps(builder.e, params['hold_s'])
        before, after, finite = (run or (lambda r, s: run_probes(builder, r, s)))(np.stack(probes), steps)
        for i, k in enumerate(index):
            if finite[i]:
                out[k] = [b for b in bodies if held_after(builder, before[i], after[i], [b], params['tcp_floor_m'])]
    return out


def still_held(builder, row, held, params):
    """True when every `held` body stays attached while the arm is commanded to raise the TCP by params tcp_floor_m
    for params hold_s, gripper command kept (hold_probe). Raises Rejected('ik') when the lift has no IK."""
    hold_probe(builder, row, params['tcp_floor_m'])
    before = builder.body_q()
    builder.e.step(hold_steps(builder.e, params['hold_s']))
    return held_after(builder, before, builder.body_q(), held, params['tcp_floor_m'])
