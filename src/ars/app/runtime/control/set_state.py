"""Debug set-state: one physics-free state write for every embodiment (`set_state` command, `ars_set_state` tool).

Debug only, no physics. For building/debugging scenes. Never use in RL data collection, BC data, or h2s/r2s trials: it
produces no control commands and the result is not physically reachable.

One argument shape: {instance, joints: {name: q}, base: {x, y, yaw_deg}, bodies: {label: {position, quaternion}}}.
`joints` are any slide/hinge joints of `instance` (arm, hand, gripper, wheel, steering, virtual base joints, an
articulated object), `base` the instance's chassis pose in the world frame of `base_pose` (the virtual x/y/yaw joints
of a planar base or the free root of a wheeled / legged base, whichever the model has), `bodies` free-body world poses.
The write is direct: positions set, the moved velocities zeroed, forward kinematics run; it is refused when it pushes the
moved bodies more than PENETRATION_LIMIT_MM into anything. Then every controller layer above restarts from the new
state: position servos re-aimed to hold the written joints, joint targets, TCP goals and IK plans, the base drive's
integrators and park brake, wheel odometry (shifted by the same planar move) and the arm interpolator (control stack).

Where it can not reach: the worker refuses it while a trial runs and refuses to start a trial until a reset after it
(app/runtime/session/worker.py), episode replay refuses a journal that holds it (app/evaluation/episode_replay.py), it
needs the single-world live worker (no RL WorldExecution, no checkpointed segment runs), and only the build tier
lists the tool (front/agent_terminal/backend/tags.py `set-state`). The published state carries `set_state` marks until
the next reset, so a recording that captured one shows it.

Nothing in `plan` writes the scene: it evaluates the target on a scratch state (forward kinematics, then the inspection
collision pipeline) and returns the writes; `apply` performs them."""
import math

import numpy as np

# Deepest new overlap a state write may create, as the asset rest penetration threshold.
PENETRATION_LIMIT_MM = 1.
# Virtual planar base joints (world/robots/virtual_base.py).
BASE_JOINTS = ('ars_base_x', 'ars_base_y', 'ars_base_yaw')
NOT_FOR_TRIALS = 'debug only, no physics: a trial refuses to start until a reset'


def pipeline(execution):
    """The collision pipeline the overlap checks reuse. Building one sets the model's contact capacity once, so the
    caller builds it before a snapshot owner digests the model (base.sim.checkpoint.composer: fixed model fields)."""
    from ars.world.physics.probes.inspection import penetration_pipeline
    with execution.read_state():
        return penetration_pipeline(execution)


def single_world(execution):
    return not hasattr(execution, 'layout') and execution.model.world_count == 1


def plan(execution, binding, joints, objects, collision, base=None):
    """Joints are {name: value} of `binding`'s instance, base {x, y, yaw_deg} its chassis pose, objects
    {label: {position, quaternion}}; `collision` is pipeline(execution). Returns blocked (pairs over the limit) and,
    when nothing blocks, the writes: coordinates, targets and zero (apply_carry) and held / not_held (servo inputs),
    plus the names of what moved."""
    import newton
    from ars.world.physics.probes.inspection import read_penetration
    model = execution.model
    joints, objects = dict(joints), dict(objects)
    if base is not None:
        planar, root = _base_writes(execution, binding, base)
        joints.update({k: v for k, v in planar.items() if k not in joints})
        objects.update(root)
    qstart, dstart = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    jtype = model.joint_type.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    by_q = {int(qstart[j]): j for j in range(model.joint_count)}
    scalar = {int(newton.JointType.PRISMATIC), int(newton.JointType.REVOLUTE)}
    values = {}  # newton joint -> value
    for name, value in joints.items():
        joint = by_q.get(binding.coordinates.get(name, -1))
        if joint is None or int(jtype[joint]) not in scalar:
            raise ValueError(f'{name}: not a slide/hinge joint of {binding.instance}')
        dof = int(dstart[joint])
        if not float(lower[dof]) - 1e-6 <= value <= float(upper[dof]) + 1e-6:
            raise ValueError(f'{name}={value:g} outside its limits [{float(lower[dof]):g}, {float(upper[dof]):g}]')
        values[joint] = min(max(float(value), float(lower[dof])), float(upper[dof]))
    followed = _follow_equalities(model, values)
    names = {int(i): n for n, i in (binding.coordinates.items() if binding else ())}
    name = lambda j: names.get(int(qstart[j]), str(j))
    poses = {}  # free joint -> (q 7, body label)
    for label, pose in objects.items():
        joint, body = _free_joint(model, label)
        poses[joint] = (_free_coordinates(model, joint, pose['position'], pose['quaternion']), body)
    written = {**values, **followed}
    with execution.read_state() as state:
        q = state.joint_q.numpy().copy()
    for joint, value in written.items():
        q[int(qstart[joint])] = value
    for joint, (coords, _) in poses.items():
        q[int(qstart[joint]):int(qstart[joint]) + 7] = coords
    labels = list(model.body_label)
    moved = {labels[b] for b in _subtree_bodies(model, [*written, *poses])}
    with execution.read_state() as state:
        before = read_penetration(execution, state, collision)
        scratch = model.state()
        scratch.joint_q.assign(q)
        scratch.joint_qd.zero_()
        newton.eval_fk(model, scratch.joint_q, scratch.joint_qd, scratch)
        after = read_penetration(execution, scratch, collision)
    old = {tuple(sorted(r['shape_indices'])): r['depth_mm'] for r in before['rows']}
    blocked = [dict(depth_mm=r['depth_mm'], between=r['between'], shapes=r['shapes']) for r in after['rows']
               if r['collision_enabled'] and r['depth_mm'] > PENETRATION_LIMIT_MM and set(r['between']) & moved
               and r['depth_mm'] > old.get(tuple(sorted(r['shape_indices'])), 0.) + 1e-3]
    out = dict(blocked=blocked, worst_overlap_mm=after['worst_penetration_mm'],
               joints={name(j): round(v, 6) for j, v in values.items()},
               followed={name(j): round(v, 6) for j, v in followed.items()},
               objects={body: [round(float(c), 6) for c in coords] for coords, body in poses.values()})
    if blocked:
        return out
    held, unheld = _servo_hold(model, binding, {name(j): v for j, v in written.items()}) if binding else ({}, [])
    tstart = model.joint_q_start.numpy()
    out.update(held=held, not_held=unheld,
               coordinates=[(int(qstart[j]), [v]) for j, v in written.items()]
               + [(int(qstart[j]), [float(c) for c in coords]) for j, (coords, _) in poses.items()],
               targets=[(int(tstart[j]), [v]) for j, v in written.items() if int(tstart[j + 1]) > int(tstart[j])],
               zero=[(int(dstart[j]), int(dstart[j + 1]) - int(dstart[j])) for j in [*written, *poses]])
    return out


def _follow_equalities(model, values):
    """Joints coupled to the written ones by an enabled linear joint equality (q1 = c0 + c1*q2, mimic fingers), chains
    included; joints written explicitly are never overridden. Same convention as world.robots.tcp."""
    native = getattr(model, 'mujoco', None)
    if not values or native is None or not getattr(native, 'equality_constraint_count', 0):
        return {}
    rows = zip(native.equality_constraint_type.numpy(), native.equality_constraint_objtype.numpy(),
               native.equality_constraint_enabled.numpy(), native.equality_constraint_joint1.numpy(),
               native.equality_constraint_joint2.numpy(), native.equality_constraint_polycoef.numpy())
    links = [(int(j1), int(j2), float(p[0]), float(p[1])) for t, o, on, j1, j2, p in rows
             if int(t) == 2 and int(o) == 3 and bool(on) and int(j2) >= 0 and all(abs(float(c)) < 1e-12 for c in p[2:])]
    known, followed = dict(values), {}
    changed = True
    while changed:
        changed = False
        for j1, j2, c0, c1 in links:
            if j2 in known and j1 not in known:
                known[j1] = followed[j1] = c0 + c1 * known[j2]
                changed = True
    return followed


def _free_joint(model, name):
    """The root free joint of the body labelled `name`, else of the one free-root body whose label ends in `/name`, else
    of the one free-root body of entity `name`."""
    import newton
    kinds, children, parents = model.joint_type.numpy(), model.joint_child.numpy(), model.joint_parent.numpy()
    labels = list(model.body_label)
    free = [j for j in range(model.joint_count) if int(kinds[j]) == int(newton.JointType.FREE) and int(parents[j]) == -1]
    exact = [j for j in free if labels[int(children[j])] == name]
    leaf = [j for j in free if labels[int(children[j])].endswith('/' + name)]
    owned = [j for j in free if labels[int(children[j])].startswith(name + '/')]
    found = exact or leaf or owned
    if len(found) != 1:
        raise ValueError(f'{name!r} names {len(found)} free bodies; give the body label' if found else
                         f'{name!r} is not a free body (objects take free bodies only)')
    return found[0], labels[int(children[found[0]])]


def _free_coordinates(model, joint, position, quaternion):
    """Free-joint coordinates that put the child body frame at the world pose: inv(X_p) * B * X_c."""
    from scipy.spatial.transform import Rotation
    x_p, x_c = model.joint_X_p.numpy()[joint], model.joint_X_c.numpy()[joint]
    quaternion = np.asarray(quaternion, float) / np.linalg.norm(quaternion)

    def compose(a, b):
        ra = Rotation.from_quat(a[3:])
        return np.r_[a[:3] + ra.apply(b[:3]), (ra * Rotation.from_quat(b[3:])).as_quat()]

    def invert(a):
        r = Rotation.from_quat(a[3:]).inv()
        return np.r_[-r.apply(a[:3]), r.as_quat()]

    return compose(compose(invert(np.asarray(x_p, float)), np.r_[np.asarray(position, float), quaternion]), np.asarray(x_c, float))


def _subtree_bodies(model, joints):
    """Child bodies of these joints and everything below them."""
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    below = {int(child[j]) for j in joints}
    changed = True
    while changed:
        changed = False
        for p, c in zip(parent, child):
            if int(p) in below and int(c) not in below:
                below.add(int(c)); changed = True
    return below


def _servo_hold(model, binding, by_name):
    """Actuator inputs that hold the written joints {joint name: q}: each position servo's static balance (the
    world.robots.tcp mapping: gear, tendons, passive springs, mimic followers) inverted at the new q and clamped to the declared
    range. Returns (held {actuator: ctrl}, written joints no position servo drives, sorted)."""
    from ars.world.robots.tcp import gripper_motion
    held, covered = {}, set()
    for actuator in binding.actuators:
        try:
            facts = gripper_motion(model, binding, [actuator])
        except (ValueError, IndexError, KeyError):
            facts = None
        fingers = (facts or {}).get('fingers') or []
        mine = [f for f in fingers if f['joint'] in by_name and f['dq_dctrl']]
        if not mine or fingers[0]['mapping'] != 'position_servo':
            continue
        ctrl = float(np.mean([(by_name[f['joint']] - f['q_at_zero']) / f['dq_dctrl'] for f in mine]))
        limits = binding.ranges.get(actuator)
        if limits is not None:
            ctrl = min(max(ctrl, float(limits[0])), float(limits[1]))
        held[actuator] = ctrl
        covered |= {f['joint'] for f in fingers}
    return held, sorted(set(by_name) - covered)


def _planar(pose):
    """(x, y, yaw) of a body_q row (x y z qx qy qz qw)."""
    x, y, z, w = (float(v) for v in pose[3:7])
    return np.array([float(pose[0]), float(pose[1]), math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))])


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c*b[0] - s*b[1], a[1] + s*b[0] + c*b[1], a[2] + b[2]])


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c*a[0] - s*a[1], s*a[0] - c*a[1], -a[2]])


def _wrap(a):
    return (a + math.pi) % (2*math.pi) - math.pi


def base_pose(execution, binding):
    """The chassis (x, y, yaw) in the world, as the published `base_pose`."""
    with execution.read_state() as state:
        return _planar(state.body_q.numpy()[binding.base_body])


def _base_writes(execution, binding, base):
    """({virtual base joint: q}, {root body label: world pose}) that put the chassis at `base` by one planar move:
    the virtual x/y/yaw joints when the model has them, else the free root (wheeled and legged bases)."""
    from scipy.spatial.transform import Rotation
    if binding is None or binding.base_body is None or binding.semantics.get('base', {}).get('kind', 'fixed') == 'fixed':
        raise ValueError('base: this instance has no movable base')
    model = execution.model
    with execution.read_state() as state:
        body_q, q = state.body_q.numpy().astype(float), state.joint_q.numpy().astype(float)
    target = np.array([base['x'], base['y'], math.radians(base['yaw_deg'])])
    move = compose(target, inverse(_planar(body_q[binding.base_body])))  # world-frame planar move to the target
    if all(name in binding.coordinates for name in BASE_JOINTS):
        qstart, child = model.joint_q_start.numpy(), model.joint_child.numpy()
        by_q = {int(qstart[j]): j for j in range(model.joint_count)}
        link = _planar(body_q[int(child[by_q[binding.coordinates['ars_base_yaw']]])])
        values = np.array([q[binding.coordinates[name]] for name in BASE_JOINTS])
        anchor = compose(link, inverse(values))  # the virtual joints' frame: link = anchor o (x, y, yaw)
        new = compose(inverse(anchor), compose(move, link))
        new[2] = values[2] + _wrap(new[2] - values[2])
        return dict(zip(BASE_JOINTS, map(float, new))), {}
    pose = body_q[binding.base_body]
    xy = compose(move, [pose[0], pose[1], 0.])[:2]
    quaternion = (Rotation.from_euler('z', move[2]) * Rotation.from_quat(pose[3:7])).as_quat()
    return {}, {model.body_label[binding.base_body]: dict(position=[*map(float, xy), float(pose[2])],
                                                          quaternion=[float(v) for v in quaternion])}


def apply(service, payload):
    """Debug only, no physics. For building/debugging scenes. Never use in RL data collection, BC data, or h2s/r2s
    trials: it produces no control commands and the result is not physically reachable.

    Writes `payload` (module docstring) and restarts every controller layer above from the new state."""
    explore, execution = service.explore, service.execution
    explore._require_live()
    instance, joints = payload.get('instance'), payload.get('joints') or {}
    bodies, base = payload.get('bodies') or {}, payload.get('base')
    binding = None
    if instance is not None:
        binding = next((b for b in execution.model_bindings if b.instance == instance and b.world_id == 0), None)
        if binding is None:
            raise ValueError(f'unknown instance {instance!r}')
    key = (0, instance)
    drive = execution.base_drives.get(key)
    plan_ = plan(execution, binding, joints, bodies, explore._pipeline(), base)
    if plan_['blocked']:
        raise ValueError('set_state refused: the target pushes moved bodies into the scene or the robot itself '
                         f'(> {PENETRATION_LIMIT_MM:g} mm, nothing written): '
                         + '; '.join(f"{r['between'][0]} | {r['between'][1]} {r['depth_mm']:.1f} mm" for r in plan_['blocked'][:8]))
    service.interrupt_history('set_state'); service.pause('set_state')
    odometry = bool(execution.robots.wheel_state(key))  # integrates the encoder steps still pending before the write
    if odometry:
        before = base_pose(execution, binding)
    if plan_['held']:
        execution.robots.set_actuator_controls(instance, plan_['held'], generation=execution.generation)
    execution.robots.apply_carry(plan_['coordinates'], targets=plan_['targets'], zero=plan_['zero'])
    # Every controller layer above restarts from the written state, so the next physics step neither jumps nor fights.
    if instance is not None:
        service._tcp_goals.pop(instance, None)
        from ars.world.physics.control.stack import control_stack_of
        if (stack := control_stack_of(execution)) is not None and stack.owned(instance):
            # The re-aimed inputs above reached the stack as waypoints: hold them now (a state write, not a motion), then
            # restart the interpolation at the inputs that hold the written joints (inputs it cannot map keep these).
            held = {name: value for name, value in plan_['held'].items() if name in stack.owned(instance)}
            if held:
                stack.hold(instance, held)
            stack.reset_to_state(instance)
    if drive is not None:
        drive.reset_to_state()  # skid yaw correction, legged policy history and park hold
        execution.robots.park_base(key)  # zero twist: brake / hold where it now stands
        # A base move's BaseLimiter lives for one move only; a persistent one gets reset_to_state() here.
    if odometry:
        execution.robots.shift_odometry(key, compose(inverse(before), base_pose(execution, binding)))
    explore._forget_plans(instance)
    service.history.boundary('set_state')
    explore.mark('set_state', instance)
    out = dict(joints=plan_['joints'], held=plan_['held'], worst_overlap_mm=plan_['worst_overlap_mm'], note=NOT_FOR_TRIALS)
    # not_held: no position servo drives them, so they keep the written value only while undisturbed.
    out.update({k: plan_[k] for k in ('followed', 'not_held', 'objects') if plan_[k]})
    if base is not None:
        x, y, yaw = base_pose(execution, binding)
        out['base'] = dict(x=float(x), y=float(y), yaw_deg=math.degrees(yaw))
    return out
