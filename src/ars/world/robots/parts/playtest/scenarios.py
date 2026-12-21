"""Joint, static-load and contact-only manipulation measurements."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ars.base.contracts.robots.acceptance import (REST_M, REST_DEG, SLIP_M, PLACE_M, LIFT_M, healthy,
                                                  health_failures, missed, sag_validated, CYLINDER_STEP_RAD)
from ars.world.robots.parts.playtest.reports import write_json
from ars.base.contracts.robots.playtest_config import quantity
from ars.world.robots.parts.playtest.config import object_parameters, pinch_height
from ars.world.robots.ik.problem import nearest_equivalent


def orientation(rig):
    if 'grasp_quaternion_xyzw' in rig.config:
        return quantity(rig.config['grasp_quaternion_xyzw'])
    return rig.kin.local.read_kinematics('robot_fk', {'q': rig.problem.home})['pose'][3:]


# Mesh-distance noise floor for "a new self-contact starts here"; not a physical tolerance.
CONTACT_NOISE_M = 1e-5


def self_contact_free(rig, target, step=.005):
    """Clip a straight joint move (as robot_motion interpolates it) before its first new non-adjacent self-contact.

    Returns (target, None), or (the last contact-free sample, the contact). The check ignores the pack's contact
    filters, so a link that the physics would let pass through another stops where the real robot would.
    """
    checker, joints = rig.self_collision, rig.problem.joints
    q = rig.live_qpos()
    index = np.asarray(rig.problem.qpos_indices)
    start, goal = q[index].copy(), np.array([target[j] for j in joints])
    before = checker.depths(q)
    count = max(1, int(np.ceil(np.abs(goal - start).max() / step)))
    last = start
    for i in range(1, count + 1):
        q[index] = start + (goal - start) * i / count
        new = checker.depths(q) - before
        if new.max(initial=0.) > CONTACT_NOISE_M:
            k = int(new.argmax())
            return (dict(zip(joints, map(float, last))),
                    dict(checker.describe(k, new[k]), joints=dict(zip(joints, map(float, q[index])))))
        last = q[index].copy()
    return target, None


def stretched(rig):
    """Maximize TCP radius at the manipulation height with a fixed tool orientation."""
    kin = rig.kin.local.backend.kin
    desired = Rotation.from_quat(orientation(rig))
    height = (quantity(rig.config['grasp_position_m'])[2] + LIFT_M if 'grasp_position_m' in rig.config
              else kin.pose(np.asarray(rig.problem.home))[0][2])
    def constraint(q):
        position, wxyz = kin.pose(q)
        rotation = Rotation.from_quat([*wxyz[1:], wxyz[0]])
        return np.r_[position[2] - height, (desired.inv() * rotation).as_rotvec()]
    def objective(q):
        return -float(np.linalg.norm(kin.pose(q)[0][:2]))
    live = [rig.joints()[joint] for joint in rig.problem.joints]
    seeds = [np.asarray(rig.problem.home), np.asarray(rig.problem.centre), np.asarray(live)]
    candidates = []
    for seed in seeds:
        solution = minimize(objective, seed, method='SLSQP', bounds=list(zip(rig.problem.lower, rig.problem.upper)),
                            constraints={'type': 'eq', 'fun': constraint}, options={'maxiter': 150, 'ftol': 1e-9})
        # The search may wind continuous joints by many turns; the move to the pose starts from the live joints.
        q = nearest_equivalent(solution.x, live, rig.problem.periodic or False)
        residual = float(np.linalg.norm(constraint(q)))
        contacts = kin.contacts(q)
        full = rig.live_qpos()
        full[list(rig.problem.qpos_indices)] = q
        candidates.append(dict(q=q.tolist(), radius_m=-objective(q), residual=residual,
                               contacts=int(contacts), self_collision_m=float(rig.self_collision.depths(full).max(initial=0.)),
                               converged=bool(solution.success)))
    valid = [c for c in candidates if c['converged'] and c['residual'] < .001 and c['contacts'] == 0
             and c['self_collision_m'] <= CONTACT_NOISE_M]
    if not valid:
        return None, dict(candidates=candidates, status='no collision-free stretched pose found')
    best = max(valid, key=lambda c: c['radius_m'])
    return dict(zip(rig.problem.joints, best['q'])), dict(best=best, candidates=candidates,
             scope='maximum from three constrained searches; fixed tool orientation and manipulation height')


def sweep_targets(lo, hi, home):
    """The two sweep targets of a joint, 5 % of its range inside each limit; an unlimited (continuous) joint sweeps one
    turn centred on its home angle."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo, hi = home - np.pi, home + np.pi
    return lo + .05 * (hi - lo), hi - .05 * (hi - lo)


def sweep(manifest, config, out, device, *, rig_type, render):
    with rig_type(manifest, config, out, device, render=render) as rig:
        rows, swept, grippers = [], set(), set()
        for tcp in rig.tcps:
            rig.select(tcp)
            home = dict(zip(rig.problem.joints, rig.problem.home))
            for joint, lo, hi in zip(rig.problem.joints, rig.problem.lower, rig.problem.upper):
                # A joint shared by several TCP frames (a frame through a chain of arms) is swept once: same home, same targets.
                if joint in swept: continue
                swept.add(joint)
                for target in sweep_targets(lo, hi, home[joint]):
                    rig.phase = f'sweep {joint}'
                    # The real robot stops at its first self-contact; never command a pass-through.
                    reachable, contact = self_contact_free(rig, {**home, joint: float(target)})
                    rig.move_joints(reachable)
                    rig.settle(1.)
                    reached = rig.joints()
                    rows.append(dict(tcp=tcp, joint=joint, commanded=float(target),
                                     clipped_to=reachable[joint] if contact else None, self_contact=contact,
                                     reached=reached[joint], error=float(reached[joint] - reachable[joint]),
                                     other_joints=reached))
                    rig.phase = 'return home'
                    rig.move_joints(home)
                    rig.settle(.5)
            if rig.gripper and rig.gripper not in grippers:
                grippers.add(rig.gripper)
                low, high = rig.m.actuator_ctrlrange[rig.actuators[rig.gripper]]
                rig.phase = 'gripper'
                for value in (low, high, low):
                    rig.call('actuators', dict(instance='arm', values={rig.gripper: float(value)}))
                    rig.settle(1.)
        clipped = [dict(tcp=r['tcp'], joint=r['joint'], commanded=r['commanded'], clipped_to=r['clipped_to'],
                        bodies=r['self_contact']['bodies'], filtered_by_model=r['self_contact']['filtered_by_model'])
                   for r in rows if r['self_contact']]
        metrics = dict(joints=rows, clipped_at_self_contact=clipped, **rig.health())
        metrics['passed'] = healthy(metrics)
        write_json(out / 'metrics.json', metrics)
    if render:
        from ars.world.robots.parts.playtest.media import timelapse
        timelapse(out / 'front-side.mp4', out / 'motion.mp4')
    return metrics


def settle_servo(rig, *, speed=1e-3, quiet_s=.5, limit_s=10.):
    """Step until every arm joint speed stayed below `speed` rad/s (m/s) for `quiet_s`."""
    dofs = [rig.kin.binding.dofs[joint] for joint in rig.problem.joints]
    speeds = []
    rig.sample_callback = lambda d, force: speeds.append(float(np.abs(d.qvel[dofs]).max()))
    hz = rig.config.get("control_hz", 100)
    quiet = round(quiet_s * hz)
    while len(speeds) < limit_s * hz and not (len(speeds) >= quiet and max(speeds[-quiet:]) < speed):
        rig.settle(.1)
    rig.sample_callback = None
    return dict(settled=max(speeds[-quiet:]) < speed, settle_s=len(speeds) / hz)


def replay_approach(rig, approach):
    """Replay the recorded commands that led into a static point; return the command-state gap averaged over its window.

    Joint friction makes the static gap depend on the approach direction, so the point is reached the way the robot reached it.
    """
    times, commands = np.asarray(approach['t_s']), approach['commands']
    joints = list(commands)
    actuators = dict(zip(rig.problem.joints, rig.problem.actuators))
    rig.move_joints({joint: commands[joint][0] for joint in joints}, 1.)
    settle_servo(rig)
    sent, gaps, states = -1, [], []
    hz = rig.config.get("control_hz", 100)
    for tick in range(int(round((times[-1] - times[0]) * hz)) + 1):
        now = times[0] + tick / hz
        row = int(np.searchsorted(times, now + 1e-8, side='right') - 1)
        if row != sent:
            rig.call('actuators', dict(instance='arm', values={actuators[j]: float(commands[j][row]) for j in joints}))
            sent = row
        rig.settle(1. / hz)
        if now >= times[-1] - approach['window_s'] - 1e-8:
            reached = rig.joints()
            states.append([reached[j] for j in joints])
            gaps.append([commands[j][row] - reached[j] for j in joints])
    gap, states = np.mean(gaps, axis=0), np.asarray(states)
    return dict(zip(joints, gap.tolist())), dict(settled=bool(np.ptp(states, axis=0).max() <= approach['still']), approach_s=float(times[-1] - times[0]))


def sag_match(rig):
    """Command-state gap at the recorded static poses vs the real robot's gap.

    Points with a recorded approach are reached by replaying it and averaged over the same window as the reference;
    others are commanded directly and measured after the servo settles.
    """
    reference = rig.config['static_sag']
    tolerance = quantity(reference['tolerance'])
    rows = []
    for point in quantity(reference['points']):
        rig.phase = 'static sag'
        if 'approach' in point:
            gap, settled = replay_approach(rig, point['approach'])
        else:
            rig.move_joints(point['command'])
            settled = settle_servo(rig)
            reached = rig.joints()
            gap = {joint: point['command'][joint] - reached[joint] for joint in point['command']}
        rows.append(dict(t_s=point['t_s'], real_gap=point['gap'], sim_gap=gap, **settled,
                         passed=settled['settled'] and all(abs(gap[j] - point['gap'][j]) <= tolerance[j] for j in gap)))
    return dict(points=rows, tolerance=tolerance, passed=bool(rows) and all(row['passed'] for row in rows))


def hold(manifest, config, out, device, *, rig_type, render):
    servo = sag_validated(config)
    with rig_type(manifest, config, out, device, render=render) as rig:
        rig.phase = 'home settle'
        settled = [settle_servo(rig)] if servo else []
        initial = rig.snapshot()
        rig.phase = 'home hold'
        rig.settle(5.)
        home = rig.drift(initial)
        q, search = stretched(rig)
        if q is None:
            metrics = dict(home=home, pose_search=search, passed=False, **rig.health())
            write_json(out / 'metrics.json', metrics)
            return metrics
        rig.phase = 'stretch'
        rig.move_joints(q)
        rig.settle(1.)
        if servo:
            settled.append(settle_servo(rig))
        initial = rig.snapshot()
        rig.phase = 'stretched hold'
        rig.settle(5.)
        extended = rig.drift(initial)
        metrics = dict(duration_s=5., home=home, stretched=extended, pose_search=search, **rig.health())
        metrics['passed'] = healthy(metrics) and all(m['displacement_m'] < REST_M and m['rotation_deg'] < REST_DEG for m in (home, extended))
        if servo:
            # P-only servos: the hold window starts after the servo settles, and the settled sag must match the real robot.
            metrics.update(servo_settle=settled, static_sag=sag_match(rig))
            metrics['passed'] = metrics['passed'] and all(s['settled'] for s in settled) and metrics['static_sag']['passed']
        write_json(out / 'metrics.json', metrics)
        return metrics


def grasp_one(rig, *, payload=False):
    suction = rig.config['gripper'].get('kind') == 'suction'
    position = np.asarray(quantity(rig.config['grasp_position_m']), dtype=float)
    quaternion = orientation(rig)
    rig.phase = 'open'
    rig.grip(False)
    rig.settle(1.)
    start = rig.data().xpos[rig.body].copy()
    if suction:
        position = np.array([*start[:2], start[2] + rig.object['size_m'][-1] / 2 - .001])
    else:
        half_height = rig.object['size_m'][-1] / 2
        position[2] = pinch_height(position[2], start[2] - half_height, start[2] + half_height)
    rig.phase = 'approach'
    rig.move(position + [0, 0, .12], quaternion)
    rig.move(position, quaternion)
    rig.phase = 'close'
    rig.grip(True)
    rig.phase = 'lift'
    rig.move(position + [0, 0, LIFT_M], quaternion)
    lifted = rig.data().xpos[rig.body].copy()
    search = None
    if payload:
        q, search = stretched(rig)
        if q is None:
            return dict(object=rig.object, pose_search=search, passed=False, failed=['no stretched payload pose found'], **rig.health())
        rig.phase = 'payload stretch'
        rig.move_joints(q)
        rig.settle(1.)
    def relative(d):
        tcp = rig.tcp()
        return Rotation.from_quat(tcp[3:]).inv().apply(d.xpos[rig.body] - tcp[:3])
    initial_relative = relative(rig.data())
    samples, forces = [], []
    def sample(d, force):
        samples.append(float(np.linalg.norm(relative(d) - initial_relative)))
        forces.append(force)
    rig.sample_callback = sample
    rig.phase = 'payload hold' if payload else 'hold'
    initial = rig.snapshot()
    rig.settle(3.)
    drift = rig.drift(initial)
    hold_slip = max(samples)
    if not payload and not suction:
        rig.phase = 'shake'
        for t in np.arange(.05, 2.001, .05):
            target = position + [0.005 * np.sin(2 * np.pi * t), 0, LIFT_M]
            solved = rig.ik(target, quaternion)
            rig.move_joints(solved['joints'], .05)
    rig.sample_callback = None
    held = rig.data().xpos[rig.body].copy()
    if suction:
        rig.phase = 'vent'
        rig.grip(False)
    elif not payload:
        rig.phase = 'place'
        rig.move(position, quaternion)
        rig.grip(False)
        rig.move(position + [0, 0, .12], quaternion)
    end = rig.data().xpos[rig.body].copy()
    lift = float(lifted[2] - start[2])
    half_height = rig.object['size_m'][-1] / 2
    metrics = dict(object=rig.object, commanded_lift_m=LIFT_M, lift_m=lift,
                   hold_slip_m=hold_slip, shake_slip_m=max(samples),
                   hold_contact_force_N=[min(forces), max(forces)], drift=drift, pose_search=search,
                   phases=dict(start=start.tolist(), lifted=lifted.tolist(), final=end.tolist()), motions=rig.motions, **rig.health())
    if payload:
        metrics['failed'] = health_failures(metrics) + missed(
            (hold_slip <= SLIP_M, f'hold slip {hold_slip * 1000:.1f} mm > {SLIP_M * 1000:.0f} mm'),
            (min(forces) > 0, 'no finger contact force during the hold'),
            (lift > half_height, f'lift {lift * 1000:.1f} mm <= half the object height {half_height * 1000:.1f} mm'),
            (drift['displacement_m'] < REST_M and drift['rotation_deg'] < REST_DEG,
             f"robot drift {drift['displacement_m'] * 1000:.2f} mm / {drift['rotation_deg']:.2f} deg during the hold "
             f"(< {REST_M * 1000:.0f} mm / {REST_DEG} deg)"))
    else:
        metrics['place_error_m'] = float(np.linalg.norm(end - start))
        metrics['failed'] = health_failures(metrics) + missed(
            (max(samples) <= SLIP_M, f'slip {max(samples) * 1000:.1f} mm > {SLIP_M * 1000:.0f} mm'),
            (metrics['place_error_m'] <= PLACE_M, f"place error {metrics['place_error_m'] * 1000:.1f} mm > {PLACE_M * 1000:.0f} mm"))
    if suction:
        # Released: after the vent the object is back on its support, less than half its height above its start.
        metrics['drop_m'] = float(held[2] - end[2])
        metrics['vent_rest_m'] = float(end[2] - start[2])
        metrics['failed'] += missed((metrics['vent_rest_m'] < half_height,
                                     f"after the vent the object rests {metrics['vent_rest_m'] * 1000:.1f} mm above its "
                                     f"start (>= half its height {half_height * 1000:.1f} mm)"))
    metrics['passed'] = not metrics['failed']
    return metrics


def grasp(manifest, config, out, device, *, rig_type, render):
    objects = []
    for spec in config['grasp_objects']:
        obj = object_parameters(config, spec)
        with rig_type(manifest, config, out / spec['shape'], device, obj=obj, render=render) as rig:
            if config['gripper'].get('kind') == 'hand':
                from ars.world.robots.parts.playtest.hand import grasp_with_hand
                metrics = grasp_with_hand(rig)
            else:
                metrics = grasp_one(rig)
            write_json(rig.out / 'metrics.json', metrics)
            objects.append(metrics)
    result = dict(objects=objects, passed=all(m['passed'] for m in objects),
                  failed=[f"{m['object']['shape']}: {finding}" for m in objects for finding in m['failed']])
    write_json(out / 'metrics.json', result)
    return result


def home_cylinder(manifest, config, out, device, *, rig_type, render):
    obj = object_parameters(config, config['grasp_objects'][0])
    with rig_type(manifest, config, out, device, obj=obj, render=render) as rig:
        rig.settle(1.)
        start = rig.data().xpos[rig.body].copy()
        target = np.asarray(quantity(config['grasp_position_m']))
        quat = orientation(rig)
        rig.grip(True)
        rig.move(target + [0, 0, LIFT_M], quat)
        lift = float(rig.data().xpos[rig.body, 2] - start[2])
        def relative():
            tcp = rig.tcp()
            return Rotation.from_quat(tcp[3:]).inv().apply(rig.data().xpos[rig.body] - tcp[:3])
        initial = relative()
        slip = 0.
        for _ in range(round(2 * rig.e.config.control_hz)):
            rig.settle(1 / rig.e.config.control_hz)
            slip = max(slip, float(np.linalg.norm(relative() - initial)))
        rig.move(target, quat)
        rig.grip(False)
        place = float(np.linalg.norm(rig.data().xpos[rig.body] - start))
        delta = max(abs(value - motion['initial_q'][joint]) / motion['targets_written']
                    for motion in rig.motions for joint, value in motion['final_target'].items())
        result = dict(lift_m=lift, hold_slip_m=slip, place_error_m=place, max_step_delta_rad=delta,
                      motions=rig.motions, **rig.health())
        result['failed'] = health_failures(result) + missed(
            (slip < SLIP_M, f'slip {slip * 1000:.1f} mm >= {SLIP_M * 1000:.0f} mm'),
            (place < PLACE_M, f'place error {place * 1000:.1f} mm >= {PLACE_M * 1000:.0f} mm'),
            (delta <= CYLINDER_STEP_RAD, f'joint step {delta:.3f} rad > {CYLINDER_STEP_RAD} rad'))
        result['passed'] = not result['failed']
        return result


def payload(manifest, config, out, device, *, rig_type, render):
    spec = next(obj for obj in config['grasp_objects'] if obj['shape'] == 'box')
    obj = object_parameters(config, {**spec, 'mass_kg': config['rated_payload_kg']})
    with rig_type(manifest, config, out, device, obj=obj, render=render) as rig:
        metrics = grasp_one(rig, payload=True)
        metrics['rated_payload_source'] = config['rated_payload_kg']['source']
        write_json(out / 'metrics.json', metrics)
        return metrics


def push(manifest, config, out, device, *, rig_type, render):
    spec = next(obj for obj in config['grasp_objects'] if obj['shape'] == 'box')
    obj = object_parameters(config, spec)
    with rig_type(manifest, config, out, device, obj=obj, render=render) as rig:
        rig.settle(1.)
        start = rig.data().xpos[rig.body].copy()
        quaternion = orientation(rig)
        position = np.asarray(quantity(config['grasp_position_m']))
        position[2] = obj['size_m'][-1] / 4
        offset = obj['size_m'][1] / 2 + (quantity(config['gripper']['contact_radius_m']) if config['gripper'].get('kind') == 'suction' else quantity(config['gripper']['stroke_m']) / 2)
        rig.phase = 'close'
        rig.grip(True)
        rig.phase = 'push approach'
        rig.move(position + [0, -offset, .12], quaternion)
        rig.move(position + [0, -offset, 0], quaternion)
        # Cartesian waypoints keep the closed fingers level with the tabletop.
        def waypoint(y):
            solved = rig.ik(position + [0, y, 0], quaternion)
            rig.move_joints(solved['joints'], .1)
        contact_y = -offset
        for y in np.arange(-offset, .005, .005):
            waypoint(y)
            contact_y = y
            if rig.max_force > 0:
                break
        rig.phase = 'push'
        for travel in np.arange(.005, .1501, .005):
            waypoint(contact_y + travel)
        rig.settle(1.)
        end = rig.data().xpos[rig.body].copy()
        metrics = dict(commanded_push_m=.15, displacement_m=(end - start).tolist(), motions=rig.motions, **rig.health())
        metrics['passed'] = healthy(metrics) and metrics['max_contact_force_N'] > 0
        write_json(out / 'metrics.json', metrics)
        return metrics
