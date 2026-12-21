"""Finite chassis motion through a physics drive on the worker's step scheduler.

A pose tracker turns the route into a body twist each control step; drives.limiter.BaseLimiter bounds it; the drive's
generic interface (drives.live.GenericBase) maps it to its own inputs. Nothing here reads a drive kind or base mode."""
import math

import numpy as np

from ars.world.robots.ik.overlap import BaseSweep
from ars.world.robots.drives.limiter import BaseLimiter
from ars.world.robots.drives.routes import heading_rate, rotation, wrap


STALL_WINDOW_S = 10.8


def pose(values):
    return np.array([values['x'], values['y'], np.deg2rad(values['yaw_deg'])])


def run_base(service, command, monitor=None):
    e, args = service.execution, command.payload
    instance = args['instance']
    binding = next(b for b in e.model_bindings if b.instance == instance and b.world_id == 0)
    def measure():
        snapshot = e.snapshot()
        robot = next(r for r in snapshot['model_robots'] if r['instance'] == instance)
        return pose(robot['base_pose']), robot, snapshot
    if binding.semantics.get('base', {}).get('kind', 'fixed') == 'fixed':
        return dict(status='unsupported', duration_s=0., reason='This robot has a fixed base.')
    current, robot, snapshot = measure()
    goals = [pose(p) for p in [*args.get('via', []), args['target']]]
    if args.get('frame', 'world') == 'base':
        goals = [np.r_[current[:2]+rotation(current[2]) @ p[:2],current[2]+p[2]] for p in goals]
    goal = goals[-1]
    def error():
        return dict(pos_m=float(np.linalg.norm(goal[:2]-current[:2])), yaw_deg=abs(math.degrees(wrap(goal[2]-current[2]))))
    start_step = e.step_count
    result = dict(status='unsupported', pose=robot['base_pose'], error=error(), path_m=0.,duration_s=0.,
                  peak=dict(lin_m_s=0.,ang_deg_s=0.),contacts=[],sample_range=[start_step,start_step])
    drive = e.base_drives.get((0,instance))
    if drive is None or not BaseSweep.supported(e):
        return dict(result, reason='Base movement requires a physics drive and a single-world scene collision model.')
    if service.running or service.motion_runner is None or service.checkpoints:
        raise ValueError('base movement requires the paused worker owner scheduler')
    if 1/(e.config.control_hz*e.config.substeps) > drive.substep_limit_s + 1e-12:
        return dict(result,status='limit',reason=f'wheel model is verified at physics substeps of {drive.substep_limit_s:g} s or less')
    lim = drive.motion_limits
    speed = np.array([lim.speed_m_s,lim.yaw_rad_s],dtype=float)
    accel = np.array([lim.accel_m_s2,lim.yaw_accel_rad_s2],dtype=float)
    for caps, key, a, b in ((speed,'speed','lin_m_s','ang_deg_s'),(accel,'accel','lin_m_s2','ang_deg_s2')):
        given = args.get(key,{})
        requested = np.array([given.get(a,caps[0]), math.radians(given[b]) if b in given else caps[1]])
        if np.any(requested > caps + 1e-10):
            return dict(result,status='limit',reason=f'{key} exceeds chassis limit')
        caps[:] = requested
    tolerance = {**drive.tolerance, **args.get('tolerance', {})}
    pos_tol, yaw_tol = tolerance['pos_m'], math.radians(tolerance['yaw_deg'])
    points = drive.route(current, goals)
    sweep = BaseSweep(e,binding,current,drive.stance())
    stop = args.get('on_contact','stop') == 'stop'
    planned, along, last = {}, 0., current
    for point in points:
        diff = point-last
        diff[2] = wrap(diff[2])
        length = float(np.linalg.norm(diff[:2]))
        samples = max(1, math.ceil(length/.01), math.ceil(abs(diff[2])/.025))
        for k in range(samples+1):
            at = last+diff*k/samples
            hits = sweep.at(at)
            if hits and stop:
                return dict(result,status='blocked',contacts=[dict(c,t_s=0.) for c in hits[:5]],reason='planned sweep')
            for c in hits:  # report: drive on and let the caller decide; each pair where the sweep first meets it
                row = planned.setdefault((c['a'], c['b']), dict(c, path_m=along+length*k/samples, at=dict(
                    x=float(at[0]), y=float(at[1]), yaw_deg=math.degrees(at[2]))))
                row['depth_m'] = max(row['depth_m'], c['depth_m'])
        along += length
        last = point
    if planned:
        result['planned_contacts'] = list(planned.values())[:10]
    dt = 1./e.config.control_hz
    # Offset steering modules translate the chassis while swiveling: they align before the next pose correction.
    aligns = drive.aligns_modules
    response_s = drive.response_s(dt)
    settle = drive.settle
    limiter = BaseLimiter(lim, holonomic=drive.kinematics == 'holonomic')
    index = 0
    # A balancing robot (legged policy) under-tracks small commands, so stopping at the tolerance edge leaves it there
    # and its sway carries it out again: it holds still once inside `hold_band` of the tolerance, and resumes only once
    # it has come to rest outside the full one (a correction while it still sways chases the sway).
    hold_band = drive.hold_band
    holding = False
    reverses = drive.reverses
    window = args.get('stall_window_s', STALL_WINDOW_S)
    best_pos = best_yaw = mark_pos = mark_yaw = math.inf
    last_progress = 0
    def before(step):
        nonlocal index, holding, best_pos, best_yaw, mark_pos, mark_yaw, last_progress
        previous_index = index
        point = points[index]
        body = rotation(-current[2]) @ (point[:2]-current[:2])
        distance = np.linalg.norm(body)
        delta = wrap(point[2]-current[2])
        near = distance <= pos_tol and abs(delta) <= yaw_tol
        if index+1 < len(points) and (near or reverses and distance <= 4*pos_tol and abs(delta) <= yaw_tol):
            index += 1  # a turn on the spot also moves a reversing robot: the next segment drives out the offset
        moving = robot['base_twist']
        v = math.hypot(moving['vx_m_s'],moving['vy_m_s'])
        w = math.radians(moving['wz_deg_s'])
        final = near and point is points[-1]
        still = v <= settle[0] and abs(w) <= settle[1]
        if final and still:
            return 'reached'
        inner = distance <= pos_tol*hold_band and abs(delta) <= yaw_tol*hold_band
        holding = point is points[-1] and (inner or (holding and (near or not still)))
        linear = body * min(speed[0]/max(distance,1e-12), math.sqrt(2*accel[0]/max(distance,1e-12)), 1/response_s)
        yaw = float(np.sign(delta)*min(speed[1], math.sqrt(2*accel[1]*abs(delta)), abs(delta)/response_s))
        angle = abs(delta)
        if drive.kinematics == 'unicycle':
            linear[1] = 0.
            if distance > pos_tol and not (reverses and abs(delta) > yaw_tol and distance <= 4*pos_tol):
                heading = math.atan2(body[1],body[0])  # a reversing robot finishes a turn on the spot before it steers
                if reverses and abs(heading) > np.pi/2:
                    heading = wrap(heading+np.pi)
                angle = abs(heading)
                yaw = heading_rate(heading, distance, linear[0], dt, speed[1], lim.min_turning_radius_m)
        if index != previous_index:
            best_pos = best_yaw = mark_pos = mark_yaw = math.inf
            last_progress = step
        else:
            best_pos = min(best_pos, distance)
            best_yaw = min(best_yaw, angle)
            if mark_pos - best_pos >= .5 * pos_tol:
                mark_pos = best_pos
                last_progress = step
            if mark_yaw - best_yaw >= .5 * yaw_tol:
                mark_yaw = best_yaw
                last_progress = step
            if (step - last_progress) * dt >= window:
                turning = distance <= pos_tol or (reverses and distance <= 4*pos_tol and abs(delta) > yaw_tol)
                phase = 'settle' if final else 'turn' if turning else 'drive'
                result['stall'] = dict(window_s=window, best_pos_m=float(best_pos),
                                       best_yaw_deg=math.degrees(best_yaw), phase=phase)
                return 'stalled'
        if holding or (aligns and distance <= pos_tol):
            linear[:] = 0.
        if holding or (aligns and abs(delta) <= yaw_tol):
            yaw = 0.
        velocity = limiter.step((linear[0], linear[1], yaw), dt, speed=speed, accel=accel)
        controls = drive.apply(velocity,snapshot['joint_q'],snapshot['joint_qd'],w,dt)
        if controls:
            e.robots.set_actuator_controls(instance,controls,generation=command.generation)

    def after(_):
        nonlocal current, robot, snapshot
        previous = current
        current, robot, snapshot = measure()
        result['path_m'] += float(np.linalg.norm(current[:2]-previous[:2]))
        twist = robot['base_twist']
        result['peak']['lin_m_s'] = max(result['peak']['lin_m_s'],math.hypot(twist['vx_m_s'],twist['vy_m_s']))
        result['peak']['ang_deg_s'] = max(result['peak']['ang_deg_s'],abs(twist['wz_deg_s']))
        if monitor and monitor.reason:return monitor.reason
        hits = sweep.live()
        for c in hits[:5-len(result['contacts'])]:
            result['contacts'].append(dict(c,t_s=(e.step_count-start_step)*dt))
        if hits and stop:
            return 'blocked'

    drive.restart_feedback()
    service.interrupt_history('base motion')
    service.history.boundary('base motion')
    try:
        count = math.ceil(args['timeout_s']/dt) if 'timeout_s' in args else None
        reason = service.motion_runner(count,before_step=before,after_step=after)
    finally:
        e.robots.park_base((0, instance))
        service.history.boundary('base motion')
    status = reason if reason in ('reached','blocked','stalled') else 'timeout' if reason is None else 'interrupted'
    result.update(status=status, pose=robot['base_pose'],
                  error=error(),duration_s=(e.step_count-start_step)*dt,sample_range=[start_step,e.step_count])
    if status == 'blocked':
        result['reason'] = 'live contact'
    if status == 'interrupted':
        result['reason'] = reason
    return result
