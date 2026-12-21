"""Finite position-target interpolation on the existing owner step scheduler."""
import math

import numpy as np

from ars.base.contracts.robots.tracking import DEVIATION_LIMIT
from ars.world.robots.joint_profile import blended, limits, transit_profile, transit_sample, trapezoid


# After the setpoint stops, the time the position servo is given to bring the joints within DEVIATION_LIMIT of the
# target (a bound on the arrival wait, not a wait: the wait ends as soon as they are there).
SERVO_SETTLE_S = 1.
ARRIVED = 'arrived'


def await_arrival(service, command, problem, measured, goal, units, after, there=None):
    """Step until the control stack has delivered the commanded motion: the interpolation has arrived at the target
    (setpoint = waypoint, nothing ramping) and every joint is within DEVIATION_LIMIT, plus what its servo gives way under
    the weight it carries (probes.servo_sag), of ``goal`` ({joint: q}); ``there()`` adds a condition of the motion itself,
    the TCP at its waypoint, whose failure in time the caller reports. The stack moves at the pack speed limits, so the last command of a motion is not where the arm is when it is written.
    The wait is bounded by the time the limits need for the remaining gap plus SERVO_SETTLE_S. ``after(i)`` is the
    motion's per-step check (stop conditions, contact guards), kept running. Returns None on arrival, else a reason.
    A robot whose actuators the stack does not drive returns None at once (its inputs were written directly)."""
    from ars.base.contracts.robots.control import ACCEL_RAMP_S
    from ars.world.physics.control.stack import control_stack_of
    e, instance = service.execution, command.payload['instance']
    stack = control_stack_of(e)
    if stack is None or not set(problem.actuators) <= stack.owned(instance):
        return None
    setpoints = stack.joints(instance)
    def arrived():
        if setpoints.moving():
            return False
        q = measured()
        off = [j for j in problem.joints if abs(q[j] - goal[j]) > DEVIATION_LIMIT[units[j]]]
        if off:
            sag = rest_error(e, instance, problem)
            off = [j for j in off if abs(q[j] - goal[j]) > DEVIATION_LIMIT[units[j]] + sag[j]]
        return not off
    joints_arrived, arrived = arrived, lambda: joints_arrived() and (there is None or there())
    if arrived():
        return None
    gap = np.abs(setpoints.target_numpy() - setpoints.setpoint_numpy())
    bound = math.ceil((float(np.max(gap / setpoints.speed_limits, initial=0.)) + 2 * ACCEL_RAMP_S + SERVO_SETTLE_S)
                      * e.config.control_hz)
    def before(i):
        if e.generation != command.generation:return 'stale generation'
        if getattr(e, 'fault', None) is not None:return 'physics fault'
        return None
    def check(i):
        reason = after(i)
        if reason == 'waypoint reached':
            return ARRIVED
        return reason if reason is not None else (ARRIVED if arrived() else None)
    reason = service.motion_runner(bound, before_step=before, after_step=check)
    if reason == ARRIVED:
        return None
    if reason is not None:
        return reason
    if joints_arrived():
        return None
    q = measured()
    worst = max(problem.joints, key=lambda j: abs(q[j] - goal[j]))
    return (f'target not reached within {bound} steps at the speed limits: {worst} is '
            f'{abs(q[worst] - goal[worst]):.4g} {units[worst]} from its target')


def rest_error(execution, instance, problem):
    """{joint: how far (rad, m) its servo may rest from the target with the weight and the friction of the arm}."""
    from ars.world.physics.probes.servo_sag import servo_sag
    binding = next(b for b in execution.model_bindings if b.instance == instance and b.world_id == 0)
    with execution.read_state():
        sag = servo_sag(execution, binding, problem.actuators)
    return {j: sum(map(abs, sag.get(a, ()))) for j, a in zip(problem.joints, problem.actuators)}


def pose_give(execution, solver, q):
    """(m, rad) between the TCP at the measured joints `q` and at the same joints without the give of their servos: what
    the arm's own servos keep a waypoint without a tolerance of its own from."""
    from ars.world.physics.probes.servo_sag import servo_sag
    from ars.world.robots.tcp import residual
    with execution.read_state():
        sag = servo_sag(execution, solver.binding, solver.local.problem.actuators)
    kin, here = solver.local.backend.kin, np.array(list(q.values()))
    give = np.array([sum(sag.get(a, (0., 0.))) if sag.get(a, (0.,))[0] >= 0 else sag[a][0] - sag[a][1]
                     for a in solver.local.problem.actuators])
    poses = [np.concatenate(kin.pose(x)).tolist() for x in (here, here + give)]
    return residual(*poses)


def joint_velocity(snapshot, solver):
    return {j:snapshot['joint_qd'][solver.binding.dofs[j]] for j in solver.local.problem.joints}


def joint_units(solver):
    model = solver.local.backend.kin.model
    return {j:('m' if int(model.joint(j).type[0])==2 else 'rad') for j in solver.local.problem.joints}


def target_profile(execution, solver, inputs, horizon, caps=None, measured=None):
    """Each axis starts at its last command. With `measured` (joint -> q), an axis whose last command is more than its
    cap from the measured joint starts at the cap from it instead, inside the joint limits: the setpoint never starts
    farther than one step from a lagging joint, and an axis within the cap starts exactly as without `measured`."""
    state = execution.snapshot()
    problem = solver.local.problem
    robot = next(r for r in state['model_robots'] if r['instance']==problem.instance)
    hz = execution.config.control_hz
    speed, accel = limits(hz,solver.binding,problem.actuators,caps)
    velocity = joint_velocity(state,solver)
    axes = {}
    for i,(a,j) in enumerate(zip(problem.actuators,problem.joints)):
        start, target = robot['inputs'][a], inputs[a]
        if measured is not None:
            q = measured[j]
            start = min(max(min(max(start, q-caps[i]), q+caps[i]), problem.lower[i]), problem.upper[i])
        v, acc = velocity[j]/hz, float(accel[i])
        # A lagging servo can still move outward when its reference is already at the limit.
        boundary = problem.upper[i] if v>0 else problem.lower[i]
        clearance = abs(target-start) if (target-start)*v>=0 else max(0.,math.copysign(1.,v)*(boundary-start))
        feasible = min(float(speed[i]),math.sqrt(2*acc*clearance))
        axes[a] = transit_profile(start,target,math.copysign(min(abs(v),feasible),v),
                                  float(speed[i]),acc,horizon)
    steps = max(math.ceil(axis[3]+axis[5]+axis[6]) for axis in axes.values())
    return dict(axes=axes,start_step=execution.step_count,steps=max(1,steps))


def joint_segments(start, targets, steps, max_step_delta):
    names = list(targets)
    velocity = np.array([max_step_delta[j] for j in names])
    initial = np.array([start[j] for j in names])
    if not np.isfinite(initial).all():raise ValueError('nonfinite measured joints')
    # A target farther than steps x max_step_delta ends where the bound allows (no refusal).
    target = np.clip(np.array(list(targets.values())),initial-steps*velocity,initial+steps*velocity)
    curve = trapezoid(initial,target,velocity,steps)
    return [dict(zip(names,map(float,q))) for q in curve]


def plan_waypoints(solver, points, measured, hz):
    joints = solver.local.problem.joints
    seed = None
    targets, bounds, solutions = [], [], []
    for point in points:
        solved = solver.local.solve(point['pose'], previous=seed, scene_avoidance=point.get('scene_avoidance',True))
        seed = solved['inputs']
        targets.append([seed[a] for a in solver.local.problem.actuators])
        bounds.append(limits(hz,solver.binding,solver.local.problem.actuators,[point.get('speed',.01)]*len(joints)))
        solutions.append(solved)
    velocity = np.array(list(joint_velocity(solver.execution.snapshot(),solver).values()))/hz
    problem = solver.local.problem
    # A measured joint past its soft limit starts at that limit, so the profile limit check does not refuse the run.
    start = [min(max(measured[j],lo),hi) for j,lo,hi in zip(joints,problem.lower,problem.upper)]
    curves = blended(start, targets, bounds, velocity)
    return list(zip(points, solutions, curves))


def run_motion(service, command):
    p = command.payload
    if 'observe' not in p and not isinstance(p.get('stop_if'),list):
        return _run_motion(service,command)
    from ars.world.physics.probes.motion_monitor import MotionMonitor
    e = service.execution
    continuation = p.get('monitor_continuation')
    if continuation:
        if not service._motion_observation:raise ValueError('motion observation continuation expired')
        identity, monitor = service._motion_observation
        if identity != (continuation,e.generation,e.step_count,p['instance'],p.get('stop_if'),p.get('observe')):
            raise ValueError('motion observation continuation expired')
    else:
        monitor = MotionMonitor(e,p)
    e.motion_monitor = monitor
    try:
        result = _run_motion(service,command,monitor)
        result.update(monitor.result())
        if monitor.reason:result.update(reason=monitor.reason,completed=False)
        if p.get('waypoint') and result['completed']:
            service._motion_observation = ((command.request_id,e.generation,e.step_count,p['instance'],
                                            p.get('stop_if'),p.get('observe')),monitor)
        else:service._motion_observation = None
        return result
    finally:
        e.motion_monitor = None


def _run_motion(service, command, monitor=None):
    from ars.world.robots.tcp import TcpSolver
    from ars.world.physics.probes.contact_forces import read_contact_forces
    e=service.execution;p=command.payload
    if service.running:raise ValueError('robot_motion requires paused playback')
    if service.checkpoints:raise ValueError('robot_motion does not support checkpoint mode')
    if service.motion_runner is None:raise ValueError('robot_motion requires the worker owner scheduler')
    guard=p.get('stop_if')
    if isinstance(guard,dict):
        from ars.world.physics.probes.contact_forces import validate_shape_pair
        validate_shape_pair(e,guard['shape_pair'])
    else:guard=None
    if not p.get('waypoint'):
        tcp_name = p.get('tcp')
        nested_targets = any(isinstance(v, dict) for v in p['targets'].values())
        scalar_delta = isinstance(p.get('max_step_delta'), (int, float))
        if tcp_name is None or nested_targets or 'target_force' in p:
            return _run_multi_group_motion(service, command, monitor=monitor)
        key = (p['instance'], tcp_name)
        try:
            if key not in service._robot_read_solvers:
                service._robot_read_solvers[key] = TcpSolver(e, *key, allow_objectives=service.allow_ik_objectives)
            solver = service._robot_read_solvers[key]
            problem = solver.local.problem
        except ValueError:
            return _run_multi_group_motion(service, command, monitor=monitor)
        if set(p['targets']) != set(problem.joints):
            # Allow multi-group or per-finger subset motion on robots even when a default TCP exists.
            binding = next((b for b in e.model_bindings if b.instance == p['instance']), None)
            if binding is not None and _looks_like_multi_group_targets(e, binding, p['targets']):
                return _run_multi_group_motion(service, command, monitor=monitor)
        if scalar_delta:
            p = {**p, 'max_step_delta': dict.fromkeys(p['targets'], float(p['max_step_delta']))}
    else:
        key = (p['instance'], p['tcp'])
        if key not in service._robot_read_solvers:
            service._robot_read_solvers[key] = TcpSolver(e, *key, allow_objectives=service.allow_ik_objectives)
        solver = service._robot_read_solvers[key]
        problem = solver.local.problem
    measured=solver.local.measured_joints
    start=measured()
    if any(not math.isfinite(v) for v in start.values()):raise ValueError('nonfinite measured joints')
    waypoint = p.get('waypoint')
    mobile = None
    if waypoint and p.get('include_base'):
        from ars.world.robots.ik.mobile import solve
        from ars.app.runtime.control.base_motion import run_base
        from ars.base.contracts.protocol.commands import Command
        mobile = solve(solver.local, p, target_world=waypoint['pose'])
        row = dict(reached=False, base=mobile['base'], residual=mobile['residual'], joints=mobile['joints'])
        if not mobile['within_tolerance']:
            return dict(completed=False, final_q=None, reason='base-inclusive IK outside tolerance', waypoint=row)
        base_command = Command.from_dict(dict(command.to_dict(), name='base_move',
                            payload=dict(instance=p['instance'], target=mobile['base'], frame='world')))
        movement = run_base(service,base_command,monitor)
        if movement['status'] != 'reached':
            return dict(completed=False, final_q=None, reason=movement['status'], waypoint=dict(row,base_move=movement))
        start = measured()
    gripper = {}
    profile = None
    settle = p.get('settle',True) or bool(p.get('stop_if'))
    continues = False  # a waypoint segment the next one continues without a stop (len(plan) > 1)
    if waypoint:
        from ars.world.robots.tcp import pose, residual
        target = waypoint['pose']
        tolerance = waypoint.get('tolerance_m', DEVIATION_LIMIT['m']), waypoint.get('tolerance_rad', DEVIATION_LIMIT['rad'])
        continuation = p.get('continuation')
        previous = service._waypoint_plans.get(key)
        if continuation:
            if previous is None or previous[:3] != (continuation,e.generation,e.step_count):
                raise ValueError('waypoint continuation expired')
            plan = previous[3]
        else:
            plan = plan_waypoints(solver,[waypoint,*p.get('following',[])],start,e.config.control_hz)
        point, solved, curve = plan[0]
        if point != waypoint:raise ValueError('waypoint continuation mismatch')
        continues = len(plan) > 1
        service._waypoint_plans.pop(key,None)
        scene = solver.local.scene
        if len(plan)==1:
            horizon = len(curve)
            inputs = solved['inputs']
            profile = target_profile(e,solver,inputs,0 if settle else horizon,
                                     [point.get('speed',.01)]*len(problem.joints))
            if profile['steps']>10000:raise ValueError('waypoint exceeds motion step limit')
            curve = np.array([[transit_sample(profile['axes'][a],inputs[a],i) for a in problem.actuators]
                              for i in range(1,profile['steps']+1)])
        if np.any(curve<np.array(problem.lower)-1e-12) or np.any(curve>np.array(problem.upper)+1e-12):
            raise ValueError('waypoint profile outside joint limits')
        collision = scene.check_curve(curve,[start[j] for j in problem.joints]) if scene else []
        allowed = {tuple(pair) for pair in waypoint.get('allow_contacts', ())}
        if allowed:
            collision = [row for row in collision if (row['link'], row['body']) not in allowed]
        error = residual(pose(e, solver.description), target)
        row = dict(reached=False, position_error_m=error[0], orientation_error_rad=error[1],
                   collisions=collision[:4], solve_ms=solved['time_ms'])
        reason = None
        if scene is None:reason = 'scene path check unavailable'
        elif collision:reason = 'segment intersects scene geometry'
        elif not solved['collision_free']:reason = 'self collision'
        elif solved['position_error_m'] > tolerance[0] or solved['orientation_error_rad'] > tolerance[1]:
            reason = 'IK outside waypoint tolerance'
        if reason:
            return dict(completed=False, final_q=None, reason=reason, waypoint=row)
        segments = [dict(zip(problem.joints,map(float,q))) for q in curve]
        if len(plan)==1:segments.extend([segments[-1]]*30)
        gripper_start = {}
        gripper_caps = {}
        if 'gripper' in waypoint or 'hand' in waypoint:
            from ars.app.runtime.control.hand_groups import (
                expand_actuator_values,
                hand_and_gripper_actuators,
                resolve_effort_limits,
            )
            from ars.world.physics.probes.actuator_effort import EffortCap
            allowed_ee = hand_and_gripper_actuators(solver.binding)
            if 'gripper' in waypoint:
                raw_g = waypoint['gripper']
                if isinstance(raw_g, dict):
                    gripper.update(expand_actuator_values(e, solver.binding, raw_g, allowed=allowed_ee))
                else:
                    names = solver.description['channels'].get('gripper', {}).get('actuators', [])
                    if not names:
                        # Fallback to hand channel actuators if this TCP is mounted with a hand
                        names = [a for k, c in solver.binding.semantics.get('channels', {}).items()
                                 if k == 'hand' or c.get('kind') == 'hand' for a in c.get('actuators', ())]
                    if not names:raise ValueError('TCP has no gripper or hand actuators')
                    gripper.update(dict.fromkeys(names, float(raw_g)))
            if 'hand' in waypoint:
                raw_h = waypoint['hand']
                if isinstance(raw_h, dict):
                    gripper.update(expand_actuator_values(e, solver.binding, raw_h, allowed=allowed_ee))
                else:
                    names = [a for k, c in solver.binding.semantics.get('channels', {}).items()
                             if k == 'hand' or c.get('kind') == 'hand' for a in c.get('actuators', ())]
                    if not names:raise ValueError('robot has no hand actuators')
                    gripper.update(dict.fromkeys(names, float(raw_h)))
            stored = e.robots.actuator_input_rounding()
            for name, value in gripper.items():
                bounds = solver.binding.ranges.get(name)
                if bounds and not stored(bounds[0]) <= stored(value) <= stored(bounds[1]):
                    raise ValueError(f'gripper/hand target outside actuator range for {name}')
            snap_inputs = next(r['inputs'] for r in e.snapshot()['model_robots'] if r['instance'] == p['instance'])
            gripper_start = {name: snap_inputs[name] for name in gripper}
            if 'target_force' in waypoint:
                fmap = resolve_effort_limits(e, solver.binding, list(gripper), waypoint['target_force'])
                for name, t_force in fmap.items():
                    cap = e.robots.actuator_effort_cap(p['instance'], name)
                    if cap is None:cap = EffortCap(e, p['instance'], name)
                    limits = max(cap.original[0], -t_force), min(cap.original[1], t_force)
                    if limits[0] > limits[1]:raise ValueError('requested force outside actuator range: ' + name)
                    gripper_caps[name] = (cap, limits)
    else:
        if set(p['targets'])!=set(problem.joints):
            raise ValueError(f"targets must name every TCP joint (not actuators): expected {list(problem.joints)}, got {sorted(p['targets'])}")
        for j,lo,hi in zip(problem.joints,problem.lower,problem.upper):
            if not lo<=p['targets'][j]<=hi:raise ValueError('joint target outside position limits: '+j)
        targets = {j:p['targets'][j] for j in problem.joints}
        if 'settle' not in p:
            # Legacy finite moves specify arrival on the last tick, including guarded grasp sequences. A measured joint
            # past its soft limit starts at that limit (the clamp below).
            segments = joint_segments(start,targets,p['steps'],p['max_step_delta'])
            segments = [{j:min(max(q[j],lo),hi) for j,lo,hi in zip(problem.joints,problem.lower,problem.upper)}
                        for q in segments]
        else:
            # Neither a joint lagging its last command (see target_profile) nor a target beyond steps x max_step_delta
            # refuses the motion: such a joint ends where the bound allows and `reached` says so.
            inputs = dict(zip(problem.actuators,targets.values()))
            caps = [p['max_step_delta'][j] for j in problem.joints]
            profile = target_profile(e,solver,inputs,0 if settle else p['steps'],caps,start)
            bounded = {a:min(max(inputs[a],axis[0]-p['steps']*cap),axis[0]+p['steps']*cap)
                       for (a,axis),cap in zip(profile['axes'].items(),caps)}
            if bounded != inputs:
                inputs = bounded
                profile = target_profile(e,solver,inputs,0 if settle else p['steps'],caps,start)
            segments = [{j:transit_sample(profile['axes'][a],inputs[a],i)
                         for j,a in zip(problem.joints,problem.actuators)} for i in range(1,p['steps']+1)]
    data=dict(completed=False,reason=None,steps_advanced=0,targets_written=0,initial_q=start,
              final_target=None,final_q=start,tracking_error=None,
              units=joint_units(solver),
              contact=None,detection_delay_control_steps=1 if guard else None)
    def contact():
        if not guard:return None
        with e.read_state() as state:sample=read_contact_forces(e,state,max_contacts=4096)
        data['contact']={k:v for k,v in sample.items() if k!='contacts'}
        if not (sample['supported'] and sample['sample_valid'] and sample['complete'] and not sample['truncated']):
            return 'contact sample unavailable: '+sample.get('reason','incomplete sample')
        if sample['generation']!=command.generation or sample['sample']['control_step']!=e.step_count:
            return 'contact sample identity mismatch'
        pair=set(guard['shape_pair'])
        force=sum(math.sqrt(sum(v*v for v in row['force_world_N'])) for row in sample['contacts']
                  if {s['shape_index'] for s in row['shapes']}==pair)
        data['contact'].update(shape_pair=guard['shape_pair'],sum_force_norm_N=force,threshold_N=guard['max_force_N'])
        if force>=guard['max_force_N']:
            substep = monitor.substep if monitor else (e.step_count-initial_step)*e.config.substeps
            data['stop']=dict(index=0,condition=guard,substep=substep,value=force)
            if monitor:
                monitor.hit=data['stop']
                monitor.reason='contact force threshold'
            return 'contact force threshold'
        return None
    def before(i):
        if e.generation!=command.generation:return 'stale generation'
        if getattr(e,'fault',None) is not None:return 'physics fault'
        reason=contact() if i==0 else None
        if reason:return reason
        target=segments[i]
        ee_step = {}
        if gripper:
            frac = (i + 1) / len(segments) if len(segments) else 1.0
            ee_step = {n: gripper_start[n] + frac * (v - gripper_start[n]) for n, v in gripper.items()}
        e.robots.set_actuator_controls(p['instance'],{**dict(zip(problem.actuators,(target[j] for j in problem.joints))), **ee_step},generation=command.generation,keep_effort=bool(gripper))
        if i == 0 and waypoint and gripper_caps:
            for n, (cap, lims) in gripper_caps.items():
                e.robots.set_actuator_effort_cap(p['instance'], n, cap, lims)
        service._tcp_goals.pop(p['instance'],None)
        data.update(final_target=target,targets_written=i+1)
        return None
    def after(i):
        if e.generation!=command.generation:return 'stale generation'
        if getattr(e,'fault',None) is not None:return 'physics fault'
        if monitor and guard:
            if monitor.incomplete:
                data['contact']=dict(supported=True,sample_valid=False,complete=False,reason=monitor.incomplete,
                                     generation=e.generation,step=e.step_count,time_s=e.sim_time)
            else:
                count,substep,solver_time,force=monitor.pair_info
                receipt=data['contact']
                receipt.update(step=e.step_count,time_s=e.sim_time,contact_count=count,returned_count=count,sum_force_norm_N=force)
                receipt['sample'].update(control_step=e.step_count,substep=substep,time_s=e.sim_time-receipt['sample']['substep_s'],
                                         solver_time_s=solver_time)
        reason = monitor.reason if monitor else contact()
        if reason:return reason
        if waypoint and profile and not settle and i+1>=horizon:
            if all(v<=t for v,t in zip(residual(pose(e,solver.description),target),tolerance)):
                return 'waypoint reached'
        return None
    def waypoint_error():
        """(position error m, orientation error rad, within the tolerance): a waypoint without a tolerance of its own also
        gets the give of the arm's servos."""
        error = residual(pose(e, solver.description), target)
        near = all(v <= t for v,t in zip(error,tolerance))
        if not near and not waypoint.keys() & {'tolerance_m','tolerance_rad'}:
            near = all(v <= t+give for v,t,give in zip(error,tolerance,pose_give(e,solver,measured())))
        return *error, near
    initial_step=e.step_count
    service.interrupt_history('robot motion');service.history.boundary('robot motion')
    try:
        data['reason']=service.motion_runner(len(segments),before_step=before,after_step=after)
        reached_early = data['reason']=='waypoint reached'
        if reached_early:data['reason']=None
        data['completed']=data['reason'] is None and (reached_early or e.step_count-initial_step==len(segments))
        # A guarded joint motion ends with its steps (nothing guards a tail); others finish their braking profile.
        if data['completed'] and profile and e.step_count-initial_step<profile['steps'] and (waypoint or not p.get('stop_if')):
            service._tcp_goals[p['instance']] = dict(joint_motion=dict(generation=e.generation,inputs=inputs,profile=profile))
        # Done means the arm is there, not that the last command was written (the control stack ramps at the limits).
        # A segment of a continuous waypoint chain hands over to the next one at once; the chain's last one waits.
        if data['completed'] and not reached_early and not continues and data['final_target'] is not None:
            motion = (service._tcp_goals.get(p['instance']) or {}).get('joint_motion')
            goal = dict(zip(problem.joints,(motion['inputs'][a] for a in problem.actuators))) if motion else data['final_target']
            reason = await_arrival(service,command,problem,measured,goal,data['units'],lambda i:after(len(segments)+i),
                                   there=(lambda: waypoint_error()[-1]) if waypoint else None)
            if reason is not None:data.update(completed=False,reason=reason)
    except Exception as exc:
        data['reason']=f'{type(exc).__name__}: {exc}'
    finally:
        data['steps_advanced']=e.step_count-initial_step
        if guard and monitor is None:
            data['substeps_advanced']=data['steps_advanced']*e.config.substeps
            data.setdefault('stop',None)
        try:
            data['final_q']=measured()
            if 'settle' in p:
                velocity = joint_velocity(e.snapshot(),solver)
                goal = solved['inputs'] if waypoint else dict(zip(problem.actuators,targets.values()))
                close = all(abs(data['final_q'][j]-goal[a])<=.001 for j,a in zip(problem.joints,problem.actuators))
                if not close:
                    sag = rest_error(e,p['instance'],problem)
                    close = all(abs(data['final_q'][j]-goal[a])<=.001+sag[j] for j,a in zip(problem.joints,problem.actuators))
                data.update(joint_velocity=velocity,settled=close and all(abs(v)<.001 for v in velocity.values()))
            if not all(math.isfinite(v) for v in data['final_q'].values()):
                raise ValueError('nonfinite final joint measurement')
            if data['final_target'] is not None:
                data['tracking_error']={j:data['final_target'][j]-data['final_q'][j] for j in problem.joints}
        except Exception as exc:
            data.update(completed=False,final_q=None,tracking_error=None,final_q_reason=str(exc),
                        reason=(data['reason'] or '')+'; final read: '+str(exc))
        if not data['completed']:
            service._tcp_goals.pop(p['instance'],None)
            service.pause('robot motion: '+str(data['reason']))
    if not waypoint and data['final_target'] is not None:
        # Where the setpoint ends: the planned profile end while its braking tail continues, else the last target.
        tail = profile and 'joint_motion' in (service._tcp_goals.get(p['instance']) or {})
        end = dict(zip(problem.joints,inputs.values())) if tail else data['final_target']
        data['reached'] = {j:abs(end[j]-targets[j])<=1e-9 for j in problem.joints}
    if waypoint:
        *error, near = waypoint_error()
        reached = data['completed'] and near
        row.update(reached=reached, position_error_m=error[0], orientation_error_rad=error[1])
        if mobile is not None:
            row.update(base=next(r['base_pose'] for r in e.snapshot()['model_robots'] if r['instance']==p['instance']),
                       joints=data['final_q'], residual={k:row[k] for k in ('position_error_m','orientation_error_rad')})
        data['waypoint'] = row
        if data['completed'] and len(plan)>1:
            service._waypoint_plans[key]=(command.request_id,e.generation,e.step_count,plan[1:])
        elif not reached and not data['reason']:
            data.update(completed=False,reason='tracking outside waypoint tolerance')
    return data


def _looks_like_multi_group_targets(execution, binding, targets):
    """True when every target key resolves to a valid robot joint, actuator, or group/channel."""
    from ars.app.runtime.control.hand_groups import group_to_actuators, joint_to_actuator_map
    j2a = joint_to_actuator_map(execution, binding)
    groups = group_to_actuators(execution, binding)
    valid = set(j2a) | set(binding.actuators) | set(groups)
    return bool(targets) and set(targets) <= valid


def _run_multi_group_motion(service, command, monitor=None):
    """Smooth multi-group / per-finger / tendon-aware finite joint/actuator motion on the owner scheduler."""
    from ars.app.runtime.control.hand_groups import (
        group_to_actuators,
        hand_and_gripper_actuators,
        joint_to_actuator_map,
        resolve_effort_limits,
    )
    from ars.world.physics.probes.actuator_effort import EffortCap
    from ars.world.physics.probes.contact_forces import read_contact_forces

    e, p = service.execution, command.payload
    instance = p['instance']
    binding = next((b for b in e.model_bindings if b.instance == instance), None)
    if binding is None:
        raise ValueError('unknown robot instance: ' + instance)
    guard = p.get('stop_if')
    if not isinstance(guard, dict):
        guard = None

    groups = group_to_actuators(e, binding)
    j2a = joint_to_actuator_map(e, binding)
    a2j = {a: j for j, a in j2a.items()}
    sem_groups = binding.semantics.get('joint_groups', {})

    # Flatten nested {group: {joint_or_act: val}} or {group: scalar} or flat {joint_or_act: val}
    raw_targets = p['targets']
    flat_targets = {}       # output key (joint or actuator name) -> float target
    target_to_act = {}      # output key -> actuator name
    target_to_joint = {}    # output key -> joint name or None (for tendon/coupled actuators)
    target_origin = {}      # output key -> top-level group key (for per-group max_step_delta)

    def _register(key, val, origin=None):
        if key in j2a:
            act = j2a[key]
            jname = key
        elif key in binding.actuators:
            act = key
            jname = a2j.get(key)
        else:
            raise ValueError('unknown robot joint or actuator: ' + str(key))
        if key in flat_targets or act in target_to_act.values():
            raise ValueError('duplicate motion target for actuator: ' + act)
        flat_targets[key] = float(val)
        target_to_act[key] = act
        target_to_joint[key] = jname
        if origin is not None:
            target_origin[key] = origin

    for key, val in raw_targets.items():
        if isinstance(val, dict):
            if key not in groups and key not in sem_groups:
                raise ValueError('unknown robot group/channel: ' + str(key))
            allowed_acts = set(groups.get(key, ()))
            allowed_jnts = set(sem_groups.get(key, ()))
            for sk, sv in val.items():
                if sk in j2a:
                    if allowed_jnts and sk not in allowed_jnts and j2a[sk] not in allowed_acts:
                        raise ValueError(f'joint {sk} does not belong to group {key}')
                elif sk in binding.actuators:
                    if allowed_acts and sk not in allowed_acts:
                        raise ValueError(f'actuator {sk} does not belong to group {key}')
                else:
                    raise ValueError('unknown robot joint or actuator: ' + str(sk))
                _register(sk, sv, origin=key)
        elif key in j2a or key in binding.actuators:
            _register(key, val, origin=key)
        elif key in groups:
            for act in groups[key]:
                _register(act, val, origin=key)
        else:
            raise ValueError('unknown robot joint, actuator, or group: ' + str(key))

    # Refuse non-position-servo actuators (e.g. raw motor/velocity) just like TcpSolver.
    servos = e.robots.position_servos(instance)
    for key, act in target_to_act.items():
        if act not in servos:
            raise ValueError(f'actuator {act} ({key}) is not a position servo')

    stored = e.robots.actuator_input_rounding()
    for key, val in flat_targets.items():
        act = target_to_act[key]
        bounds = binding.ranges.get(act)
        if bounds and not stored(bounds[0]) <= stored(val) <= stored(bounds[1]):
            raise ValueError(f'target outside control range for {key} ({act}): {val} not in {bounds}')

    # Resolve max_step_delta (scalar, per-key, or per-group)
    raw_msd = p['max_step_delta']
    if isinstance(raw_msd, (int, float)):
        max_deltas = {k: float(raw_msd) for k in flat_targets}
    else:
        max_deltas = {}
        for k in flat_targets:
            if k in raw_msd:
                max_deltas[k] = float(raw_msd[k])
            elif target_origin.get(k) in raw_msd:
                max_deltas[k] = float(raw_msd[target_origin[k]])
            else:
                raise ValueError('missing max_step_delta for target: ' + k)

    # Read start values (measured joint q for 1:1 joints, current actuator input for tendon/coupled actuators)
    snap = e.snapshot()
    robot_snap = next(r for r in snap['model_robots'] if r['instance'] == instance)
    inputs_snap = robot_snap['inputs']
    joint_q_snap = snap['joint_q']
    start = {}
    units = {}
    for k in flat_targets:
        j = target_to_joint[k]
        if j is not None and j in (binding.coordinates or {}):
            start[k] = float(joint_q_snap[binding.coordinates[j]])
            units[k] = 'rad'
        else:
            start[k] = float(inputs_snap[target_to_act[k]])
            units[k] = 'ctrl'
        if not math.isfinite(start[k]):
            raise ValueError('nonfinite measured state for ' + k)
        bounds = binding.ranges.get(target_to_act[k])
        if bounds is not None:
            start[k] = min(max(start[k], bounds[0]), bounds[1])

    # Optional effort limits (only allowed on hand/gripper actuators)
    caps = {}
    if 'target_force' in p and p['target_force'] is not None:
        allowed_ee = hand_and_gripper_actuators(binding)
        target_acts = list(target_to_act.values())
        ee_acts = [a for a in target_acts if a in allowed_ee]
        if not ee_acts:
            raise ValueError('target_force requires at least one gripper or hand actuator in targets')
        fmap = resolve_effort_limits(e, binding, ee_acts, p['target_force'])
        for act_name, t_force in fmap.items():
            cap = e.robots.actuator_effort_cap(instance, act_name)
            if cap is None:
                cap = EffortCap(e, instance, act_name)
            limits = max(cap.original[0], -t_force), min(cap.original[1], t_force)
            if limits[0] > limits[1]:
                raise ValueError('requested force outside actuator range: ' + act_name)
            caps[act_name] = (cap, limits)

    segments = joint_segments(start, flat_targets, p['steps'], max_deltas)
    data = dict(
        completed=False,
        reason=None,
        steps_advanced=0,
        targets_written=0,
        initial_q=start,
        final_target=None,
        final_q=start,
        tracking_error=None,
        units=units,
        contact=None,
        detection_delay_control_steps=1 if guard else None,
    )

    def read_final():
        s = e.snapshot()
        r = next(x for x in s['model_robots'] if x['instance'] == instance)
        out = {}
        for k in flat_targets:
            j = target_to_joint[k]
            if j is not None and j in (binding.coordinates or {}):
                out[k] = float(s['joint_q'][binding.coordinates[j]])
            else:
                out[k] = float(r['inputs'][target_to_act[k]])
        return out

    def contact():
        if not guard:
            return None
        with e.read_state() as state:
            sample = read_contact_forces(e, state, max_contacts=4096)
        data['contact'] = {k: v for k, v in sample.items() if k != 'contacts'}
        if not (sample['supported'] and sample['sample_valid'] and sample['complete'] and not sample['truncated']):
            return 'contact sample unavailable: ' + sample.get('reason', 'incomplete sample')
        pair = set(guard['shape_pair'])
        force = sum(
            math.sqrt(sum(v * v for v in row['force_world_N']))
            for row in sample['contacts']
            if {s['shape_index'] for s in row['shapes']} == pair
        )
        data['contact'].update(shape_pair=guard['shape_pair'], sum_force_norm_N=force, threshold_N=guard['max_force_N'])
        if force >= guard['max_force_N']:
            substep = monitor.substep if monitor else (e.step_count - initial_step) * e.config.substeps
            data['stop'] = dict(index=0, condition=guard, substep=substep, value=force)
            if monitor:
                monitor.hit = data['stop']
                monitor.reason = 'contact force threshold'
            return 'contact force threshold'
        return None

    def before(i):
        if e.generation != command.generation:
            return 'stale generation'
        if getattr(e, 'fault', None) is not None:
            return 'physics fault'
        reason = contact() if i == 0 else None
        if reason:
            return reason
        seg = segments[i]
        ctrl = {target_to_act[k]: seg[k] for k in flat_targets}
        e.robots.set_actuator_controls(instance, ctrl, generation=command.generation, keep_effort=bool(caps))
        if i == 0:
            for act_name, (cap, lims) in caps.items():
                e.robots.set_actuator_effort_cap(instance, act_name, cap, lims)
        service._tcp_goals.pop(instance, None)
        data.update(final_target=seg, targets_written=i + 1)
        return None

    def after(i):
        if e.generation != command.generation:
            return 'stale generation'
        if getattr(e, 'fault', None) is not None:
            return 'physics fault'
        if monitor and guard:
            if monitor.incomplete:
                data['contact'] = dict(
                    supported=True, sample_valid=False, complete=False, reason=monitor.incomplete,
                    generation=e.generation, step=e.step_count, time_s=e.sim_time,
                )
            else:
                count, substep, solver_time, force = monitor.pair_info
                receipt = data['contact']
                receipt.update(step=e.step_count, time_s=e.sim_time, contact_count=count, returned_count=count, sum_force_norm_N=force)
                receipt['sample'].update(control_step=e.step_count, substep=substep,
                                         time_s=e.sim_time - receipt['sample']['substep_s'], solver_time_s=solver_time)
        return monitor.reason if monitor else contact()

    initial_step = e.step_count
    service.interrupt_history('robot motion')
    service.history.boundary('robot motion')
    try:
        data['reason'] = service.motion_runner(len(segments), before_step=before, after_step=after)
        data['completed'] = data['reason'] is None and (e.step_count - initial_step == len(segments))
    except Exception as exc:
        data['reason'] = f'{type(exc).__name__}: {exc}'
    finally:
        data['steps_advanced'] = e.step_count - initial_step
        if guard and monitor is None:
            data['substeps_advanced'] = data['steps_advanced'] * e.config.substeps
            data.setdefault('stop', None)
        try:
            data['final_q'] = read_final()
            if not all(math.isfinite(v) for v in data['final_q'].values()):
                raise ValueError('nonfinite final joint measurement')
            if data['final_target'] is not None:
                data['tracking_error'] = {k: data['final_target'][k] - data['final_q'][k] for k in flat_targets}
        except Exception as exc:
            data.update(
                completed=False, final_q=None, tracking_error=None, final_q_reason=str(exc),
                reason=(data['reason'] or '') + '; final read: ' + str(exc),
            )
        if not data['completed']:
            service._tcp_goals.pop(instance, None)
            service.pause('robot motion: ' + str(data['reason']))
    if data['final_target'] is not None:
        data['reached'] = {k: abs(data['final_target'][k] - flat_targets[k]) <= 1e-9 for k in flat_targets}
    if caps:
        data['effort_limits'] = {n: lims for n, lims in e.robots.actuator_effort_limits(instance).items() if n in caps}
    return data
