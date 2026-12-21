"""Translate the robot policy action to bounded worker commands."""
import json
import math
from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base, qaxis, qmul, normalized
from ars.world.robots.validation import channel_kind


ACT_FIELDS = {('eef', 'delta'): ('delta_position', 'delta_rotation'), ('eef', 'absolute'): ('position', 'quaternion'),
              ('joint', None): ('actuators',)}


def act_fields(policy):
    space = policy['action_space']
    return {*ACT_FIELDS[space, policy['eef']['mode'] if space == 'eef' else None], 'gripper', 'end_effector', 'robot'}


def robot_reading(state, instance):
    """Commanded inputs and measured joint coordinates (joint -> q) of one robot instance in a published state."""
    joint_q = state.get('joint_q') or []
    found = next((m for m in state.get('model_robots') or [] if m.get('instance') == instance), {})
    q = {k: float(joint_q[i]) for k, i in (found.get('coordinates') or {}).items() if isinstance(i, int) and 0 <= i < len(joint_q)}
    return dict(inputs={k: float(v) for k, v in (found.get('inputs') or {}).items()}, q=q)

def joint_actuators(data, instance):
    """{joint: actuator} for the actuators that drive exactly one joint, from the joint torque readout."""
    rows = ((data or {}).get('robots') or {}).get(instance, {}).get('actuators') or {}
    return {row['joints'][0]: name for name, row in rows.items() if len(row.get('joints') or ()) == 1}

def commanded(state, instance, tcp):
    """World pose of this TCP's accepted target in the current generation, or None."""
    goals = (state.get('tcp_goals') or {}).get(instance) or {}
    goal = goals if tcp == 'default' else (goals.get('frames') or {}).get(tcp) or {}
    pose = goal.get('pose')
    return [float(v) for v in pose] if isinstance(pose, list) and len(pose) == 7 and goal.get('generation') == state.get('generation') else None

def arm_sites(sites, policy):
    """(sites, actuators) of the policy's arm among the TCP frames `sites` of its robot; actuators None is all of them.
    An arm of a robot with several arms has its own frame, and the hand its frame declares or the policy names."""
    arm = policy.get('arm')
    if arm is None:
        return sites, None
    if arm['shared']:
        frame = policy['eef']['tcp']
        frames = [r['tcp'] for r in sites]
        others = {json.dumps(r.get('channels') or {}, sort_keys=True) for r in sites if r['tcp'] != frame}
        sites = [r for r in sites if r['tcp'] == frame]
        if not sites:
            raise ValueError(f'arm {arm["name"]!r}: {frame!r} is not a TCP frame of {policy["robot"]!r}; frames: {frames}')
    channels = {n: c for site in sites for n, c in (site.get('channels') or {}).items()}
    ends = [n for n, c in channels.items() if channel_kind(n, c) in ('hand', 'gripper')]
    named = arm['effectors']
    if named is not None:
        unknown = sorted(set(named) - set(ends))
        if unknown:
            raise ValueError(f'arm {arm["name"]!r}: effectors {unknown} are not hand or gripper channels of {policy["robot"]!r}; it has {ends}')
    elif not arm['shared']:
        return sites, None
    elif ends and json.dumps(sites[0].get('channels') or {}, sort_keys=True) in others:   # the same hands at every frame
        raise ValueError(f'arm {arm["name"]!r}: {policy["robot"]!r} does not say which hand belongs to frame {frame!r}; '
                         f'name it in the policy, "effectors": some of {ends}')
    keep = [*(ends if named is None else named),
            *(n for n, c in channels.items() if channel_kind(n, c) == 'arm' and not arm['shared'])]
    return sites, {*(a for site in sites for a in site.get('actuators') or []), *(a for n in keep for a in channels[n]['actuators'])}


def controller_line(mode):
    """One line about the control mode a scene chose for the robot (controller.chosen_mode)."""
    kinds = ', '.join(f'{name} ({row["kind"]}): {row["law"]}' for name, row in mode['modes'].items())
    names = {'kp': 'kp', 'kd': 'kd', 'ki': 'ki', 'integral_limit': 'integral limit', 'torque': 'torque limit'}
    gains = [f'{names[f]} ' + (f'{values[0]:g}' if len(set(values)) == 1 else ' '.join(f'{v:g}' for v in values)) for f in names
             if len(values := [row[f] for row in mode['joints'].values() if f in row]) == len(mode['joints'])]
    return f'{kinds}; {", ".join(gains)} (N*m, rad, s; {", ".join(mode["joints"])})'


def robot_spec(sites, policy, data=None, state=None):
    """The policy robot's specification from the scene (manifest) and, when given, the joint torque readout."""
    robot = policy['robot']
    sites = [r for r in sites if r['instance'] == robot]
    if not sites:
        raise ValueError(f'the policy robot {robot!r} is not in this scene')
    sites, own = arm_sites(sites, policy)
    first = sites[0]
    ranges = {a: span for site in sites for a, span in (site.get('ranges') or {}).items()}
    reading = ((data or {}).get('robots') or {}).get(robot, {})
    ranges.update({a: row.get('ctrlrange') for a, row in reading.get('actuators', {}).items()})
    channels = {n: c for site in sites for n, c in site.get('channels', {}).items()}
    if state is not None:
        channels = robot_reading(state, robot).get('control_semantics', channels)
    if own is not None:
        channels = {n: c for n, c in channels.items() if set(c['actuators']) <= own}
    grouped = {}
    for name, channel in channels.items():
        kind = channel_kind(name, channel)
        grouped.setdefault(kind, {})[name] = dict(actuators=channel['actuators'],
            ranges={a: ranges.get(a) for a in channel['actuators']})
    arm = [a for site in sites for a in site.get('actuators') or []]
    arm.extend(a for c in grouped.get('arm', {}).values() for a in c['actuators'])
    effectors = {**grouped.get('gripper', {}), **grouped.get('hand', {})}
    named = policy['gripper']['actuators']
    gripper = (list(next(iter(effectors.values()))['actuators']) if len(effectors) == 1 else []) if named == 'from-robot' else list(named)
    span = policy['gripper']['range']
    if span == 'from-robot':
        span = ranges.get(gripper[0]) if gripper else None
    joints = ((data or {}).get('robots') or {}).get(robot, {}).get('joints') or {}
    if own is not None and joints:
        driven = {j for a, row in reading.get('actuators', {}).items() if a in own for j in row.get('joints') or ()}
        joints = {j: v for j, v in joints.items() if j in driven}
    return {'instance': robot, 'channels': grouped,
            **({'controller': controller_line(first['controller_mode'])} if first.get('controller_mode') else {}),
            'arm_actuators': {a: ranges.get(a) for a in arm if a not in gripper},
            'joint_order': first.get('joints') or [], 'gripper_actuators': gripper, 'gripper_range': span, 'tcp_frames': [r['tcp'] for r in sites],
            # limits in rad (hinge) / m (slide); tau_unit is the unit of the joint's tau in ars_robot_state.
            'joints': {j: {'limits': v.get('limits'), 'tau_unit': v.get('unit')} for j, v in joints.items()}}

def plan(policy, arguments, sites, state, spec, *, saturate=False, aliases=None):
    """(worker commands, receipt) of one action. saturate (a timed eval call): the policy's per-action caps do not
    apply, since the call's duration bounds the motion, a value outside a range is clipped and named in
    receipt['limited'], and an end_effector target may name joints. `aliases`: {joint: actuator}."""
    robot, space, eef, joint = policy['robot'], policy['action_space'], policy['eef'], policy['joint']
    delta_position, delta_rotation, position, quaternion, actuators, gripper, end_effector = (
        arguments.get(key) for key in ("delta_position", "delta_rotation", "position", "quaternion", "actuators", "gripper", "end_effector"))
    given = {k for k, v in arguments.items() if v is not None}
    allowed = act_fields(policy)
    if not given:
        raise ValueError(f'empty action; this policy\'s action fields: {sorted(allowed)}')
    if given - allowed:
        raise ValueError(f'action fields {sorted(given - allowed)} are not in this policy\'s action space ({space}'
                        f'{" " + eef["mode"] if space == "eef" else ""}); allowed: {sorted(allowed)}; nothing was changed')
    violations, values = [], {}
    limited = []
    effectors = {**spec['channels'].get('gripper', {}), **spec['channels'].get('hand', {})}
    requested = dict(end_effector or {})
    scalar_channel = None
    if gripper is not None:
        if len(effectors) != 1 or spec['channels'].get('hand') or not spec['gripper_actuators']:
            violations.append('gripper: use end_effector with a named channel and a vector for a hand')
        else:
            channel = scalar_channel = next(iter(effectors))
            if channel in requested:violations.append('gripper and end_effector name the same channel')
            requested[channel] = gripper
    for channel, target in requested.items():
        if channel not in effectors:
            violations.append(f'end_effector: unknown gripper/hand channel {channel!r}')
            continue
        names = spec['gripper_actuators'] if channel == scalar_channel else effectors[channel]['actuators']
        if saturate and isinstance(target, dict):
            chosen = {(aliases or {}).get(name, name): value for name, value in target.items()}
            unknown = [name for name in target if (aliases or {}).get(name, name) not in names]
            if unknown or not target:
                known = {actuator: joint for joint, actuator in (aliases or {}).items()}
                violations.append(f'end_effector.{channel}: ' + (f'unknown joints {unknown}' if unknown else 'no joint named')
                                  + f'; its joints: {[known.get(a, a) for a in names]}')
                continue
            names, target = list(chosen), list(chosen.values())
        if not isinstance(target, list):
            if channel in spec['channels'].get('hand', {}):
                violations.append(f'end_effector.{channel}: hand requires a vector')
                continue
            target = [target] * len(names)
        if len(target) != len(names):
            violations.append(f'end_effector.{channel}: expected {len(names)} values')
            continue
        for actuator, value in zip(names, target, strict=True):
            value = float(value)
            span = effectors[channel]['ranges'][actuator]
            if saturate and math.isfinite(value) and span:
                clipped = min(span[1], max(span[0], value))
                if clipped != value:
                    limited.append(f'{actuator} {value:g} is outside its range [{span[0]:.4g}, {span[1]:.4g}]')
                value = clipped
            if not math.isfinite(value) or (span and not span[0] <= value <= span[1]):
                violations.append(f'end_effector.{channel}.{actuator}: {value} outside {span}')
            policy_span = spec['gripper_range'] if actuator in spec['gripper_actuators'] and (
                channel == scalar_channel or policy['gripper']['range'] != 'from-robot') else None
            if policy_span and not policy_span[0] <= value <= policy_span[1]:
                if saturate:
                    limited.append(f'{actuator} {value:g} is outside the policy range [{policy_span[0]:.4g}, {policy_span[1]:.4g}]')
                    value = min(policy_span[1], max(policy_span[0], value))
                else:
                    violations.append(f'gripper.range: {value} outside {policy_span}')
            values[actuator] = value
    out = {'robot': robot, 'frame': 'base', 'action': {'robot': robot, **{k: arguments[k] for k in sorted(given)}}}
    # A hand without an arm may have no frame at the policy TCP: a timed call can still move its joints.
    hand_only = saturate and not given & {'delta_position', 'delta_rotation', 'position', 'quaternion'} and not any(
        r['instance'] == robot and r['tcp'] == eef['tcp'] for r in sites)
    if space == 'eef' and hand_only:
        pass
    elif space == 'eef':
        sites = [r for r in sites if r['instance'] == robot]
        site = next((r for r in sites if r['tcp'] == eef['tcp']), None)
        if site is None:
            raise ValueError(f'the policy TCP {eef["tcp"]!r} is not a TCP frame of {robot!r}; frames: {[r["tcp"] for r in sites]}')
        goal = commanded(state, robot, site['tcp'])
        base = goal if goal is not None else compose_pose(state['body_q'][site['body_index']], site['local_pose'])
        if eef['frame'] == 'world':
            raise ValueError('student actions and workspace use base coordinates; choose base or tcp')
        base = tcp_pose_in_base(site['mount_pose'], base)
        if eef['mode'] == 'delta':
            step = math.hypot(*[float(v) for v in delta_position or (0, 0, 0)])
            turn = math.hypot(*[float(v) for v in delta_rotation or (0, 0, 0)])
            offset = list(delta_position or (0, 0, 0))
            turn_quat = qaxis(delta_rotation or (0, 0, 0))
            if eef['frame'] == 'tcp':
                target_pose = compose_pose(base, [*offset, *turn_quat])
                target, rotation = target_pose[:3], target_pose[3:]
            else:
                target = [base[i] + offset[i] for i in range(3)]
                rotation = qmul(turn_quat, base[3:])
            out['relative_to'] = 'commanded_target' if goal is not None else 'current_tcp'
        else:
            target = [float(v) for v in position or base[:3]]
            rotation = normalized([float(v) for v in quaternion]) if quaternion is not None else base[3:]
            step = math.dist(target, base[:3])
            turn = 2 * math.acos(min(1., abs(sum(a * b for a, b in zip(normalized(base[3:]), rotation)))))
        if not saturate and step > eef['max_translation_m'] + 1e-12:
            violations.append(f'eef.max_translation_m: translation {step:.4f} m > {eef["max_translation_m"]:g} m')
        if not saturate and turn > eef['max_rotation_rad'] + 1e-12:
            violations.append(f'eef.max_rotation_rad: rotation {turn:.4f} rad > {eef["max_rotation_rad"]:g} rad')
        box = eef['workspace']
        if box is not None and not all(lo - 1e-12 <= v <= hi + 1e-12 for v, lo, hi in zip(target, box['min'], box['max'])):
            if saturate:
                limited.append(f'the TCP position is outside the workspace min {box["min"]} max {box["max"]} (m, base frame)')
                target = [min(hi, max(lo, v)) for v, lo, hi in zip(target, box['min'], box['max'])]
            else:
                violations.append(f'eef.workspace: target {[round(float(v), 4) for v in target]} outside min {box["min"]} max {box["max"]}')
    else:
        inputs = robot_reading(state, robot)['inputs']
        for name, value in (actuators or {}).items():
            span = spec['arm_actuators'].get(name, ...)
            if span is ...:
                violations.append(f'actuators: {name!r} is not an arm actuator of {robot!r} ({sorted(spec["arm_actuators"])})')
                continue
            now = float(inputs.get(name, 0.))
            wanted = float(value) + (now if joint['mode'] == 'delta' else 0.)
            if saturate and span and not span[0] <= wanted <= span[1]:
                limited.append(f'{name} {wanted:g} is outside its range [{span[0]:.4g}, {span[1]:.4g}]')
                wanted = min(span[1], max(span[0], wanted))
            if not saturate and abs(wanted - now) > joint['max_delta_rad'] + 1e-12:
                violations.append(f'joint.max_delta_rad: {name} change {abs(wanted - now):.4f} > {joint["max_delta_rad"]:g}')
            if span and not span[0] <= wanted <= span[1]:
                violations.append(f'{name} range: {wanted:.4f} outside [{span[0]:g}, {span[1]:g}]')
            values[name] = wanted
    if violations:
        raise ValueError('action refused, nothing was changed: ' + '; '.join(violations))
    commands = []
    if values:
        # On a robot with several arms the frame says whose motion this is, so that the other arm goes on.
        shared = (policy.get('arm') or {}).get('shared')
        commands.append(('actuators', dict(instance=robot, values=values, **({'tcp': eef['tcp']} if shared else {}))))
    if space == 'eef' and not hand_only:
        world = compose_pose(site['mount_pose'], [*target, *rotation])
        payload = dict(instance=robot, position=world[:3], quaternion=normalized(world[3:]))
        if site['tcp'] != 'default':
            payload['tcp'] = site['tcp']
        commands.append(('tcp_target', payload))
        out['target'] = dict(position=[round(v,5) for v in target], quaternion=[round(v,6) for v in rotation])
    elif values and not hand_only:
        out['target'] = {k:round(v,6) for k,v in values.items()}
    if limited:
        out['limited'] = limited
    return commands, out
