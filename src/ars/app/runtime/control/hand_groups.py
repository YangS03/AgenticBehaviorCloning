"""Robot-agnostic finger, joint-group and channel resolution for hands and grippers."""
from ars.world.robots.actuators.transmissions import actuator_driven_joints
from ars.world.robots.validation import channel_kind


def hand_and_gripper_actuators(binding):
    """All actuator names belonging to channels of kind 'gripper' or 'hand'."""
    return {
        name
        for key, ch in binding.semantics.get('channels', {}).items()
        if channel_kind(key, ch) in ('gripper', 'hand')
        for name in ch.get('actuators', ())
    }


def group_to_actuators(execution, binding):
    """Map every semantic channel and joint_group name -> ordered list of actuator names."""
    groups = {}
    channels = binding.semantics.get('channels', {})
    for cname, ch in channels.items():
        groups[cname] = list(ch.get('actuators', ()))

    driven = actuator_driven_joints(binding.kinematic_xml)
    joint_to_acts = {}
    for act_name, joints in driven.items():
        for j in joints:
            joint_to_acts.setdefault(j, []).append(act_name)

    for gname, joints in binding.semantics.get('joint_groups', {}).items():
        acts = []
        seen = set()
        for j in joints:
            for a in joint_to_acts.get(j, ()):
                if a not in seen:
                    seen.add(a)
                    acts.append(a)
        # Fallback for spatial-tendon hands (e.g. Aero) where tendon wraps sites instead of joints:
        # match actuators in hand channels whose name contains the group name or first 2 chars prefix.
        if not acts:
            hand_acts = [a for k, c in channels.items() if channel_kind(k, c) in ('hand', 'gripper') for a in c.get('actuators', ())]
            gl = gname.lower()
            aliases = {gl}
            if gl == 'little':
                aliases.add('pinky')
            elif gl == 'pinky':
                aliases.add('little')
            elif gl == 'thumb':
                aliases.update(('th1', 'th2', 'th_'))
            for a in hand_acts:
                al = a.lower()
                if any(tok in al for tok in aliases) and a not in seen:
                    seen.add(a)
                    acts.append(a)
        if acts and gname not in groups:
            groups[gname] = acts

    # Also support finger-level names inside humanoid left_hand / right_hand channels if hand_tips declares them.
    for cname, tips in (binding.semantics.get('hand_tips') or {}).items():
        ch_acts = list(channels.get(cname, {}).get('actuators', ()))
        side_prefix = 'left_' if cname.startswith('left') else ('right_' if cname.startswith('right') else '')
        for fname in tips:
            key = f'{side_prefix}{fname}' if side_prefix else fname
            fl = fname.lower()
            aliases = {fl}
            if fl in ('pinky', 'little'):
                aliases.update(('pinky', 'little'))
            matched = [a for a in ch_acts if any(tok in a.lower() for tok in aliases)]
            if matched:
                groups.setdefault(key, matched)
                if not side_prefix:
                    groups.setdefault(fname, matched)
    return groups


def expand_actuator_values(execution, binding, raw_values, *, allowed=None):
    """Expand flat {actuator: val} or grouped {group: {act: val} | val} into flat {actuator: float}."""
    if not isinstance(raw_values, dict) or not raw_values:
        raise ValueError('actuator values must be a non-empty mapping')
    groups = group_to_actuators(execution, binding)
    flat = {}
    for key, val in raw_values.items():
        if isinstance(val, dict):
            # Per-group nested mapping: {group_name: {actuator_name: float}}
            if key not in groups:
                raise ValueError('unknown robot group/channel: ' + str(key))
            allowed_in_group = set(groups[key])
            for sub_k, sub_v in val.items():
                if sub_k not in binding.actuators:
                    raise ValueError('unknown actuator: ' + str(sub_k))
                if sub_k not in allowed_in_group:
                    raise ValueError(f'actuator {sub_k} does not belong to group {key}')
                if sub_k in flat:
                    raise ValueError('duplicate actuator target: ' + str(sub_k))
                flat[sub_k] = float(sub_v)
        elif key in binding.actuators:
            if key in flat:
                raise ValueError('duplicate actuator target: ' + str(key))
            flat[key] = float(val)
        elif key in groups:
            for act in groups[key]:
                if act in flat:
                    raise ValueError('duplicate actuator target: ' + str(act))
                flat[act] = float(val)
        else:
            raise ValueError('unknown actuator or group: ' + str(key))
    if allowed is not None and not set(flat) <= allowed:
        bad = sorted(set(flat) - allowed)
        raise ValueError('force and ramp options require gripper or hand actuators: ' + ', '.join(bad))
    return flat


def resolve_effort_limits(execution, binding, actuator_names, target_force):
    """Resolve scalar or per-finger/per-actuator target_force -> {actuator_name: float}."""
    if target_force is None:
        return {}
    if isinstance(target_force, (int, float)) and not isinstance(target_force, bool):
        val = float(target_force)
        if val <= 0:
            raise ValueError('target_force must be positive')
        return {name: val for name in actuator_names}
    if not isinstance(target_force, dict) or not target_force:
        raise ValueError('target_force must be a positive number or non-empty mapping')
    groups = group_to_actuators(execution, binding)
    target_set = set(actuator_names)
    resolved = {}
    default_val = None
    for key, raw in target_force.items():
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or float(raw) <= 0:
            raise ValueError(f'target_force[{key}] must be positive')
        val = float(raw)
        if key == 'default':
            default_val = val
        elif key in binding.actuators:
            if key in target_set:
                resolved[key] = val
        elif key in groups:
            for act in groups[key]:
                if act in target_set:
                    resolved[act] = val
        else:
            raise ValueError('unknown target_force actuator or group: ' + str(key))
    if default_val is not None:
        for name in actuator_names:
            resolved.setdefault(name, default_val)
    return resolved


def joint_to_actuator_map(execution, binding):
    """Map direct 1:1 joint name -> actuator name for this robot binding."""
    driven = actuator_driven_joints(binding.kinematic_xml)
    j2a = {}
    for act_name, joints in driven.items():
        if len(joints) == 1:
            j2a.setdefault(joints[0], act_name)
    return j2a
