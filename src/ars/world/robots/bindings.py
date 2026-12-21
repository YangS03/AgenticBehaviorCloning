"""Per-pack replay bindings (`replay_bindings.json` next to the manifest) and native position-servo joints."""
import json
from pathlib import Path
from ars.base.contracts.robots.actuation import joint_servo, position_law
from ars.base.contracts.recording.streams import streams
from ars.base.contracts.recording.replay_mapping import affine, validate_bindings

FIELD_TAGS = {'*': 'structure'}


def position_joints(ir):
    """Actuator -> joint for one-to-one native position servos."""
    result = {}
    for a in ir.actuators:
        law = position_law(a['gaintype'], a['biastype'], a['gainprm'], a['biasprm'], a['pid']['input'] == 'pos' if 'pid' in a else 1)
        if a['trntype'] == 0 and joint_servo(a['dyntype'], a['gear'], law):
            joint = ir.joints[a['trnid'][0]]
            if joint['type'] in (2, 3):result[a['name']] = joint['name']
    return result


def actuator_ranges(robot):
    """Actuator -> [low, high] (None when unlimited) of a provisioned robot."""
    return {a: limits for c in robot['channels'].values() for a, limits in c['ranges'].items()}


def servo_joints(robot):
    """Actuator -> joint of a provisioned robot's position-servo channels."""
    return {a: j for c in robot['channels'].values() for a, j in zip(c['actuators'], c['servo_joints'], strict=True) if j}


def ik_bindings(entry, recording):
    """Resolve cited EE bindings to the tracker's gated joint streams (metres/xyzw transforms)."""
    result = dict(entry, bindings=[], ignored=dict(entry.get('ignored', {})))
    for binding in entry['bindings']:
        if 'ik' not in binding:
            result['bindings'].append(binding)
            continue
        name, spec = binding['stream'], binding['ik']
        for key in ('tcp_from_ee', 'base_from_frame'):
            value = spec[key]
            if len(value) != 7 or any(not math.isfinite(v) for v in value) or abs(sum(v*v for v in value[3:])-1) > 1e-5:
                raise ValueError(f'{name}: ik.{key} must be a metres/xyzw rigid transform')
        report = recording.get('ik_tracking', {}).get(name)
        if report is None or report['status'] != 'PASS' or report['transform'] != spec:
            raise ValueError(f'{name}: run IK tracker before replay; no matching passed trajectory')
        for output, actuators in report['outputs'].items():
            result['bindings'].append(dict(instance=binding['instance'], stream=output, actuators=actuators))
        result['ignored'][name] = f'Converted by ars.world.robots.ik.track to {list(report["outputs"])}'
    return result


def prepare_ik_inputs(robots, recording, inputs, out):
    """Track all bound instances before freezing a separate replay-input directory."""
    import shutil
    from ars.world.robots.ik.track import track_recording, TrackingError
    converted = recording
    for index, robot in enumerate(robots['robots']):
        scene = robot['scene']
        path = Path(scene['pack']).with_name('replay_bindings.json')
        entry = json.loads(path.read_text(encoding='utf-8')).get(recording['source']['dataset']) if path.is_file() else None
        selected = [b for b in entry['bindings'] if b['instance'] == index and 'ik' in b] if entry else []
        if not selected:continue
        try:
            converted = track_recording(scene['pack'], converted, dict(bindings=selected),
                source_root=scene['source_root'], cache_root=out/'robot-cache', configuration=scene.get('ik'))
        except TrackingError as error:
            (out/'ik-report.json').write_text(json.dumps(error.reports, indent=2)+'\n', encoding='utf-8')
            raise
    if converted is recording:return inputs, recording
    target = out/'ik-inputs'
    shutil.copytree(inputs, target, dirs_exist_ok=True)
    (target/'recording.source.json').write_text(json.dumps(recording, indent=2)+'\n', encoding='utf-8')
    (target/'recording.json').write_text(json.dumps(converted, indent=2)+'\n', encoding='utf-8')
    return target, converted


def replay_defaults(robots, recording):
    """Mapping v2 from the packs' bindings for this dataset; sets each instance's initial joints. None without bindings."""
    entries = {}
    for index, robot in enumerate(robots['robots']):
        path = Path(robot['scene']['pack']).with_name('replay_bindings.json')
        entry = json.loads(path.read_text(encoding='utf-8')).get(recording['source']['dataset']) if path.is_file() else None
        if entry is not None:entries.setdefault(path, (entry, []))[1].append(index)
    if not entries:return None
    mapping = dict(schema='ars.replay-mapping.v2', bindings=[], ignored={})
    for entry, indices in entries.values():
        entry = ik_bindings(entry, recording)
        validate_bindings(entry, recording, {i: actuator_ranges(robots['robots'][i]) for i in indices})
        mapping['bindings'].extend(dict(b, instance=robots['robots'][b['instance']]['scene']['name']) for b in entry['bindings'])
        mapping['ignored'].update(entry.get('ignored', {}))
    mapping['ignored'] = {n: why for n, why in mapping['ignored'].items() if n not in {b['stream'] for b in mapping['bindings']}}
    validate_bindings(mapping, recording, {r['scene']['name']: actuator_ranges(r) for r in robots['robots']})
    view = streams(recording)
    for robot in robots['robots']:
        joints, scene = servo_joints(robot), robot['scene']
        scene['initial_joints'] = {}
        for binding in mapping['bindings']:
            if binding['instance'] != scene['name'] or 'transform' in binding:continue
            if 'initial' not in view[binding['stream']]:raise ValueError(f"recording.initial lacks {binding['stream']}")
            values = affine(view[binding['stream']]['initial'], binding.get('map'))
            gripper_ranges = {a: limits for c in robot['channels'].values() if c['kind'] == 'gripper'
                              for a, limits in c['ranges'].items() if limits is not None}
            for actuator, value in zip(binding['actuators'], values, strict=True):
                if actuator not in joints:continue
                if actuator in gripper_ranges:
                    low, high = gripper_ranges[actuator]
                    # Measured gripper readings may cross a hard stop; replay still checks its 1e-5 initial error gate.
                    value = min(high, max(low, value))
                scene['initial_joints'][joints[actuator]] = value
    return mapping
