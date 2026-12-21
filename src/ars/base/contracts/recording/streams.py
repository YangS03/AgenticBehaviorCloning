"""Versioned recording streams, independent of array and simulation libraries."""
import math
import re

KINDS = {'joint_position', 'gripper', 'hand', 'base_pose', 'base_velocity', 'ee_pose', 'ee_delta', 'other'}
RECORDING_FIELD_TAGS = {'*': 'world', 'schema': 'meta', 'source': 'meta'}


def streams(recording):
    """Return named v2 stream views, including each available initial vector."""
    initial = recording.get('initial', {})
    if recording.get('schema') == 'ars.recording.v2':
        return {name: dict(stream, **({'initial': initial[name]} if name in initial else {}))
                for name, stream in recording['streams'].items()}
    if recording.get('schema', 'ars.droid-recording.v1') != 'ars.droid-recording.v1':
        raise ValueError('schema: unsupported recording version')
    actions = recording['actions']
    joints = actions['joint_position']
    result = dict(joint_position=dict(kind='joint_position', role='action',
        names=[f'joint_{i}' for i in range(len(joints[0]))], unit='rad', values=joints,
        source='actions.joint_position'),
        gripper=dict(kind='gripper', role='action', names=['gripper_position'], unit='normalized_0_1',
        values=[[v] for v in actions['gripper_position']], source='actions.gripper_position'))
    if 'joint_positions' in initial:result['joint_position']['initial'] = initial['joint_positions']
    if 'gripper_position' in initial:result['gripper']['initial'] = [initial['gripper_position']]
    return result


def _require(condition, field):
    if not condition:raise ValueError(field)


def _finite(value, field):
    if isinstance(value, float):
        _require(math.isfinite(value), field)
    elif isinstance(value, dict):
        for name, item in value.items():_finite(item, f'{field}.{name}')
    elif isinstance(value, list):
        for i, item in enumerate(value):_finite(item, f'{field}[{i}]')


def _vector(value, width, field):
    _require(isinstance(value, list) and len(value) == width, field + ': width')
    for i, number in enumerate(value):
        _require(type(number) in (int, float) and math.isfinite(number), f'{field}[{i}]')


def validate(recording):
    """Validate a v1 or v2 recording; raise ValueError with the offending field."""
    _require(isinstance(recording, dict), 'recording')
    _finite(recording, 'recording')
    version = recording.get('schema')
    _require(version in ('ars.droid-recording.v1', 'ars.recording.v2'), 'schema')
    if version == 'ars.droid-recording.v1':
        actions = recording.get('actions', {})
        _require(isinstance(actions.get('joint_position'), list) and bool(actions['joint_position']), 'actions.joint_position')
        _require(isinstance(actions['joint_position'][0], list), 'actions.joint_position[0]')
        _require(isinstance(actions.get('gripper_position'), list), 'actions.gripper_position')
        view = streams(recording)
        times = recording.get('control', {}).get('t_s')
        count = len(actions['joint_position'])
    else:
        for field in ('source', 'robot', 'control', 'streams', 'initial', 'cameras'):
            _require(isinstance(recording.get(field), dict), field)
        for key in ('dataset', 'url', 'revision', 'episode', 'license'):
            _require(type(recording['source'].get(key)) in (str, int), 'source.' + key)
        _require(isinstance(recording['robot'].get('description'), str), 'robot.description')
        for key in ('principal_camera', 'world_frame'):
            _require(isinstance(recording.get(key), str), key)
        _require(recording['principal_camera'] in recording['cameras'], 'principal_camera')
        view = recording['streams']
        times = recording['control'].get('t_s')
        _require(isinstance(times, list) and bool(times), 'control.t_s')
        count = len(times)
    if times is not None:
        _vector(times, count, 'control.t_s')
        _require(times[0] == 0 and all(b > a for a, b in zip(times, times[1:])), 'control.t_s: order')
    _require(bool(view), 'streams')
    for name, stream in view.items():
        field = f'streams.{name}'
        _require(isinstance(name, str) and re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name), field + ': identifier')
        _require(isinstance(stream, dict), field)
        _require(stream.get('kind') in KINDS, field + '.kind')
        _require(stream.get('role') in ('action', 'state'), field + '.role')
        names = stream.get('names')
        _require(isinstance(names, list) and bool(names) and all(isinstance(n, str) for n in names), field + '.names')
        for key in ('unit', 'source'):
            _require(isinstance(stream.get(key), str) and bool(stream[key]), field + '.' + key)
        if stream['kind'] == 'joint_position':
            _require(stream['unit'] in ('rad', 'm'), field + '.unit')
        if stream['kind'].startswith(('base_', 'ee_')):
            _require(isinstance(stream.get('frame'), str) and bool(stream['frame']), field + '.frame')
        if stream['kind'] in ('base_pose', 'ee_pose', 'ee_delta'):
            _require(stream.get('rotation') in ('quat_xyzw', 'rpy', 'axis_angle'), field + '.rotation')
        if 'note' in stream:_require(isinstance(stream['note'], str), field + '.note')
        values = stream.get('values')
        _require(isinstance(values, list) and len(values) == count, field + '.values: rows')
        for i, row in enumerate(values):_vector(row, len(names), f'{field}.values[{i}]')
        if version == 'ars.droid-recording.v1' and 'initial' in stream:
            _vector(stream['initial'], len(names), 'initial.' + name)
    if version == 'ars.recording.v2':
        for name, value in recording['initial'].items():
            _require(name in view, 'initial.' + name)
            _vector(value, len(view[name]['names']), 'initial.' + name)
        for name, camera in recording['cameras'].items():
            field = f'cameras.{name}'
            _require(isinstance(camera, dict), field)
            _require(isinstance(camera.get('video'), str), field + '.video')
            _require(isinstance(camera.get('frames'), list), field + '.frames')
            _vector(camera.get('t_s'), len(camera['frames']), field + '.t_s')
