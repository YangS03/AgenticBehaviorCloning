"""Short answers of an evaluation session. What stays the same (names, order, limits, units) is in ars_policy_spec, which
the agent reads once; ars_robot_state gives lists in that order; a timed action gives what the next decision needs."""

from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base

LOADED = .5                                   # share of its force limit from which an actuator is listed in `loaded`
OFF_TARGET = {'rad': .05, 'm': .005}          # distance to the input of the moment from which a joint is listed in `off_target`
READING = {
    'q': 'rad, a sliding joint m', 'qd': 'rad/s, m/s', 'tau': 'joint torque or force, N*m, N',
    'target, force, error': 'per actuator: input now (it moves to your target at the speed limit), force (N*m, N), input minus position',
    'force_at_limit, target_at_limit': 'actuators at their limit',
    'tcp, tcp_goal, target': '[x, y, z, qx, qy, qz, qw] in the robot base frame, m; target: of this call',
    'arm': 'arm joint positions now, in the order of arm_actuators',
    'end_effector': 'joint positions now, in the order of its channel',
    'loaded': f'force / force limit, from {LOADED:g}',
    'off_target': f'joints that lag their input by more than {OFF_TARGET["rad"]:g} rad or {OFF_TARGET["m"]*1000:g} mm: input minus position'}


def _short(value, digits):
    return None if value is None else round(float(value), digits) + 0.   # + 0.: no -0.0


def _row(values, digits=4):
    return [_short(v, digits) for v in values]


def _label(name, actuator):
    joints = actuator.get('joints') or ()
    return joints[0] if len(joints) == 1 else name


CAMERA_UNITS = ('m; quaternion xyzw; pose of the camera axes (z into the image, x right, y down) in the frame of `link`, or in the '
                'robot base frame for a fixed camera; intrinsics in pixels of the full image')


def camera_rows(cameras, sites, robot, base_pose):
    """The calibration of an arm's own cameras and of the fixed ones: `cameras` are rows of the scene's camera rig, `sites`
    those of the robot model. A camera on another robot is left out."""
    sites, out = {row['name']: row for row in sites}, []
    for camera in cameras:
        mount = camera['mount']
        pose = [*mount['position'], *mount['quaternion']]
        if mount['kind'] == 'world':
            where, pose = dict(fixed=True), tcp_pose_in_base(base_pose, pose)
        elif mount.get('instance') == robot and mount.get('site') in sites:
            site = sites[mount['site']]
            w, x, y, z = site['quat']
            where, pose = dict(link=site['body']), compose_pose([*site['pos'], x, y, z, w], pose)
        else:
            continue
        out.append(dict(name=camera['id'], **where, position=_row(pose[:3], 5), quaternion=_row(pose[3:], 5),
                        **{k: camera[k] for k in ('model', 'width', 'height', 'intrinsics', 'lens') if k in camera}))
    return out


def reading_order(info):
    """The part of ars_policy_spec that explains the lists of ars_robot_state."""
    return dict(joints=list(info['q']), actuators=list(info['actuators']),
                max_force=[(info.get('forces') or {}).get(a) for a in info['actuators']])


def state_answer(proprio, info):
    """The whole reading of one arm, as lists in `reading_order`."""
    joints, actuators = proprio['joints'], proprio['actuators']
    names = info['actuators']
    rows = [actuators.get(a) or {} for a in names]
    out = {key: [_short((joints.get(j) or {}).get(key), digits) for j in info['q']] for key, digits in (('q', 4), ('qd', 3), ('tau', 3))}
    out.update(target=_row([r.get('ctrl') for r in rows]), force=_row([r.get('force') for r in rows], 3),
               error=_row([r.get('error') for r in rows]))
    for key, flag in (('force_at_limit', 'force_saturated'), ('target_at_limit', 'ctrl_at_limit')):
        limited = [a for a, r in zip(names, rows) if r.get(flag)]
        if limited:
            out[key] = limited
    out['tcp'] = {r['tcp']: _row(r['achieved']) for r in proprio['tcp']}
    goals = {r['tcp']: _goal(r) for r in proprio['tcp'] if r.get('goal')}
    if goals:
        out['tcp_goal'] = goals
    openings = {r['tcp']: r['jaw_opening_m'] for r in proprio['tcp'] if r.get('jaw_opening_m')}
    if openings:
        out['jaw_opening_m'] = openings
    return out


def _goal(row):
    out = dict(pose=_row(row['goal']), position_error_m=_short(row['position_error_m'], 4),
               orientation_error_rad=_short(row['orientation_error_rad'], 4))
    ik = {k: v for k, v in (row.get('ik') or {}).items() if v is not None}
    return dict(out, ik=ik) if ik.get('position_error_m', 0) > .001 or ik.get('orientation_error_rad', 0) > .01 else out


def motion_answer(proprio, info, policy, done=None):
    """What a timed call did to the arm of `policy`. `done`: the receipt of the command it got in this call."""
    joints, actuators, out = proprio['joints'], proprio['actuators'], {}
    row = next((r for r in proprio['tcp'] if r['tcp'] == policy['eef']['tcp']), None)
    if row is not None:
        out['tcp'] = _row(row['achieved'])
    target = (done or {}).get('target')
    if target:
        out['target'] = (_row([*target['position'], *target['quaternion']]) if 'position' in target else
                         {name: _short(value, 4) for name, value in target.items()})
    if row is not None and row.get('jaw_opening_m'):
        out['jaw_opening_m'] = row['jaw_opening_m']

    def position(actuator):
        own = info['joint_of'].get(actuator)
        return joints[own]['q'] if own in joints else (actuators.get(actuator) or {}).get('length')
    if policy['action_space'] == 'joint':
        out['arm'] = _row([position(a) for a in info['arm']])
    if info['effectors']:
        out['end_effector'] = {channel: _row([position(a) for a in names]) for channel, names in info['effectors'].items()}
    loaded, away = {}, {}
    for name in info['actuators']:
        actuator = actuators.get(name) or {}
        label, limit = _label(name, actuator), (info.get('forces') or {}).get(name)
        if limit and abs(actuator.get('force') or 0.) >= LOADED*limit:
            loaded[label] = _short(actuator['force']/limit, 2)
        unit = 'm' if any((joints.get(j) or {}).get('unit') == 'N' for j in actuator.get('joints') or ()) else 'rad'
        if abs(actuator.get('error') or 0.) > OFF_TARGET[unit]:
            away[label] = _short(actuator['error'], 3)
    out.update({k: v for k, v in (('loaded', loaded), ('off_target', away)) if v})
    ik = (done or {}).get('ik') or {}
    if ik and (not ik.get('within_tolerance', True) or ik.get('warnings')):
        out['ik'] = {k: v for k, v in ik.items() if k in ('within_tolerance', 'position_error_m', 'orientation_error_rad', 'warnings')}
    return out
