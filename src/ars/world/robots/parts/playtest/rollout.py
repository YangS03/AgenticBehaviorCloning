"""Recorded-action replay, state tracking and one fixed FK frame calibration."""
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ars.world.assets.sources import digest
from ars.world.robots.parts.playtest.reports import write_json
from ars.base.contracts.robots.playtest_config import quantity
from ars.world.robots.parts.playtest.config import mapped_columns


def read_rollout(directory, mapping):
    if mapping['format'] == 'droid-recording':
        path = directory / 'recording.json'
        recording = json.loads(path.read_text(encoding='utf-8'))
        actions, states = recording['actions'], recording['observed']
        action_time = np.asarray(recording['control']['t_s'])
        state_time = np.asarray(recording['observation_t_s'])
        camera = recording['cameras'][recording['principal_camera']]
        timestamps = json.loads((directory / camera['timestamps']).read_text(encoding='utf-8'))
        video = directory / camera['video']
        video_times = timestamps['t_s']
        source = {'recording.json': digest(path)}
    else:
        import pyarrow.parquet as pq
        actions = pq.read_table(directory / 'actions.parquet').to_pydict()
        states = pq.read_table(directory / 'states.parquet').to_pydict()
        metadata = json.loads((directory / 'meta.json').read_text(encoding='utf-8'))
        action_time = np.asarray(actions[mapping['timestamp_column']])
        state_time = np.asarray(states[mapping['timestamp_column']])
        camera = next(view for view in metadata['views'] if view['name'] == mapping['principal_view'])
        video = directory / camera['file']
        leading = camera.get('leading_extra_frames', 0)
        video_times = (np.arange(camera['frames']) - leading) / camera['fps']
        source = {name: digest(directory / name) for name in ('actions.parquet', 'states.parquet', 'meta.json')}
    origin = action_time[0]
    return dict(actions=mapped_columns(actions, mapping['actions']), states=mapped_columns(states, mapping['states']),
                gripper_actions=mapped_columns(actions, {'gripper': mapping['gripper']['action']})['gripper'],
                gripper_states=mapped_columns(states, {'gripper': mapping['gripper']['state']})['gripper'],
                action_time=action_time - origin, state_time=state_time - origin, raw_states=states,
                video=video, video_times=np.asarray(video_times) - origin, source_files={**source, video.name: digest(video)})


def tracking(sim_time, simulated, recorded_time, recorded):
    values = np.interp(recorded_time, sim_time, simulated)
    error = values - recorded
    shifts = np.arange(-.5, .501, .01)
    scores = []
    for shift in shifts:
        valid = (recorded_time + shift >= sim_time[0]) & (recorded_time + shift <= sim_time[-1])
        difference = np.interp(recorded_time[valid] + shift, sim_time, simulated) - recorded[valid]
        scores.append(float(np.mean(difference ** 2)))
    lag = None if float(np.ptp(recorded)) < 1e-8 else float(shifts[int(np.argmin(scores))])
    return dict(rms=float(np.sqrt(np.mean(error ** 2))), max_abs=float(abs(error).max()), lag_s=lag,
                lag_search_s=[-.5, .5], lag_convention='positive: simulated motion follows recorded motion')


def static_sag(data, joints, source, *, quiet_s=.5, still=.01, count=8, approach_s=1.5):
    """Recorded command-state gap where command and state stayed within `still` (rad or m) for `quiet_s`.

    Each point keeps the recorded commands of the preceding `approach_s` plus its window: joint friction makes the gap depend on
    how the point was reached, so the playtest replays that approach.
    """
    time = data['state_time']
    states = np.column_stack([data['states'][joint] for joint in joints])
    rows = np.searchsorted(data['action_time'], time + 1e-8, side='right') - 1
    commands = np.column_stack([data['actions'][joint] for joint in joints])[np.clip(rows, 0, None)]
    starts = np.searchsorted(time, time - quiet_s)
    flags = [bool(rows[i] >= 0 and time[i] - time[0] >= quiet_s and np.ptp(states[s:i + 1], axis=0).max() <= still
                  and np.ptp(commands[s:i + 1], axis=0).max() <= still) for i, s in enumerate(starts)]
    # One point per still segment: its last window, averaged over the window.
    ends = [i for i, flag in enumerate(flags) if flag and (i + 1 == len(flags) or not flags[i + 1])]
    windows = [slice(starts[i], i + 1) for i in ends]
    gaps = commands - states
    chosen = [windows[i] for i in np.unique(np.linspace(0, len(windows) - 1, min(count, len(windows))).astype(int))] if windows else []
    recorded = np.column_stack([data['actions'][joint] for joint in joints])
    def approach(w):
        start, end = time[w.start] - approach_s, time[w.stop - 1]
        first = max(int(np.searchsorted(data['action_time'], start + 1e-8, side='right')) - 1, 0)
        last = int(np.searchsorted(data['action_time'], end + 1e-8, side='right'))
        return dict(t_s=np.round(data['action_time'][first:last] - end, 6).tolist(),
                    commands={joint: np.round(recorded[first:last, j], 6).tolist() for j, joint in enumerate(joints)},
                    window_s=float(end - time[w.start]), still=still)
    points = [dict(t_s=float(time[w.stop - 1]), command=dict(zip(joints, commands[w].mean(axis=0).tolist())),
                   gap=dict(zip(joints, gaps[w].mean(axis=0).tolist())), approach=approach(w)) for w in chosen]
    steps = [np.diff(np.unique(states[:, j])) for j in range(len(joints))]
    noise = np.max([gaps[w].std(axis=0) for w in windows], axis=0) if windows else np.zeros(len(joints))
    tolerance = {joint: float(max(3 * noise[j], steps[j].min() if len(steps[j]) else 0.)) for j, joint in enumerate(joints)}
    return dict(points=dict(value=points, source=f'recorded command minus state, mean over {quiet_s} s windows where command and '
                                                 f'state stayed within {still}; {source}'),
                tolerance=dict(value=tolerance, source='per joint: max(3 sigma of the gap within those windows, smallest recorded state step); '
                               + source))


def fk_comparison(rig, data, spec):
    joints = np.column_stack([data['states'][joint] for joint in rig.problem.joints])
    fk = np.asarray([rig.kin.local.read_kinematics('robot_fk', {'q': q.tolist()})['pose'] for q in joints])
    raw = np.asarray(data['raw_states'][spec['column']])
    measured_position = raw[:, spec['position_indices']] * quantity(spec['position_scale'])
    angles = raw[:, spec['rotation_indices']]
    measured_rotation = (Rotation.from_euler('xyz', angles, degrees=spec['rotation_units'] == 'deg')
                         if spec['rotation'] == 'euler_xyz' else Rotation.from_quat(angles))
    model_rotation = Rotation.from_quat(fk[:, 3:])
    def transformed(x):
        base, tcp = Rotation.from_rotvec(x[3:6]), Rotation.from_rotvec(x[9:12])
        return base.apply(fk[:, :3] + model_rotation.apply(x[6:9])) + x[:3], base * model_rotation * tcp
    def residual(x):
        position, rotation = transformed(x)
        return np.r_[(position - measured_position).ravel(), (measured_rotation.inv() * rotation).as_rotvec().ravel()]
    start = np.zeros(12)
    start[:3] = np.mean(measured_position - fk[:, :3], axis=0)
    solution = least_squares(residual, start, max_nfev=300, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    position, rotation = transformed(solution.x)
    error_m = np.linalg.norm(position - measured_position, axis=1)
    error_rad = (measured_rotation.inv() * rotation).magnitude()
    return dict(frame=spec['frame'], samples=len(joints), fit='one constant base transform and one constant TCP transform, whole rollout',
                base_pose_xyzw=[*solution.x[:3].tolist(), *Rotation.from_rotvec(solution.x[3:6]).as_quat().tolist()],
                tcp_pose_xyzw=[*solution.x[6:9].tolist(), *Rotation.from_rotvec(solution.x[9:12]).as_quat().tolist()],
                position_rms_m=float(np.sqrt(np.mean(error_m ** 2))), position_max_m=float(error_m.max()),
                rotation_rms_rad=float(np.sqrt(np.mean(error_rad ** 2))), rotation_max_rad=float(error_rad.max()),
                fit_converged=bool(solution.success), fit_jacobian_rank=int(np.linalg.matrix_rank(solution.jac)),
                per_sample_position_m=error_m.tolist(), per_sample_rotation_rad=error_rad.tolist())


def run_rollout(manifest, config, out, device, directory, *, rig_type, render):
    mapping = config['rollout']
    data = read_rollout(directory, mapping)
    initial = {name: float(values[0]) for name, values in data['states'].items()}
    initial[mapping['gripper']['measurement_joint']] = float(data['gripper_states'][0])
    base = quantity(mapping['base_pose_xyzw']) if 'base_pose_xyzw' in mapping else None
    with rig_type(manifest, config, out, device, render=render, initial=initial, base=base) as rig:
        measurement = mapping['gripper']['measurement_joint']
        times, samples, gripper = [], [], []
        def record(d, force):
            times.append(float(d.time))
            samples.append(list(rig.joints().values()))
            gripper.append(rig.measured_joint(measurement))
        record(rig.data(), 0.)
        rig.sample_callback = record
        rig.phase = 'recorded actions'
        command = -1
        clipped = []
        scheduling = []
        duration = max(data['state_time'][-1], data['action_time'][-1])
        for _ in range(int(np.ceil(duration * 100))):
            time = float(rig.data().time)
            row = int(np.searchsorted(data['action_time'], time + 1e-8, side='right') - 1)
            if row != command:
                values = {actuator: float(data['actions'][joint][row]) for joint, actuator in zip(rig.problem.joints, rig.problem.actuators)}
                values[rig.gripper] = float(data['gripper_actions'][row])
                for name, value in list(values.items()):
                    bounds = rig.desc['ranges'][name]
                    if bounds is not None:
                        applied = float(np.clip(value, *bounds))
                        if applied != value:
                            clipped.append(dict(row=row, actuator=name, commanded=value, applied=applied))
                        values[name] = applied
                rig.call('actuators', dict(instance='arm', values=values))
                scheduling.append(time - float(data['action_time'][row]))
                command = row
            rig.settle(.01)
        rig.sample_callback = None
        samples = np.asarray(samples)
        metrics = dict(source_files=data['source_files'], recorded_rate_hz=float(1 / np.median(np.diff(data['action_time']))),
                       control_hz=100, max_command_delay_s=max(scheduling), clipped_commands=clipped,
                       joint_tracking={name: {**tracking(times, samples[:, i], data['state_time'], data['states'][name]),
                                              'unit': 'm' if int(rig.kin.local.backend.kin.model.joint(name).type[0]) == 2 else 'rad'}
                                       for i, name in enumerate(rig.problem.joints)},
                       gripper_tracking={**tracking(times, gripper, data['state_time'], data['gripper_states']),
                                         'unit': 'm' if int(rig.kin.local.backend.kin.model.joint(measurement).type[0]) == 2 else 'rad'},
                       gripper_mapping=mapping['gripper'],
                       gripper_measurement_joint=measurement, base_pose_known='base_pose_xyzw' in mapping,
                       initial_arm_state=initial, **rig.health())
        if 'ee_pose' in mapping:
            metrics['fk_comparison'] = fk_comparison(rig, data, mapping['ee_pose'])
        sources = ', '.join(f'{name} sha256 {sha}' for name, sha in data['source_files'].items())
        metrics['static_sag'] = static_sag(data, rig.problem.joints, f'rollout {directory.name} ({sources})')
        write_json(out / 'static_sag.json', metrics['static_sag'])
        metrics['verdict'] = 'MEASURED: no existing recorded-tracking error threshold'
        write_json(out / 'tracking.json', dict(t_s=times, joints=samples.tolist(), gripper=gripper))
        write_json(out / 'metrics.json', metrics)
    if render:
        from ars.world.robots.parts.playtest.media import compare_video
        compare_video(out / 'front-side.mp4', data['video'], data['video_times'], out / 'real-sim.mp4')
    return metrics
