"""Offline, bounded EE target tracking on the instance's prepared CPU kinematic model."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

from ars.world.assets.sources import digest
from ars.base.contracts.recording.streams import validate
from ars.base.contracts.world_frame import compose_pose, tcp_pose_in_base, WXYZ_FROM_XYZW
from ars.world.robots.bindings import position_joints
from ars.world.robots.ik import DEFAULT_BACKEND, create_backend
from ars.world.robots.ik.problem import IkProblem, POSITION_SUCCESS_M, ORIENTATION_SUCCESS_RAD, ORIENTATION_SCALE
from ars.world.robots.library.catalog import pack_source_root
from ars.world.robots.manager import RobotManager

FIELD_TAGS = {'*': 'structure'}
IDENTITY = [0., 0., 0., 0., 0., 0., 1.]
CONVENTION_SOURCE = ('https://github.com/simpler-env/ManiSkill2_real2sim/blob/main/'
                     'mani_skill2_real2sim/agents/controllers/pd_ee_pose.py')


def pose(values, rotation, unit='m, rad'):
    """Recording xyz + rotation to metres/xyzw; RPY is extrinsic XYZ."""
    v = np.asarray(values, dtype=float).copy()
    if unit == 'mm, deg':
        v[:3] *= .001
        if rotation != 'quat_xyzw':v[3:] = np.deg2rad(v[3:])
    elif unit not in ('native', 'm, rad', 'm'):
        raise ValueError(f'unsupported EE unit: {unit}')
    if rotation == 'rpy':q = Rotation.from_euler('xyz', v[3:]).as_quat()
    elif rotation == 'axis_angle':q = Rotation.from_rotvec(v[3:]).as_quat()
    elif rotation == 'quat_xyzw':q = Rotation.from_quat(v[3:]).as_quat()
    else:raise ValueError(f'unsupported EE rotation: {rotation}')
    return [*v[:3], *q]


def compose_delta(previous_target, delta, frame):
    """Base-axis deltas pivot at EE (SimplerEnv ee_align); TCP deltas postmultiply."""
    if frame in ('base', 'robot base'):
        result = compose_pose(delta, previous_target)
        result[:3] = (np.asarray(previous_target[:3]) + delta[:3]).tolist()
        return result
    if frame == 'tcp':return compose_pose(previous_target, delta)
    raise ValueError(f'EE frame must be base or tcp, got {frame!r}')


def fit_transform(source, target):
    """Least-squares fixed target_from_source from paired FK/recorded poses; report every residual."""
    source, target = np.asarray(source), np.asarray(target)
    rs, rt = Rotation.from_quat(source[:, 3:]), Rotation.from_quat(target[:, 3:])
    rotation = (rt * rs.inv()).mean()
    translation = np.mean(target[:, :3] - rotation.apply(source[:, :3]), axis=0)
    def errors(x):
        r = Rotation.from_rotvec(x[3:])
        return np.concatenate(((r.apply(source[:, :3])+x[:3]-target[:, :3]).ravel(),
                               (ORIENTATION_SCALE*(rt.inv()*r*rs).as_rotvec()).ravel()))
    fitted = least_squares(errors, [*translation, *rotation.as_rotvec()]).x
    translation, rotation = fitted[:3], Rotation.from_rotvec(fitted[3:])
    errors_p = np.linalg.norm(rotation.apply(source[:, :3]) + translation - target[:, :3], axis=1)
    errors_r = (rt.inv() * rotation * rs).magnitude()
    return dict(transform=[*translation.tolist(), *rotation.as_quat().tolist()],
                position_error_m=errors_p.tolist(), orientation_error_rad=errors_r.tolist(),
                position_rms_m=float(np.sqrt(np.mean(errors_p**2))),
                orientation_rms_rad=float(np.sqrt(np.mean(errors_r**2))))


def prepare_problem(manifest, spec, source_root, cache_root, configuration=None):
    """Use the same prepared XML, semantics, actuator limits and backend options as scene IK."""
    prepared = RobotManager(source_root, cache_root).prepare(manifest)
    semantics = prepared.ir.semantics
    frames = semantics.get('tcp_frames') or {'default': dict(site=semantics['tcp'].get('site', 'ars_tcp'),
        joints=semantics['joint_groups']['arm'], actuators=semantics['channels']['arm']['actuators'])}
    frame = dict(frames[spec['tcp']], tcp=spec['tcp'])
    servos = position_joints(prepared.ir)
    if len(frame['actuators']) != len(frame['joints']) or any(servos.get(a) != j for a, j in zip(frame['actuators'], frame['joints'])):
        raise ValueError('IK replay requires one-to-one native position servos')
    binding = SimpleNamespace(kinematic_xml=str(prepared.xml), semantics=semantics, coordinates={},
        mount_pose=IDENTITY, ranges={a['name']: a['ctrlrange'] if a['ctrllimited'] else None for a in prepared.ir.actuators})
    configuration = configuration or {}
    if configuration.get('objective'):raise ValueError('offline IK replay does not execute scene Python objectives')
    problem = IkProblem.from_binding(binding, frame, configuration.get('options'))
    return problem, configuration.get('backend', DEFAULT_BACKEND), prepared.ir.sha256


def _residual(result):
    p, r = result.position_error_m, result.orientation_error_rad
    return dict(position_error_m=p, orientation_error_rad=r,
                within_tolerance=p <= POSITION_SUCCESS_M and r <= ORIENTATION_SUCCESS_RAD,
                collision_free=result.collision_free)


def track_stream(recording, binding, problem, backend_name, pack_sha):
    name, spec = binding['stream'], binding['ik']
    stream = recording['streams'][name]
    if stream['role'] != 'action' or stream['kind'] not in ('ee_pose', 'ee_delta'):
        raise ValueError(f'{name}: IK requires an EE action stream')
    if list(problem.actuators) != binding['actuators']:
        raise ValueError(f'{name}: binding actuators must follow the TCP joint order')
    if not spec['source'].strip():raise ValueError(f'{name}: IK transform source is required')
    frame = spec.get('frame', stream['frame'])
    if frame not in ('base', 'robot base', 'tcp'):
        raise ValueError(f'{name}: unresolved EE frame {frame!r}; cite ik.frame explicitly')
    base, tcp = spec['base_from_frame'], spec['tcp_from_ee']
    inverse_tcp = tcp_pose_in_base(tcp, IDENTITY)
    to_tcp = lambda ee: compose_pose(compose_pose(base, ee), inverse_tcp)
    backend = create_backend(backend_name, problem)
    q = np.asarray(problem.home)
    qpos = np.asarray(problem.home_full)
    backend.kin.set_base(qpos)
    p, quat = backend.kin.pose(q)
    home_tcp = [*p, *quat[1:], quat[0]]
    states = [n for n, s in recording['streams'].items() if s['role'] == 'state' and s['kind'] == 'ee_pose']
    state_name = spec.get('state_stream', name + '_state' if name + '_state' in states else states[0] if len(states) == 1 else None)
    if states and state_name is None:raise ValueError(f'{name}: specify ik.state_stream for multiple EE states')
    if state_name is not None:
        state = recording['streams'][state_name]
        state_frame = spec.get('frame', state['frame'])
        if state_frame not in ('base', 'robot base'):raise ValueError(f'{state_name}: initial pose must be base-relative')
        target = pose(recording['initial'].get(state_name, state['values'][0]), state['rotation'], spec.get('unit', state['unit']))
        wanted = np.asarray(to_tcp(target))
        solved = backend.solve(q, (wanted[:3], wanted[3:][list(WXYZ_FROM_XYZW)]), qpos=qpos)
        q = solved.q
        initial = dict(source=state_name, **_residual(solved))
    else:
        target = tcp_pose_in_base(base, compose_pose(home_tcp, tcp))
        initial = dict(source='assumption: pack home TCP pose; no recorded EE state', position_error_m=0.,
                       orientation_error_rad=0., within_tolerance=True, collision_free=backend.kin.contacts(q) == 0)
    initial_q = q.copy()
    units = ['m' if int(backend.kin.model.joint(j).type[0]) == 2 else 'rad' for j in problem.joints]
    bounds = spec.get('max_joint_delta', {j: .05 if u == 'm' else .5 for j, u in zip(problem.joints, units)})
    if set(bounds) != set(problem.joints) or any(not np.isfinite(v) or v <= 0 for v in bounds.values()):
        raise ValueError('ik.max_joint_delta must give a positive finite rad/m bound for every TCP joint')
    delta = np.array([bounds[j] for j in problem.joints])
    rows, residuals, targets, failure_at = [], [], [], []
    consecutive = 0
    for index, values in enumerate(stream['values']):
        value = pose(values, stream['rotation'], spec.get('unit', stream['unit']))
        if stream['kind'] == 'ee_delta':target = compose_delta(target, value, frame)
        elif frame == 'tcp':raise ValueError('absolute EE poses require a base frame')
        else:target = value
        wanted = np.asarray(to_tcp(target))
        bounded = replace(problem, lower=tuple(np.maximum(problem.lower, q-delta)),
                          upper=tuple(np.minimum(problem.upper, q+delta)))
        step = create_backend(backend_name, bounded)
        solved = step.solve(q, (wanted[:3], wanted[3:][list(WXYZ_FROM_XYZW)]), qpos=qpos, previous=q)
        detail = _residual(solved)
        detail['joint_delta'] = (solved.q-q).tolist()
        detail['joint_limit_hits'] = [j for j, v, lo, hi in zip(problem.joints, solved.q, problem.lower, problem.upper)
                                     if min(abs(v-lo), abs(v-hi)) <= 1e-7]
        consecutive = 0 if detail['within_tolerance'] else consecutive + 1
        if consecutive == 2:failure_at.append(index)
        q = solved.q
        rows.append(q.tolist()); residuals.append(detail); targets.append(wanted.tolist())
    passed = sum(r['within_tolerance'] for r in residuals)
    report = dict(status='PASS' if not failure_at and initial['within_tolerance'] else 'FAIL',
        backend=backend_name, pack_sha256=pack_sha, tcp=spec['tcp'], initial=initial,
        delta_reference='previous target; base axes pivot at EE; tcp postmultiplication', convention_source=CONVENTION_SOURCE,
        max_joint_delta=bounds, position_threshold_m=POSITION_SUCCESS_M, rotation_threshold_rad=ORIENTATION_SUCCESS_RAD,
        within_tolerance_fraction=passed/len(rows), consecutive_failure_at=failure_at,
        position_max_m=max(r['position_error_m'] for r in residuals),
        rotation_max_rad=max(r['orientation_error_rad'] for r in residuals),
        joint_limit_hit_samples=sum(bool(r['joint_limit_hits']) for r in residuals),
        residuals=residuals, targets_in_base=targets, candidate_joints=rows, initial_joints=initial_q.tolist(), transform=spec)
    outputs = {}
    # Mixed hinge/slide chains use separate typed streams; mapping still writes one instance per sample.
    for unit in dict.fromkeys(units):
        indices = [i for i, u in enumerate(units) if u == unit]
        output_name = name + '_ik' + ('' if unit == units[0] else '_' + unit)
        outputs[output_name] = dict(kind='joint_position', role='action', unit=unit,
            names=[problem.joints[i] for i in indices], values=[[row[i] for i in indices] for row in rows],
            source=f'ars.world.robots.ik.track; pack sha256 {pack_sha}; stream {name}',
            initial=[float(initial_q[i]) for i in indices], actuators=[problem.actuators[i] for i in indices])
    return outputs, report


class TrackingError(ValueError):
    def __init__(self, reports):
        self.reports = reports
        failed = {n: dict(fraction=r['within_tolerance_fraction'], consecutive_failure_at=r['consecutive_failure_at'],
                          initial=r['initial']) for n, r in reports.items() if r['status'] == 'FAIL'}
        super().__init__('IK replay refused (1 mm / 0.01 rad): ' + json.dumps(failed))


def track_recording(manifest, recording, entry, *, source_root, cache_root, configuration=None):
    validate(recording)
    output, reports = deepcopy(recording), {}
    for binding in entry['bindings']:
        if 'ik' not in binding:continue
        problem, backend, model_sha = prepare_problem(manifest, binding['ik'], source_root, cache_root, configuration)
        generated, report = track_stream(recording, binding, problem, backend, digest(manifest))
        report['prepared_sha256'] = model_sha
        report['outputs'] = {n: s.pop('actuators') for n, s in generated.items()}
        reports[binding['stream']] = report
        for name, stream in generated.items():
            output['initial'][name] = stream.pop('initial')
            output['streams'][name] = stream
    if any(r['status'] == 'FAIL' for r in reports.values()):raise TrackingError(reports)
    output.setdefault('ik_tracking', {}).update(reports)
    validate(output)
    return output


def track_file(manifest, recording, bindings, dataset, out, *, source_root=None, cache_root=None):
    manifest, recording, out = Path(manifest).resolve(), Path(recording), Path(out)
    entry = json.loads(Path(bindings).read_text(encoding='utf-8'))[dataset]
    data = json.loads(recording.read_text(encoding='utf-8'))
    if data['source']['dataset'] != dataset:raise ValueError('dataset differs from recording.source.dataset')
    if source_root is None:
        source_root = pack_source_root(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        output = track_recording(manifest, data, entry, source_root=source_root, cache_root=cache_root or out.parent/'ik-cache')
    except TrackingError as error:
        out.with_suffix('.ik-report.json').write_text(json.dumps(error.reports, indent=2)+'\n', encoding='utf-8')
        raise
    out.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8')
    return dict(status='PASS', recording=str(out), tracking=output['ik_tracking'], tags=['structure'])
