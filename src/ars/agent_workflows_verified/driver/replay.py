"""Recorded actuator targets through the editor's worker and online Episode."""
import asyncio
import hashlib
import json
import math
import shutil
import time
import uuid
from pathlib import Path
from ars.base.contracts.recording.streams import streams
from ars.base.contracts.recording.replay_mapping import clip_targets, initial_targets, rotation_zyx, targets as binding_targets, validate_bindings
from ars.base.records.samples import read_samples, write_base_tracks, write_samples
from .diagnostics import contact_record


CONTACT_SAMPLES = 300  # contact reads per replay: every k-th sample, k = max(1, samples // 300), and the last one; the
                       # diagnostics need contact starts and ends (one sampled sample apart), not every step
CONTACT_READ_S = 30.  # wall-time cap on all contact reads of one replay; reads measured ~5 ms each (300 reads ~1.5 s)
REPLAY_FIELD_TAGS = {'*': 'world', 'schema': 'meta', 'clock_assumption': 'meta',
                     'alignment_error_max_s': 'meta'}


def base_error(values, target):
    """Position (m) and rotation (deg) error of virtual base coordinates x, y, [z,] yaw[, pitch, roll] against a target."""
    planar = len(values) == 3
    position = math.dist(values[:2] if planar else values[:3], target[:2] if planar else target[:3])
    a, b = (rotation_zyx(v[2], 0., 0.) if planar else rotation_zyx(*v[3:6]) for v in (values, target))
    trace = sum(a[k][i]*b[k][i] for i in range(3) for k in range(3))
    return position, math.degrees(math.acos(max(-1., min(1., (trace-1)/2))))


def clock(recording, video=None):
    control = recording.get('control', {})
    from ars.base.contracts.recording.streams import streams
    count = len(control['t_s']) if control.get('t_s') is not None else len(next(iter(streams(recording).values()))['values'])
    if control.get('t_s') is not None:
        times = list(control['t_s'])
        period = (times[-1] - times[0]) / (count - 1) if count > 1 else 0.
        return times, period, None
    metadata = recording.get('metadata', {})
    rate = control.get('hz') or metadata.get('control_hz') or metadata.get('fps') or recording.get('video', {}).get('fps')
    if rate is None:
        import av
        with av.open(str(video)) as container:rate = float(container.streams.video[0].average_rate)
    period = 1. / rate
    return [i * period for i in range(count)], period, f'No sample timestamps; uniform spacing at {rate:g} Hz from nominal control rate or video fps.'


def actuator_ranges(robots):
    """Instance -> {actuator: range or None} of provisioned robot_spec rows."""
    return {r['scene']['name']: {a: limits for c in r['channels'].values() for a, limits in c['ranges'].items()}
            for r in robots}


def mapping_problem(mapping, recording, robots):
    """Why a v2 replay mapping cannot run against the recording and robots (the validator's message), else None."""
    if mapping.get('schema') != 'ars.replay-mapping.v2':return None
    try:validate_bindings(mapping, recording, actuator_ranges(robots))
    except ValueError as error:return str(error)
    return None


def recorded_base(recording, calibration):
    """The recorded robot base pose {position, quaternion} (xyzw): recording robot_base, else the calibration's, else the
    recording world frame's origin; and whether either file gives one."""
    base = recording.get('robot_base', calibration.get('robot_base', {}))
    return dict(position=base.get('position', [0, 0, 0]), quaternion=base.get('quaternion', [0, 0, 0, 1])), bool(base)


BASE_TOLERANCE = 1e-6  # m and quaternion component: the composed base is the recorded one, written from the same numbers
JOINT_TOLERANCE = 1e-5  # rad or m: ReplayRunner's initial-joint tolerance


def composed_problem(mapping, recording, robots, instances, base):
    """Why the driver cannot replay the recording on the agent's composed robots (video-replay-compose), else None.

    mapping: task.json `replay`; robots: robot_spec rows of the scene's robots (world.robots.library.provision.scene_robot_specs);
    instances: the scene's model robots (name, position, quaternion, initial_joints); base: recorded_base. The mapping
    must be v2 and fit the recording and robots (mapping_problem); every bound robot stands at the recorded base, and its
    initial_joints give each servoed actuator's joint the mapped first recorded target."""
    if not robots:
        return 'scene.json has no robot: identify the robot the videos show, compose it and add it with ars_scene_set_robots'
    if not isinstance(mapping, dict) or mapping.get('schema') != 'ars.replay-mapping.v2':
        return ('task.json `replay` must be {"schema": "ars.replay-mapping.v2", "bindings": [{instance, stream, actuators, '
                'map}], "ignored": {}} for your robot')
    if problem := mapping_problem(mapping, recording, robots):
        return problem
    view, scene, problems = streams(recording), {r.name: r for r in instances}, []
    for name in dict.fromkeys(b['instance'] for b in mapping['bindings']):
        robot = scene[name]
        quaternion = list(robot.quaternion)
        if (max(abs(a-b) for a, b in zip(robot.position, base['position'])) > BASE_TOLERANCE
                or min(max(abs(a-s*b) for a, b in zip(quaternion, base['quaternion'])) for s in (1, -1)) > BASE_TOLERANCE):
            problems.append(f'{name} base_pose must be the recorded base {json.dumps(base)} '
                            f'(now position {list(robot.position)}, quaternion {quaternion})')
    for binding in mapping['bindings']:
        if 'transform' in binding:continue
        row = next(r for r in robots if r['scene']['name'] == binding['instance'])
        servo = {a: j for c in row['channels'].values() for a, j in zip(c['actuators'], c['servo_joints'], strict=True) if j}
        expected = {servo[a]: v for a, v in zip(binding['actuators'], initial_targets(view[binding['stream']], binding), strict=True)
                    if a in servo}
        have = scene[binding['instance']].initial_joints or {}
        wrong = {j: v for j, v in expected.items() if j not in have or abs(have[j]-v) > JOINT_TOLERANCE}
        if wrong:
            problems.append(f"{binding['instance']} initial_joints must start stream {binding['stream']} at its mapped first "
                            f"recorded targets: set {json.dumps(wrong)}")
    return '; '.join(problems) or None


class ReplayRunner:
    def __init__(self, episode, bridge, recording, mapping, *, robots=(), video=None, check=lambda: None,
                 worker_command=None):
        """robots: the provisioned robot_spec rows (channels with actuators and servo_joints); mapping v2 needs them.
        worker_command: the worker command builder; with it the replay reads the solver's contacts at sampled
        samples: `contact_records` (one diagnostics.contact_record per sample, None where not read) and the report's
        `contacts` (per body pair aggregates)."""
        self.episode, self.bridge = episode, bridge
        self.recording, self.mapping, self.check = recording, mapping, check
        self.robots = {r['scene']['name']: r for r in robots}
        self.video = video
        self.worker_command = worker_command
        self.contact_records = []

    async def contacts(self, state, log):
        """The contact_record of the step behind `state`, or None; sampling stops at the first unsupported read."""
        if self.worker_command is None or log['reason'] is not None:return None
        if log['read_s'] >= CONTACT_READ_S:
            log['reason'] = f"contact reads stopped at the {CONTACT_READ_S:g} s wall-time cap at step {state['step']}"
            return None
        started = time.perf_counter()
        receipt = await self.bridge.read('command', self.worker_command(state['generation'], 'contact_forces',
                                                                        {'max_contacts': 4096}))
        log['read_s'] += time.perf_counter()-started
        if receipt is None or receipt.get('status') != 'APPLIED':
            log['reason'] = f"contact_forces {(receipt or {}).get('status')}: {(receipt or {}).get('error')}"
            return None
        data = receipt['data']
        if not data['supported']:
            log['reason'] = data.get('reason') or 'unsupported'
            return None
        return contact_record(data) if data['step'] == state['step'] else None

    async def write(self, name, payload, sample):
        state = await self.bridge.state()
        result = await self.bridge.write(dict(schema='ars.command.v1', request_id='replay-'+uuid.uuid4().hex,
                                              generation=state['generation'], name=name, payload=payload))
        if result['status'] not in ('APPLIED', 'INTERRUPTED') and self.episode.active:
            raise RuntimeError(f"replay sample {sample} {name} {result['status']} at step {state['step']}: {result.get('error')}")

    async def run(self, task, *, session=None):
        episode, bridge = self.episode, self.bridge
        options = dict(preserve_sessions=(session,)) if session is not None else {}
        await episode.start(task, goal_evaluation=True, **options)
        dt = bridge.manifest()['control_dt_s']
        times, period, assumption = clock(self.recording, self.video)
        state = await bridge.state()
        view = streams(self.recording)
        v2 = self.mapping.get('schema') == 'ars.replay-mapping.v2'
        binding_info = []
        if v2:
            bindings = self.mapping['bindings']
            ranges = actuator_ranges(self.robots.values())
            validate_bindings(self.mapping, self.recording, ranges)
            for binding in bindings:
                robot = next(r for r in state['model_robots'] if r['instance'] == binding['instance'])
                channels = self.robots[binding['instance']]['channels'].values()
                joints = {a: j for c in channels for a, j in zip(c['actuators'], c['servo_joints'], strict=True) if j}
                targets = initial_targets(view[binding['stream']], binding)
                errors = {joints[a]: abs(state['joint_q'][robot['coordinates'][joints[a]]] - v)
                          for a, v in zip(binding['actuators'], targets, strict=True) if a in joints}
                binding_info.append(dict(instance=binding['instance'], stream=binding['stream'],
                    actuators=binding['actuators'], map=binding.get('map'), initial_joint_errors=errors,
                    initial_error_max=max(errors.values(), default=0.)))
            initial_error = max((b['initial_error_max'] for b in binding_info), default=0.)
        else:
            initial = self.recording['initial']['joint_positions']
            robot = next(r for r in state['model_robots'] if r['instance'] == self.mapping['instance'])
            descriptors = [r for r in bridge.manifest()['robots'] if r['instance'] == self.mapping['instance']]
            joints = {a:j for r in descriptors for a,j in zip(r['actuators'],r['joints'],strict=True)}
            initial_error = max(abs(state['joint_q'][robot['coordinates'][joints[a]]] - value)
                                for a,value in zip(self.mapping['joints'],initial,strict=True))
            gripper = self.mapping['gripper']
            (x0, y0), (x1, y1) = gripper['map']
            ranges = {a: limits for r in descriptors for a, limits in r['ranges'].items()}
            if [x0, x1] != [0, 1] or [y0, y1] != ranges[gripper['actuator']]:
                raise ValueError('replay gripper map must span the native actuator range')
            bindings = [dict(instance=self.mapping['instance'], stream='joint_position', actuators=self.mapping['joints'], map=None),
                        dict(instance=self.mapping['instance'], stream='gripper', actuators=[gripper['actuator']], map=gripper['map'])]
        if initial_error > 1e-5:
            raise ValueError('replay initial joints differ from recording')
        rows = [binding_targets(view[b['stream']], b, times) for b in bindings]
        # Recorded samples outside an actuator range are saturated before the command and reported, as playtest does.
        clipped = []
        for index, binding in enumerate(bindings if v2 else ()):
            if 'transform' not in binding:
                rows[index], records = clip_targets(rows[index], binding, ranges[binding['instance']])
                clipped += records
        # Base bindings: recorded vs simulated virtual base pose at each sample time (the hold after the last sample
        # is compared with the last sample).
        tracked = []
        for binding, values in zip(bindings, rows):
            if 'transform' not in binding:continue
            channels = self.robots[binding['instance']]['channels'].values()
            joints = dict(a_j for c in channels for a_j in zip(c['actuators'], c['servo_joints'], strict=True))
            tracked.append(dict(binding=binding, rows=values, joints=[joints[a] for a in binding['actuators']], errors=[]))
        def track(sample, state):
            for row in tracked:
                robot = next(r for r in state['model_robots'] if r['instance'] == row['binding']['instance'])
                actual = [state['joint_q'][robot['coordinates'][j]] for j in row['joints']]
                row['errors'].append(base_error(actual, row['rows'][min(sample, len(row['rows'])-1)]))
        samples = [dict(t_s=times[0], state=state)]
        every = max(1, (len(times)+1) // CONTACT_SAMPLES)
        contacts = dict(reason=None if self.worker_command else 'not requested', read_s=0., every=every)
        contact_records = self.contact_records = [await self.contacts(state, contacts)]
        track(0, state)
        receipts = []
        origin, initial_step = state['time_s'], state['step']
        for index, timestamp in enumerate(times):
            self.check()
            if not episode.active:break
            instances = {}
            for binding, values in zip(bindings, rows):
                instances.setdefault(binding['instance'], {}).update(zip(binding['actuators'], values[index], strict=True))
            for instance, values in instances.items():
                await self.write('actuators', dict(instance=instance, values=values), index)
            end = times[index + 1] if index + 1 < len(times) else timestamp + period
            steps = round((end - times[0]) / dt) - (state['step'] - initial_step)
            if steps:await self.write('step', dict(count=steps), index)
            state = await bridge.state()
            while episode.active and episode.evaluated_step < state['step']:
                self.check()
                await asyncio.sleep(.001)
            actual = times[0] + state['time_s'] - origin
            samples.append(dict(t_s=actual, state=state))
            last = index+1 == len(times) or not episode.active
            contact_records.append(await self.contacts(state, contacts) if last or (index+1) % every == 0 else None)
            track(index + 1, state)
            receipts.append(dict(sample=index, recorded_t_s=timestamp, end_t_s=end,
                                 sim_t_s=actual, steps=steps, alignment_error_s=actual-end))
        if episode.active:
            await episode.finish('failed', 'recording exhausted without Goal success', episode.coord(), episode.usage())
        await asyncio.shield(episode.runner)
        directory = episode.directory
        # ROB-05/TSK-06 evidence: every instance's base mode; tracked bases are kinematically servoed (balance not validated).
        base = []
        for robot in samples[0]['state']['model_robots']:
            instance = robot['instance']
            row = next((r for r in tracked if r['binding']['instance'] == instance), None)
            kind = robot.get('base_mode', self.robots.get(instance, {}).get('base', {}).get('kind', 'fixed'))
            mode = 'dynamic' if kind in ('physics', 'dynamic_planar') else 'fixed'
            entry = dict(instance=instance, kind=kind, mode='track_pose' if row else mode, balance='not validated')
            if row:
                position, rotation = ([e[i] for e in row['errors']] for i in (0, 1))
                entry.update(stream=row['binding']['stream'], samples=len(row['errors']),
                             position_error_max_m=max(position), position_error_rms_m=math.sqrt(sum(e*e for e in position)/len(position)),
                             rotation_error_max_deg=max(rotation), rotation_error_rms_deg=math.sqrt(sum(e*e for e in rotation)/len(rotation)))
            base.append(entry)
        states = directory/f'episode-{episode.id}-replay-samples.npz'
        snapshots = [s['state'] for s in samples]
        write_samples(states, snapshots)
        tracks = write_base_tracks(directory, states.stem, snapshots)
        samples = dict(file=states.name, sha256=hashlib.sha256(states.read_bytes()).hexdigest(), t_s=[s['t_s'] for s in samples])
        report = dict(schema='ars.replay.v2', recording=self.recording, mapping=self.mapping, terminal_hold_s=period,
                      clock_assumption=assumption, initial_joint_error_rad=initial_error, clipped_commands=clipped,
                      bindings=binding_info, base=base, **(dict(base_tracks=tracks) if tracks else {}), samples=samples, receipts=receipts,
                      contacts=dict(contacts, read_s=round(contacts['read_s'], 3),
                                    sampled=sum(r is not None for r in contact_records), pairs=contact_pairs(contact_records)),
                      alignment_error_max_s=max((abs(r['alignment_error_s']) for r in receipts), default=0.),
                      goal_results=episode.goal_evaluation)
        path = directory/f'episode-{episode.id}-replay.json'
        path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        outcome_path = directory/f'episode-{episode.id}-outcome.json'
        return dict(outcome=json.loads(outcome_path.read_text(encoding="utf-8")), outcome_path=str(outcome_path),
                    task_path=str(directory/f'episode-{episode.id}-task.json'), run_dir=str(directory),
                    replay_path=str(path), **(dict(base_tracks=tracks) if tracks else {}), goal_results=report['goal_results'], clipped_commands=clipped)


def contact_pairs(records):
    """Per body pair over the read samples: [body_a, body_b, samples in contact, max |normal force| N]."""
    pairs = {}
    for record in records:
        for a, b, _, force in (record or {}).get('pairs', ()):
            count, peak = pairs.get((a, b), (0, 0.))
            pairs[a, b] = count+1, max(peak, force)
    return [[a, b, count, peak] for (a, b), (count, peak) in sorted(pairs.items())]


def replay_samples(replay_path):
    """Read inline v1 samples or the referenced v2 samples file."""
    replay_path = Path(replay_path)
    ref = json.loads(replay_path.read_text(encoding="utf-8"))['samples']
    if isinstance(ref, list):return ref
    path = replay_path.parent/ref['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:raise ValueError('replay samples changed')
    return [dict(t_s=t, state=state) for t, state in zip(ref['t_s'], read_samples(path), strict=True)]


SOFT_COLOR = (.8, .75, .55)


def comparisons(bridge, recording, cameras_path, scene, replay_path, *, ports, source_root=None):
    """Render the published geometry at saved body poses, including the terminal sample."""
    import base64
    import zlib
    import numpy as np
    from PIL import Image
    from ars.base.contracts.world_frame import compose_pose
    from ..scene_tools.compare import compare_masks
    from ..scene_tools.lib import load_cameras, sha256_file, quat_matrix_xyzw
    from ..scene_tools.rendering.raycast import Caster, cast_view
    from ..scene_tools.rendering.shots import workbench

    replay_path, scene = Path(replay_path), Path(scene)
    samples = replay_samples(replay_path)
    cameras = load_cameras(cameras_path)
    source_root = Path(source_root) if source_root is not None else Path(cameras_path).parent
    available = [c for c in cameras.values() if str(c.extra['camera']) == str(recording['principal_camera'])]
    wanted = np.linspace(samples[0]['t_s'], samples[-1]['t_s'], 9)
    chosen = {min(available, key=lambda c: abs(c.extra['t_s']-t)).frame_id for t in wanted}
    evidence_path = scene/'evidence/video.json'
    evidence = json.loads(evidence_path.read_text(encoding="utf-8")) if evidence_path.exists() else {}
    masks = evidence.get('comparisons', [])
    chosen.update(r['frame'] for r in masks if r['frame'] in cameras and str(cameras[r['frame']].extra['camera']) == str(recording['principal_camera']))
    # Preserve the calibration bytes and the relative frame paths they authenticate.
    from ars.base.contracts.scene.repo import REPLAY_CAMERAS
    camera_file = scene/REPLAY_CAMERAS
    inputs = camera_file.parent
    def save(source, target):
        if not target.resolve().is_relative_to(scene.resolve()):
            raise ValueError(f'external replay evidence path: {target}')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    save(cameras_path, camera_file)
    for name in {camera.file for camera in cameras.values()}:
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'external replay camera frame: {name}')
        save(source_root/relative, inputs/relative)
    records = list(bridge.records(bridge.startup.manifest))
    shapes = [r['value'] for r in records if r.get('section') == 'shapes' and r['value']['visual']]
    assets = {r['key']: r['value'] for r in records if r.get('section') == 'assets'}
    soft = [r['value'] for r in records if r.get('section') == 'deformables']
    names = list(dict.fromkeys([s['entity_id'] for s in shapes] + [d['entity_id'] for d in soft]))
    geometry = []
    def array(meta, dtype):
        raw = (ports.resource_path(bridge.startup.context.cache, meta['resource_id']).read_bytes()
               if 'resource_id' in meta else zlib.decompress(base64.b64decode(meta['data'])))
        if hashlib.sha256(raw).hexdigest() != meta['sha256']:raise ValueError('visual resource changed')
        return np.frombuffer(raw, dtype=dtype)
    for shape in shapes:
        if 'asset_id' in shape:
            asset = assets[shape['asset_id']]
            vertices = array(asset['vertices'], '<f4').reshape(-1, 3)
            if shape['type'] in ('MESH', 'CONVEX_MESH'):vertices = vertices * shape['scale']
            faces = array(asset['indices'], '<u4').reshape(-1, 3)
        else:
            vertices, faces = ports.tessellate(shape['type'], shape['scale'])
        geometry.append((shape, vertices, faces))
    surfaces = [(d, array(d['triangles'], '<u4').reshape(-1, 3)) for d in soft]
    folder = replay_path.parent/(replay_path.stem+'-comparisons')
    folder.mkdir()
    rows, compared = [], []
    for frame in sorted(chosen, key=lambda f: cameras[f].extra['t_s']):
        camera = cameras[frame]
        sample = min(samples, key=lambda s: abs(s['t_s']-camera.extra['t_s']))
        state = sample['state']
        vertices, faces, labels, colors = [], [], [], []
        offset = 0
        for shape, local, triangles in geometry:
            body = shape['body_index']
            pose = compose_pose(state['body_q'][body], shape['local_pose']) if body >= 0 else shape['local_pose']
            vertices.append(local @ quat_matrix_xyzw(pose[3:]).T + pose[:3])
            faces.append(triangles + offset)
            labels.extend([len(colors)] * len(triangles))
            colors.append(shape['color'])
            offset += len(local)
        for deformable, triangles in surfaces:
            vertices.append(np.asarray(state['particle_q'])[deformable['start']:deformable['end']])
            faces.append(triangles + offset)
            labels.extend([len(colors)] * len(triangles))
            colors.append(SOFT_COLOR)
            offset += len(vertices[-1])
        view = dict(width=camera.width, height=camera.height, K=camera.K, c2w=camera.c2w)
        depth, ids, normals, directions = cast_view(Caster(np.concatenate(vertices), np.concatenate(faces), labels), view)
        rgb = workbench(depth, ids, normals, directions, np.asarray(colors))
        label_map = np.asarray([names.index(s['entity_id']) for s in shapes] + [names.index(d['entity_id']) for d in soft] + [-1])
        seg = label_map[ids]
        image_path, seg_path = folder/f'{frame}.png', folder/f'{frame}.npz'
        Image.fromarray(rgb).save(image_path)
        np.savez_compressed(seg_path, seg=seg)
        source = source_root/camera.file
        with Image.open(source) as image:
            Image.fromarray(np.concatenate([np.asarray(image.convert('RGB')), rgb], axis=1)).save(folder/f'{frame}-beside.png')
        row = dict(frame=frame, source=str(source), render=str(image_path), beside=str(folder/f'{frame}-beside.png'),
                   t_s=camera.extra['t_s'], sim_t_s=sample['t_s'], alignment_error_s=sample['t_s']-camera.extra['t_s'],
                   state=state, objects=[])
        for mask in (m for m in masks if m['frame'] == frame):
            label = names.index(mask['object'])
            with Image.open(scene/mask['mask']['path']) as image:
                reference = np.asarray(image.convert('L')) > 0
            metric = compare_masks(reference, seg == label)
            row['objects'].append(dict(object=mask['object'], **metric))
            seg_sha = sha256_file(seg_path)
            saved = inputs/f'{seg_sha}.npz'
            save(seg_path, saved)
            compared.append(dict(mask, segmentation=dict(path=saved.relative_to(scene).as_posix(), sha256=seg_sha), label=label,
                camera_sha256=sha256_file(cameras_path), scene_sha256=sha256_file(scene/'scene.json'), state=state))
        rows.append(row)
    evidence['cameras'] = dict(path=camera_file.relative_to(scene).as_posix(), sha256=sha256_file(cameras_path))
    existing = {f['frame']: f for f in evidence.get('frames', [])}
    evidence['frames'] = [dict(existing.get(f, {}), frame=f, sha256=sha256_file(source_root/cameras[f].file),
        t_s=cameras[f].extra['t_s'], usage=existing.get(f, {}).get('usage', 'fitting'),
        visible=existing.get(f, {}).get('visible', [m['object'] for m in masks if m['frame'] == f]),
        excluded=existing.get(f, {}).get('excluded', {})) for f in sorted(chosen)]
    evidence['comparisons'] = compared
    evidence_path.parent.mkdir(exist_ok=True)
    evidence_path.write_text(json.dumps(evidence, indent=2)+'\n', encoding='utf-8')
    path = folder/'comparisons.json'
    path.write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    return str(path)
