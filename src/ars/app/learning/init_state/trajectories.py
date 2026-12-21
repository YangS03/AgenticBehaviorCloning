"""Load expert states and export existing recordings; no episode driver or recorder."""
import hashlib
import io
import json
from pathlib import Path

from ars.base.contracts.recording.trajectory import SCHEMA, trajectory_id, validate_trajectory
from ars.base.records.samples import read_samples, write_samples


def outcome(path):
    """Recorded F1 Outcome, inline for trajectories or beside a legacy replay."""
    path = Path(path)
    header = json.loads(path.read_bytes())
    if 'outcome' in header:
        return header['outcome']
    if path.name.endswith('-replay.json'):
        target = path.with_name(path.name.replace('-replay.json', '-outcome.json'))
    else:
        candidates = list(path.parent.glob('episode-*-outcome.json'))
        if len(candidates) != 1:
            raise ValueError('replay needs one adjacent F1 Outcome, or an inline outcome')
        target = candidates[0]
    return json.loads(target.read_bytes())


def load(path, labels=None):
    """Return ([{t_s, state}], header SHA-256); labels optionally bind the scene's body order."""
    path = Path(path)
    data = path.read_bytes()
    header = json.loads(data)
    schema = header['schema']
    if schema == 'ars.replay.v1':
        samples = header['samples']
    elif schema in ('ars.replay.v2', SCHEMA):
        ref = header['samples']
        payload = (path.parent / ref['file']).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != ref['sha256']:
            raise ValueError('trajectory/replay samples hash mismatch')
        states = read_samples(io.BytesIO(payload))
        if schema == SCHEMA:
            validate_trajectory(header, states, digest)
        times = header['t_s'] if schema == SCHEMA else ref['t_s']
        samples = [dict(t_s=t, state=s) for t, s in zip(times, states, strict=True)]
    else:
        raise ValueError('expected ars.trajectory.v1 or ars.replay.v1/v2')
    names = samples[0]['state']['body_names'] if labels is None else labels
    if any(s['state']['body_names'] != names for s in samples):
        raise ValueError('trajectory/replay bodies differ from the scene')
    return samples, hashlib.sha256(data).hexdigest()


def write(out, states, metadata):
    """Export published states plus provenance as a canonical trajectory."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    states = [{k: v for k, v in s.items() if k != 'usage'} for s in states]
    path = out / 'samples.npz'
    write_samples(path, states)
    times = [s['time_s'] - states[0]['time_s'] for s in states]
    header = dict(metadata, schema=SCHEMA, count=len(states), t_s=times,
                  max_gap_s=max((b - a for a, b in zip(times, times[1:])), default=0.),
                  samples=dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    header['trajectory_id'] = trajectory_id(header)
    validate_trajectory(header, states, header['samples']['sha256'])
    target = out / 'trajectory.json'
    target.write_text(json.dumps(header, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    return str(target)


def export(path, out, *, metadata=None):
    """Export a replay, recorded run directory or trajectories already present in an execution pack."""
    path, out = Path(path), Path(out)
    if path.suffix == '.arsexec':
        from ars.base.project.store import PackReader
        results = []
        with PackReader(path) as reader:
            head = reader.head()
            manifest = json.loads(b''.join(reader.read_file(head, 'identity/manifest.json')))
            for i, episode in enumerate(manifest['episodes']):
                if 'trajectory' not in episode:
                    continue
                name = episode['trajectory']
                header = json.loads(b''.join(reader.read_file(head, name)))
                payload = b''.join(reader.read_file(head, (Path(name).parent / header['samples']['file']).as_posix()))
                states = read_samples(io.BytesIO(payload))
                validate_trajectory(header, states, hashlib.sha256(payload).hexdigest())
                results.append(write(out / str(i), states, header))
        if not results:
            raise ValueError('execution pack contains no trajectories; legacy pack_exec did not pack samples')
        return results
    if path.is_dir():
        canonical = sorted(path.glob('*trajectory.json'))
        replays = sorted(path.glob('*-replay.json'))
        if canonical or replays:
            return [p for i, source in enumerate(canonical or replays)
                    for p in export(source, out / str(i), metadata=metadata)]
        sources = sorted(path.glob('episode-*-samples.npz'))
        if not sources:
            raise ValueError('run directory contains no recorded samples')
        return [_export_episode(source, out / str(i), metadata=metadata) for i, source in enumerate(sources)]
    header = json.loads(path.read_bytes())
    if header['schema'] == SCHEMA:
        samples, _ = load(path)
        return [write(out, [s['state'] for s in samples], header)]
    return [_export_episode(path, out, metadata=metadata)]


def _export_episode(path, out, *, metadata):
    replay = path.suffix == '.json'
    if replay:
        samples, _ = load(path)
        states = [s['state'] for s in samples]
        report = json.loads(path.read_bytes())
        result = outcome(path)
    else:
        states = read_samples(path)
        report = {}
        result = json.loads(path.with_name(path.name.replace('-samples.npz', '-outcome.json')).read_bytes())
    episode_id = result['episode_id']
    task_path = path.parent / f'episode-{episode_id}-task.json'
    task = json.loads(task_path.read_bytes())
    first, last = states[0], states[-1]
    header = dict(scene_file_id=task.get('scene_file_id'), scene_sha256=task['scene_sha256'],
                  task_sha256=hashlib.sha256(task_path.read_bytes()).hexdigest(), plan_id=task.get('plan_id'),
                  code_commit=None,
                  source=dict(kind='replay' if replay else 'agent', tier=None, role=None,
                              usage=result['usage'], episode_id=episode_id),
                  control_dt_s=(last['time_s'] - first['time_s']) / (last['step'] - first['step']))
    run = path.parent / 'run.json'
    if run.is_file():
        header['code_commit'] = json.loads(run.read_bytes()).get('candidate_commit')
    header.update(metadata or {})
    if header['scene_file_id'] is None or header['code_commit'] is None:
        raise ValueError('legacy export needs scene_file_id and code_commit in --metadata when absent from task/run')
    header['outcome'] = dict(state=result['state'], reason=result['reason'],
                             step=result['coord']['step'], goal_results=result.get('goal_results', report.get('goal_results')))
    return write(out, states, header)


def stride_frames(times, stride_s):
    """Indices of the recorded frames nearest to 0, stride_s, 2 stride_s, ... up to the last time (each once)."""
    import numpy as np
    targets = np.arange(0., times[-1] + 1e-9, stride_s)
    return sorted({int(i) for i in np.abs(times[None, :] - targets[:, None]).argmin(1)})


class ResetSources:
    """Dense trajectory time: one quota per recorded frame at `stride_s` along each trajectory (no bins), one row each;
    cache the held objects (held_frames) and support facts once per selected frame. params.events adds every recorded
    frame inside the trajectory's critical windows (events.py) at events.stride_s; params.perturb adds one recovery row per rung at every frame
    at perturb.stride_s (perturbations.py)."""
    def __init__(self, builder, params, count, attempts, directory):
        import numpy as np
        from ars.base.contracts.learning.reset_set import state_row
        if count is not None:
            raise ValueError('trajectory rows: one per frame at stride_s, no count')
        if not params['stride_s'] > 0:
            raise ValueError('trajectory stride_s must be positive')
        self.builder, self.params, self.attempts = builder, params, attempts
        self.trajectories = []
        for name in params['trajectories']:
            path = Path(directory) / name
            result = outcome(path)
            if params['require_success'] and result['state'] != 'succeeded':
                continue
            samples, digest = load(path, builder.labels)
            header = json.loads(path.read_bytes())
            if result['state'] == 'succeeded' and result.get('step') is not None:
                # Rows cover the way to the Goal only (tau = 1 at the success step). A recording that runs on after
                # success holds the Goal there, so every unperturbed sample is rejected as goal_satisfied and only
                # perturbations that broke the Goal (sgs-nut: a nut jammed cocked on its thread) would fill that time.
                samples = [s for s in samples if s['state']['step'] <= result['step']]
            times = np.array([s['t_s'] for s in samples], float)
            times -= times[0]
            if times[-1] <= 0 or np.any(np.diff(times) <= 0):
                raise ValueError('reset trajectory needs increasing times and positive duration')
            frames = set(stride_frames(times, params['stride_s']))
            if params.get('events'):
                frames |= set(event_frames(builder, samples, times, params['events']['stride_s']))
            perturbed = set(stride_frames(times, params['perturb']['stride_s'])) if params.get('perturb') else set()
            holding = held_frames(builder, samples, times, sorted(frames), digest, params.get('perturb'))
            facts = {}
            for i in sorted(frames):
                row = np.asarray(state_row(samples[i]['state'], builder.layout), np.float32)
                builder.source(row)
                held = holding[i]
                facts[i] = dict(held=held, free=[b for b in builder.objects if b not in held],
                                poses=builder.source_poses, supports=builder.allowed_supports, tcp=builder.tcp_pose()[:3])
            if params.get('perturb'):
                add_units(builder, facts, times, params['perturb'])
            self.trajectories.append(dict(samples=samples, times=times, facts=facts, perturbed=perturbed,
                                         trajectory_id=header.get('trajectory_id', digest), trajectory_sha256=digest))
        if not self.trajectories:
            raise ValueError('no eligible expert trajectories')

    def quotas(self):
        """[(key, target, attempt budget)] in build order: (trajectory j, frame i) in trajectory then time order, one
        row each; with params.perturb also (j, i, rung) for every rung > 0 after each frame at perturb.stride_s, with
        at most perturb.attempts attempts."""
        perturb = self.params.get('perturb') or dict(eps=[], attempts=0)
        rungs, attempts = len(perturb['eps']), min(self.attempts, perturb['attempts'])
        return [quota for j, t in enumerate(self.trajectories) for i in t['facts']
                for quota in [((j, i), 1, self.attempts),
                              *(((j, i, r), 1, attempts) for r in range(1, rungs + 1) if i in t['perturbed'])]]

    def sample(self, key, attempt):
        """(sample index, source) of build-wide attempt number `attempt` in quota `key` = (trajectory, frame): seeded
        by [seed, 99, trajectory, frame, attempt]; also points the builder at the sample's support facts."""
        import numpy as np
        j, i, rung = (*key, 0)[:3]
        trajectory = self.trajectories[j]
        times = trajectory['times']
        seed = [self.builder.seed, 99, j, i, attempt, *([rung] if rung else [])]
        rng = np.random.default_rng(seed)
        facts = trajectory['facts'][i]
        self.builder.source_poses = facts['poses']
        self.builder.allowed_supports = facts['supports']
        recovery = {}
        if rung:
            from ars.app.learning.init_state import perturbations
            perturb = self.params['perturb']
            spaces = perturbations.spaces_at(perturb, facts)
            recovery = dict(rung=rung, size=perturb['eps'][rung - 1], space=spaces[int(rng.integers(len(spaces)))],
                            free=facts['free'], unit_tcp_m=facts['unit_tcp_m'], unit_object_m=facts['unit_object_m'])
        return i, dict(trajectory['samples'][i], held=facts['held'], quota=key, seed=seed, rng=rng, **recovery,
                       provenance=dict(trajectory_id=trajectory['trajectory_id'],
                                       trajectory_sha256=trajectory['trajectory_sha256'],
                                       t_s=float(times[i]), tau=float(times[i] / times[-1]),
                                       **({'rung': rung} if self.params.get('perturb') else {})))


def event_frames(builder, samples, times, stride_s):
    """Recorded frame indices inside the critical windows of a trajectory (events.py): finger bodies of the TCP's
    gripper (aperture and centre; the TCP and no aperture for an end effector without two fingers) and the task
    objects, from the recorded poses."""
    import numpy as np
    from ars.app.learning.init_state import events
    body_q = np.array([np.asarray(s['state']['body_q'], float) for s in samples])
    poses = body_q[:, :, :3]
    fingers = [f['body_index'] for f in (builder.tcp.get('gripper') or {}).get('fingers', [])]
    if len(fingers) < 2:
        aperture, centre = None, tcp_poses(builder, body_q)[:, :3]
    else:
        points = poses[:, fingers]
        aperture = np.linalg.norm(points[:, :, None] - points[:, None], axis=-1).max(axis=(1, 2))
        centre = points.mean(axis=1)
    found = events.windows(times, aperture, centre, poses[:, builder.objects])
    return [k for k in stride_frames(times, stride_s) if any(a <= times[k] <= b for a, b in found)]


def tcp_poses(builder, body_q):
    """TCP poses (n, 7) of recorded body poses (n, bodies, 7)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    body = np.asarray(body_q, float)[:, builder.tcp['body_index']]
    local = np.asarray(builder.tcp['local_pose'], float)
    rotation = Rotation.from_quat(body[:, 3:7])
    return np.concatenate([body[:, :3] + rotation.apply(local[:3]),
                           (rotation * Rotation.from_quat(local[3:7])).as_quat()], axis=1)


def held_frames(builder, samples, times, frames, key, params=None):
    """{frame: [held task objects]} at the recorded `frames`, whatever the end effector: where an object or the TCP
    moves, the object is held when it moves with the TCP (events.follows on its centre of mass); where neither moves,
    the hold check decides (perturbations.static_held with params tcp_floor_m and hold_s, default
    perturbations.DEFAULTS, on builder.hold_rows when the build has MJWarp worlds). Static results are cached in
    builder.source_held under (key, frame), which the build hands to its workers so that every process has the same
    facts."""
    import numpy as np
    from ars.base.contracts.learning.reset_set import state_row
    from scipy.spatial.transform import Rotation
    from ars.app.learning.init_state import events, perturbations
    params = params or perturbations.DEFAULTS
    body_q = np.array([np.asarray(s['state']['body_q'], float) for s in samples])
    tcp = tcp_poses(builder, body_q)
    flags = {}
    for b in builder.objects:
        com = body_q[:, b, :3] + Rotation.from_quat(body_q[:, b, 3:7]).apply(builder.free[b]['com'])
        flags[b] = events.follows(times, tcp, com)
    out = {i: [b for b in builder.objects if flags[b][1][i]] for i in frames}
    static = [i for i in frames if not all(flags[b][0][i] for b in builder.objects)]
    missing = [i for i in static if (key, i) not in builder.source_held]
    if missing:
        rows = [np.asarray(state_row(samples[i]['state'], builder.layout), np.float32) for i in missing]
        for i, held in zip(missing, perturbations.static_held(builder, rows, builder.objects, params, builder.hold_rows)):
            builder.source_held[(key, i)] = held
    for i in static:
        out[i] = [b for b in builder.objects if (flags[b][1][i] if flags[b][0][i] else b in builder.source_held[(key, i)])]
    return out


def add_units(builder, facts, times, perturb):
    """Recovery-row units of every selected frame (perturbations.units) into its facts."""
    import numpy as np
    from ars.app.learning.init_state import perturbations
    frames = sorted(facts)
    radius = max(perturbations.hull_radius(builder, b) for b in builder.objects)
    tcp, objects = perturbations.units(
        times[frames], [facts[i]['tcp'] for i in frames],
        [[facts[i]['poses'][b][:3] for b in builder.objects] for i in frames],
        perturb['horizon_s'], perturb['tcp_floor_m'], perturb['object_floor'] * radius)
    for i, unit_tcp, unit_object in zip(frames, tcp, objects):
        facts[i].update(unit_tcp_m=float(unit_tcp), unit_object_m=float(unit_object))


def grasp_onsets(held, subjects):
    """(frame, body) of the first frame of each continuous held episode; held: [(frame, [held bodies])] in time order."""
    previous, moments = set(), []
    for i, bodies in held:
        current = set(bodies) & set(subjects)
        moments.extend((i, body) for body in sorted(current - previous))
        previous = current
    return moments


def finger_aperture(builder, q):
    """Widest distance between the gripper's finger points with joint coordinates q."""
    import numpy as np
    from ars.app.learning.init_state.reset_sets import _pose
    builder.write(q, builder.base['ctrl'])
    poses = builder.body_q()
    points = [_pose(poses[f['body_index']])[1].apply(f['point']) + poses[f['body_index']][:3]
              for f in builder.tcp['gripper']['fingers']]
    return max(np.linalg.norm(a - b) for a in points for b in points)


def widened_fingers(builder, joint_q, coordinates, open_q, margin):
    """Finger coordinates on the line from the recorded ones towards the open end whose aperture is the recorded one
    plus margin per side (the open end when that is narrower)."""
    import numpy as np
    q = np.asarray(joint_q, float).copy()
    closed = q[coordinates].copy()

    def aperture(s):
        q[coordinates] = closed + s * (open_q - closed)
        return finger_aperture(builder, q)
    target, low, high = aperture(0.) + 2 * margin, 0., 1.
    for _ in range(20):
        middle = (low + high) / 2
        low, high = (middle, high) if aperture(middle) < target else (low, middle)
    return dict(zip(coordinates, (closed + high * (open_q - closed)).tolist()))


class GraspSources:
    """Grasp onsets (the first frame of each held episode, held_frames) and their latest supported trajectory poses;
    no grasp library. Finger coordinates are widened by finger_margin_m only for a TCP with finger facts."""
    def __init__(self, builder, params, count, attempts, directory):
        import numpy as np
        from ars.base.contracts.learning.reset_set import state_row
        from ars.app.learning.init_state import events
        from ars.app.learning.init_state.reset_sets import _pose
        self.builder, self.count, self.attempts = builder, count, attempts
        self.moments = []
        finger_q = sorted(set(builder.binding.coordinates.values()) - set(builder.arm_q))
        builder.e.reset()
        builder.e.robots.set_actuator_controls(builder.tcp['instance'], builder.open)
        builder.e.step(100)
        open_q = np.asarray(builder.e.snapshot()['joint_q'], float)[finger_q]
        for name in params['trajectories']:
            path = Path(directory) / name
            if params['require_success'] and outcome(path)['state'] != 'succeeded':
                continue
            samples, digest = load(path, builder.labels)
            header = json.loads(path.read_bytes())
            states, rests = [], []
            supported = {}
            for sample in samples:
                row = np.asarray(state_row(sample['state'], builder.layout), np.float32)
                builder.source(row)
                contacts = builder.contacts()
                for body in builder.objects:
                    if any(builder.supports(c, body) for c in contacts):
                        supported[body] = (builder.source_poses[body].copy(), builder.allowed_supports[body])
                rests.append(dict(supported))
                cols = builder.columns(row)
                builder.write(cols['joint_q'], cols['ctrl'])
                states.append((sample['state'], builder.tcp_pose()))
            # held objects every events.STRIDE_S (20 Hz): a grasp starts at the first frame of a held episode
            times = np.array([s['t_s'] for s in samples], float)
            frames = stride_frames(times - times[0], events.STRIDE_S)
            held = held_frames(builder, samples, times, frames, digest)
            for i, body in grasp_onsets([(k, held[k]) for k in frames], builder.objects):
                rest = rests[i]
                if any(b not in rest for b in builder.objects):
                    continue
                state, tcp = states[i]
                position, rotation = _pose(state['body_q'][body])
                tcp_position, tcp_rotation = _pose(tcp)
                poses = np.asarray(state['body_q'], float)
                for b in builder.objects:
                    poses[b] = rest[b][0]
                self.moments.append(dict(state=state, body=body, rest_poses=poses,
                    supports={b: rest[b][1] for b in builder.objects},
                    tcp_relative=[*rotation.inv().apply(tcp_position - position),
                                  *(rotation.inv() * tcp_rotation).as_quat()],
                    finger_q={c: state['joint_q'][c] for c in finger_q},
                    fully_open_q=dict(zip(finger_q, open_q)),
                    finger_open_q=(widened_fingers(builder, state['joint_q'], finger_q, open_q, params['finger_margin_m'])
                                   if builder.tcp.get('gripper') else {c: state['joint_q'][c] for c in finger_q}),
                    sample=i, t_s=samples[i]['t_s'],
                    provenance=dict(source='trajectory_grasp', trajectory_id=header.get('trajectory_id', digest),
                                    trajectory_sha256=digest, grasp_t_s=samples[i]['t_s'])))
        if not self.moments:
            raise ValueError('no held trajectory grasp with a preceding supported pose')

    def quotas(self):
        return [(None, self.count, self.count * self.attempts)]

    def sample(self, key, attempt):
        import numpy as np
        seed = [self.builder.seed, 100, attempt]
        rng = np.random.default_rng(seed)
        moment = self.moments[int(rng.integers(len(self.moments)))]
        self.builder.source_poses = moment['rest_poses']
        self.builder.allowed_supports = moment['supports']
        return moment['sample'], dict(moment, seed=seed, rng=rng)
