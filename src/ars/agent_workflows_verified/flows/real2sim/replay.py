"""The real2sim replay trials (video-replay, video-replay-compose): the driver replays the recording on the agent's
scene, compares it with the recorded video and hands each replay to the agent for review, until a reviewed replay
succeeds. The recording, its cameras and the replay records stay frozen."""
import asyncio
import json
from pathlib import Path

from ars.base.contracts.scene.repo import REPLAY_CAMERAS
from ars.agent_workflows_verified.driver import segment as segments
from ars.agent_workflows_verified.driver.editor import agent_turn, flush_edits, reload, repair_task
from ars.agent_workflows_verified.driver.seal import start_final_video
from ars.agent_workflows_verified.driver.stage import BlockedHandoff, BudgetLimit, digest, read, verify_records, write
from ars.agent_workflows_verified.driver.trial import (DIAGNOSTICS, PLATEAU, diagnose, health_diagnostic, log_trial,
                                                       plateau_add, task, trial_plateau, trial_start)

FROZEN_REPLAY = 'Preserve evidence/video.json, its referenced masks and the replay comparisons. '
# video-replay-compose: what keeps the driver from replaying on the agent's robot, before the first replay.
COMPOSED_REPLAY = ('The driver cannot replay the recording on your robot: {problem}. Fix the replay mapping in task.json '
                   'or your robots (ars_scene_set_robots: pack, base_pose, initial_joints) and end your turn; the driver '
                   'checks again before the replay. The robot, its base, its initial joints and the mapping are fixed once '
                   'the first replay runs.')


def replay_records(scene, trial):
    video = scene/'evidence/video.json'
    report = Path(trial['replay_path'])
    files = {video, report.parent/read(report)['samples']['file']}
    files.update(Path(trial[k]) for k in ('task_path', 'outcome_path', 'replay_path', 'comparisons_path'))
    for record in (trial, trial.get('outcome', {})):
        files.update(Path(track['path']) for track in record.get('base_tracks', []))
    if 'diagnostics' in trial:files.add(Path(trial['diagnostics']['path']))
    folder = Path(trial['comparisons_path']).parent
    files.update(p for p in folder.rglob('*') if p.is_file())
    files.update(scene/r['mask']['path'] for r in read(video).get('comparisons', []))
    files.update(p for p in (scene/REPLAY_CAMERAS).parent.rglob('*') if p.is_file())
    return folder, {p: digest(p) for p in files}



def replay_guard(workspace, scene, inputs):
    """The seal loop's guard of a replay (until_sealable frozen): the agent's turn keeps the replay records, the
    scene robots and cameras, the inputs and task.json as they were."""
    def frozen(raw, trial):
        immutable = replay_records(scene, trial)
        fixed_scene = {k: read(scene/'scene.json').get(k) for k in ('robots', 'camera_rig')}

        def check():
            verify_records(*immutable)
            if {k: read(scene/'scene.json').get(k) for k in fixed_scene} != fixed_scene:
                raise RuntimeError('replay robot or cameras changed')
            if any(digest(p) != sha for p, sha in inputs.items()):raise RuntimeError('replay inputs changed')
            if read(workspace/'task.json') != raw:raise RuntimeError('replay task or actions changed')
        return ' '+FROZEN_REPLAY, check
    return frozen


def replay_success(workspace):
    """(number, stage.success, accepted) of the last trial of a replay recon workspace, from the record
    replay_trials wrote (with the physical identity the replay ran on) and the agent's review after it, for
    Pipeline.reseal. The last trial must be a reviewed success."""
    trials = segments.trial_records(workspace)
    if not trials:raise RuntimeError('the recon workspace has no trial')
    record, number = read(trials[-1]), int(trials[-1].stem.split('-')[1])
    if record['outcome']['state'] != 'succeeded' or not (Path(workspace)/f'replay-{number:04d}-review.json').is_file():
        raise RuntimeError(f'the last trial ({trials[-1].name}) is no reviewed success')
    if 'physical_identity' not in record:raise RuntimeError(f'{trials[-1].name} records no physical identity')
    trial = {key: value for key, value in record.items() if key not in ('physical_identity', 'trial_commit')}
    return number, dict(raw=read(Path(workspace)/'task.json'), trial=trial, identity=record['physical_identity'],
                        **({'commit': record['trial_commit']} if record.get('trial_commit') else {})), {}


async def replay_trials(run, stage, editor, session, workspace, scene, inputs):
    from ars.agent_workflows_verified.driver.replay import ReplayRunner, clock, comparisons, mapping_problem, replay_samples
    from ars.agent_workflows_verified.scene_tools.lib import cameras_uncalibrated, load_cameras
    raw = read(workspace/'task.json')
    if any(digest(p) != sha for p, sha in inputs.items()):raise RuntimeError('replay inputs changed')
    recording = read(run.inputs/'recording.json')
    videos = sorted((p for p in run.inputs.rglob('*') if p.suffix.lower() in {'.mp4', '.mov', '.mkv'}),
                    key=lambda p: (str(recording['principal_camera']) not in p.stem, str(p)))
    fixed_scene = {k: read(scene/'scene.json').get(k) for k in ('robots', 'camera_rig')}
    # video-replay-compose: until the first replay the agent may still change its robot and the mapping
    composing = run.profile['id'] == 'video-replay-compose' and not segments.trial_records(workspace)
    robots = [] if run.profile['id'] == 'video-replay-compose' else read(workspace/'robot_spec.json')['robots']

    async def check_mapping(raw):
        if run.profile['id'] == 'video-replay-compose':
            composed, rows = await composed_replay(run, stage, editor, session, workspace, scene, recording)
            robots[:] = rows
            return composed
        idle = 0
        while problem := mapping_problem(raw['replay'], recording, robots):
            idle = await repair_task(stage, editor, session, workspace, idle,
                'The replay mapping in task.json does not fit the recording', problem)
            raw = read(workspace/'task.json')
        return raw
    raw = await check_mapping(raw)
    if composing:fixed_scene = {k: read(scene/'scene.json').get(k) for k in fixed_scene}
    task_idle = 0
    cameras_path = run.inputs/'cameras.json'
    source_cameras = read(cameras_path)
    inferred = cameras_uncalibrated(source_cameras)
    if inferred:
        cameras_path = workspace/'cameras.inferred.json'
        try:
            cameras = load_cameras(cameras_path)
            camera_data = read(cameras_path)
            source_frames = {f['frame_id']: f for f in source_cameras['frames']}
            if cameras.keys() != source_frames.keys():
                raise ValueError('frame ids differ from input cameras')
            for fid, camera in cameras.items():
                source = source_frames[fid]
                if (camera.file, camera.width, camera.height, camera.extra['t_s']) != (
                        source['file'], source['width'], source['height'], source['t_s']):
                    raise ValueError(f'frame {fid} file, dimensions or t_s differ from input cameras')
                if camera.extra.get('status') != 'inferred' or camera.extra.get('extrinsics_verified') is not False:
                    raise ValueError(f'frame {fid} must be inferred with extrinsics_verified false')
            if not camera_data.get('method') or not camera_data.get('provenance'):
                raise ValueError('method and provenance are required')
        except (OSError, ValueError, KeyError, TypeError) as error:
            stage.reason = f'replay requires valid inferred cameras at {cameras_path}: {error}'
            stage.blocked = dict(status='blocked', reason=stage.reason)
            raise BlockedHandoff(stage.blocked) from error
        inputs.setdefault(cameras_path, digest(cameras_path))
    attempt = len(segments.trial_records(workspace))
    plateau = trial_plateau(run, scene, workspace)
    checked = {}  # physical identity -> commit of its full trial-start check run
    while True:
        stage.check()
        loaded, task_idle = await flush_edits(stage, editor, session, task_idle)
        if not loaded:
            continue
        if composing:  # a refused start may have changed the robot or the mapping: check them again
            raw = await check_mapping(raw)
            fixed_scene = {k: read(scene/'scene.json').get(k) for k in fixed_scene}
        if {k: read(scene/'scene.json').get(k) for k in fixed_scene} != fixed_scene:
            raise RuntimeError('replay robot or cameras changed')
        if any(digest(p) != sha for p, sha in inputs.items()):raise RuntimeError('replay inputs changed')
        if read(workspace/'task.json') != raw:raise RuntimeError('replay task or actions changed')
        repo = run.ports.SceneRepo.open(scene/'scene.json')
        trial_commit = repo.head()
        identity = run.ports.evidence_identity(repo, trial_commit, workspace/f'identity-{attempt:04d}', live_sources=True)
        rows, _ = await trial_start(run, stage, scene, trial_commit, identity, checked)
        editor.lease_ready.clear()
        await reload(run, stage, editor, 'replay-')
        await editor.ready()
        # The recorded actions fix the replay length; the episode ends as budget at >= max_steps, so keep one step spare.
        times, period, _ = clock(recording, videos[0] if videos else None)
        needed = round((times[-1] + period - times[0]) / editor.service.tools.bridge.manifest()['control_dt_s']) + 1
        trial_task = task(run, {**raw, 'max_steps': max(raw['max_steps'], needed)},
                               scene/'scene.json', recon_tokens=stage.caps['tokens']-stage.usage()['tokens'])
        trial_task['roles'] = [dict(role='recon', tier=1)]
        runner = ReplayRunner(editor.startup.episode, editor.service.tools.bridge, recording, raw['replay'],
                              robots=robots, worker_command=run.ports.worker_command,
                              video=videos[0] if videos else None, check=stage.check)
        try:
            trial = await runner.run(trial_task, session=session)
            composing = False
        except run.ports.TaskError as error:  # load_task at the episode start: the agent's task.json
            task_idle = await repair_task(stage, editor, session, workspace, task_idle,
                'The replay did not start because task.json does not load as the episode task', str(error))
            raw = await check_mapping(read(workspace/'task.json'))
            continue
        report = read(trial['replay_path'])
        samples = replay_samples(trial['replay_path'])
        report['health'] = trial['health'] = run.ports.grade_records([s['state'] for s in samples])
        write(trial['replay_path'], report)
        health_diagnostic(run, stage, trial)
        if rows:
            trial['trial_start_rows'] = rows
        stage.outcomes.append(trial)
        if inferred:
            trial['cameras'] = dict(path=str(cameras_path), status='inferred', sha256=inputs[cameras_path],
                method=camera_data['method'], provenance=camera_data['provenance'])
            report = read(trial['replay_path'])
            report['cameras'] = trial['cameras']
            write(trial['replay_path'], report)
        trial['comparisons_path'] = await asyncio.to_thread(comparisons, editor.service.tools.bridge,
            recording, cameras_path, scene, trial['replay_path'], ports=run.ports, source_root=run.inputs)
        await asyncio.to_thread(diagnose, run, trial, robots, samples, contacts=runner.contact_records,
                                contacts_reason=report['contacts']['reason'], recording=recording,
                                mapping=raw['replay'])
        repo.commit('Record replay comparisons', {})
        log_trial(repo, attempt+1, trial, workspace/f'trial-{attempt:04d}.json')
        # The review may edit the scene; the editor must run the new HEAD or scene tools refuse every write.
        editor.lease_ready.clear()
        await reload(run, stage, editor, 'replay-evidence-')
        await editor.ready()
        plateau_add(run, plateau, trial, samples)
        write(workspace/f'trial-{attempt:04d}.json', dict(trial, physical_identity=identity, trial_commit=trial_commit))  # replay_success
        state = trial['outcome']['state']
        if state == 'budget':raise BudgetLimit(trial['outcome']['reason'])
        if state not in {'failed', 'succeeded'}:raise RuntimeError(trial['outcome']['reason'])
        folder, records = replay_records(scene, trial)
        if state == 'succeeded':
            stage.success = dict(raw=raw, trial=trial, identity=identity, commit=trial_commit, records=(folder, records))
            start_final_video(run, stage, scene, trial)  # renders while the agent reviews the replay
        editor.service.tools.frozen_replay_paths |= frozenset(p.resolve() for p in records)
        request = workspace/f'replay-{attempt:04d}-review.json'
        notes = (DIAGNOSTICS.format(path=trial['diagnostics']['path']) if 'diagnostics' in trial else '') + (
            '' if state == 'succeeded' else PLATEAU.format(**trial['plateau']))
        review = await editor.handoff(session, run.agent.event(
            'replay-succeeded' if state == 'succeeded' else 'replay-failed', trial=json.dumps(trial), driver_notes=notes,
            request=request, episode_id=trial['outcome']['episode_id'],
            **({'samples': Path(trial['replay_path']).parent/read(trial['replay_path'])['samples']['file']}
               if state == 'succeeded' else {})), request,
            expect=dict(episode_id=trial['outcome']['episode_id']))
        verify_records(folder, records)
        write(Path(trial['run_dir'])/f'replay-{attempt:04d}-review.json', review)
        if any(digest(p) != sha for p, sha in inputs.items()):raise RuntimeError('replay inputs changed')
        if read(workspace/'task.json') != raw:raise RuntimeError('replay task or actions changed')
        if state == 'succeeded':
            repo = run.ports.SceneRepo.open(scene/'scene.json')
            if run.ports.evidence_identity(repo, repo.head(), workspace/'identity-accepted', live_sources=True) != identity:
                raise RuntimeError('review changed successful replay scene')
            return raw, trial, {}
        stage.infra_retries = 0  # a replay that ended normally: infrastructure retries count again from here
        attempt += 1


async def composed_replay(run, stage, editor, session, workspace, scene, recording):
    """video-replay-compose before a replay: (task.json, robot_spec rows of the agent's scene robots) once
    replay.composed_problem finds nothing; each problem goes back to the agent (STALL_TURNS turns without progress
    block the stage). The rows are written to workspace/replay-robots.json."""
    from ars.agent_workflows_verified.driver.replay import composed_problem, recorded_base
    cameras = run.inputs/'cameras.json'
    base, _ = recorded_base(recording, read(cameras) if cameras.is_file() else {})
    idle = 0
    while True:
        try:
            raw = read(workspace/'task.json')
            instances = run.ports.load_project(scene/'scene.json')[0].model_robots
            robots = run.ports.scene_robot_specs(instances, run.out)
            problem = composed_problem(raw.get('replay'), recording, robots, instances, base)
        except Exception as error:  # noqa: BLE001 - whatever keeps the scene robots from loading goes back to the agent
            problem = f'task.json or the scene robots do not load ({type(error).__name__}: {error})'
        if problem is None:
            write(workspace/'replay-robots.json', dict(status='composed', reason='the agent robots in scene.json',
                                                       base=base, robots=robots))
            return raw, robots
        idle = await agent_turn(stage, editor, session, idle, 'The replay cannot start on the composed robot',
                                      COMPOSED_REPLAY.format(problem=problem))
