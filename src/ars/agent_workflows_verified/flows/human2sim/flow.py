"""The human2sim flow. recon() is the whole recon stage: a video session reads the human video, a build session builds
the scene, the task card and the plan, the blind task-text review is confirmed, the agent trial loop runs until a
trial succeeds, then the seal gate runs until nothing blocks the seal. The seal and the teacher-student stages follow (STAGES)."""
from contextlib import suppress
import hashlib
import json
from pathlib import Path
import os
import re
import uuid

from ars.base.contracts.agent import budgets, docs_index
from ars.base.process import pending_commits
from ars.base.records.samples import read_samples
from ars.agent_workflows_verified.flows.human2sim.checks import records as build_records
from ars.agent_workflows_verified.flows.human2sim.checks import video_analysis
from ars.agent_workflows_verified.driver import segment as segments
from ars.agent_workflows_verified.driver.editor import open_editor, reload, start_agent
from ars.agent_workflows_verified.driver.seal import recon_result, seal, until_sealable
from ars.agent_workflows_verified.driver.stage import (BlockedHandoff, BudgetLimit, FrameworkError, STALL_TURNS, Stage,
                                                       budget_text, digest, read, recon_prompt, recon_workspace,
                                                       renderer_line, route_choices, write)
from ars.agent_workflows_verified.driver.trial import agent_trials, step_goals, trial_success
from ars.agent_workflows_verified.flows.teacher_student import flow as teacher_student

VIDEO_PHASE = 'video_analysis'
START_VIEWS_DIR = 'text-review-views'
NO_START_VIEWS = 'no start views'


async def recon(run, stage):
    workspace, scene, store, handoff, values, _ = await recon_workspace(run, stage, scene_robots=robot_draw)
    route_choices(run, workspace, store, handoff, values)
    async with open_editor(run, stage, scene/'scene.json', workspace, plan=store) as editor:
        # 1. Video session: the agent reads the video before any ARS doc exists in the workspace.
        phase = await video_session(run, stage, editor, workspace, scene, values)
        stage.phases = {VIDEO_PHASE: phase}
        values = dict(values, video_analysis=phase['file'], video_analysis_note=video_note(run, phase))
        # 2. Build session: renders the ARS docs and builds until the build handoff.
        prompt = recon_prompt(run, run.profile, values, workspace, store, handoff)
        os.environ[docs_index.ENV] = str(workspace/'agent')  # ars_docs_read reads it per call; open_editor restores it
        session = await editor.start(1, delegation=run.agent.delegation(workspace/'agent', scene_root=scene,
                                                                            renderer=renderer_line(run)))
        built = read(handoff) if handoff.is_file() else await editor.build_handoff(session, prompt, handoff,
            fields=('plan_id',) if run.profile['plan'] else ())
        stage.run_dirs.append(str(editor.directory))
        # 3. Blind task-text review (HUM-17, advice): driver-captured trial-start views and a fresh reader when no
        # review exists for this scene hash, then the main agent confirms; one round (+1 retry on capture failure).
        if run.agent.applies('HUM-17') and await text_review(
            run, editor, session, scene, handoff, stage=stage, workspace=workspace, store=store, built=built
        ) and handoff.is_file():
            built = read(handoff)
        # 4. Trial loop: until a trial succeeds and the agent finalizes it.

        async def trials(selected):
            if getattr(run, 'mode', 'full') == 'scene':
                task_file = workspace / 'task.json'
                return (read(task_file) if task_file.is_file() else {}), None, dict(selected)
            return await agent_trials(run, stage, editor, session, workspace, scene, store, selected)
        raw, trial, accepted = await trials(built)

        # 5. Seal gate: the warnings go to the agent once, then the driver seals.
        gate, raw, trial, accepted = await until_sealable(run, stage, editor, session, workspace, scene, store, built,
            raw, trial, accepted, retrial=trials)
    return await recon_result(run, stage, workspace, scene, store, raw, trial, accepted, gate)


STAGES = {'recon': recon, 'seal': seal, 'episodes': teacher_student.episodes, 'assemble': teacher_student.assemble}


def episode_text(run, raw):
    """The task the teacher and student get: the task card's statement in task.json `text`
    (refs/motion.md#task-card-and-variable-parameters), else the task.md text."""
    return (raw.get('text') or '').strip() or run.task_text


def last_success(run, workspace):
    """(number, success, accepted) of the workspace's last trial for a reseal (trial_success)."""
    return trial_success(workspace, run.profile['id'])


def robot_draw(run, scene, robots):
    """The run gives no robot: the agent draws one of its candidates (ars_scene_set_robots)."""
    if 'draw' in robots:
        run.ports.draw_record(scene, robots['draw'])
        run.ports.SceneRepo.open(scene/'scene.json').commit('Robot draw record', {})


async def video_session(run, stage, editor, workspace, scene, values):
    """human2sim phase 1 (flows/human2sim/checks/video_analysis.py): a fresh session with every ARS tool class withheld reads the
    video and writes `<D>`/video-analysis.md before any ARS doc exists in the workspace. Its limits are
    `stages.video_analysis` (tokens 0 skips it); its usage also counts in the recon stage. Never fatal: when it runs
    out of budget or the file still fails the check after STALL_TURNS continue turns, the build starts from what
    exists. Returns the phase record (state complete, incomplete, budget or skipped)."""
    path = build_records.path(scene, video_analysis.NAME)
    caps = budgets.section(run.limits, 'stages.'+VIDEO_PHASE)
    text = run.agent.video_prompt(inputs_dir=run.inputs, inputs_summary=values['inputs_summary'],  # it holds the task
        scene_root=scene, analysis=path, budgets=budget_text({k: caps[k] for k in ('tokens', 'turns')}),
        bundle=workspace/'bundle.json')
    record = dict(file=str(path), prompt=str(workspace/'video-analysis.prompt.md'))
    Path(record['prompt']).write_text(text, encoding='utf-8')
    if not caps['tokens']:
        return dict(record, state='skipped', problems=['the run gives this phase no tokens'])
    phase = Stage(stage.root, VIDEO_PHASE, run.ports, run.limits)
    phase.services[editor.identity] = editor.service
    editor.stage, state, session = phase, 'incomplete', None
    try:
        session = await editor.start(1, without='all')
        await editor.turn(session, text)
        idle = 0
        while problems := video_analysis.problems(path):
            if idle >= STALL_TURNS:break
            before = editor.progress()
            await editor.turn(session, run.agent.event('video-analysis-check', path=path, problems='; '.join(problems)))
            idle = 0 if editor.progress() != before else idle+1
        else:
            state = 'complete'
    except BudgetLimit as error:
        state, record['reason'] = 'budget', str(error)
    finally:
        editor.stage = stage
        if session is not None:
            record['usage'] = phase.usage()
            with suppress(ValueError, ConnectionError):  # a session that already ended: nothing to stop
                await editor.service.interrupt(session, if_running=True)
                await editor.service.stop(session)
            editor.events[:] = [e for e in editor.events if e.get('session') != session]
        for key, value in phase.tokens.items():stage.tokens[key] = max(stage.tokens.get(key, 0), value)
        for key, value in phase.raw.items():
            stage.raw[key] = {k: max(stage.raw.get(key, {}).get(k, 0), v) for k, v in value.items()}
        stage.turns |= phase.turns
    if state != 'complete':record['problems'] = video_analysis.problems(path)
    return dict(record, state=state)


def video_note(run, phase):
    """The build prompt's line on a video analysis that did not complete, else ''."""
    if phase['state'] == 'complete':return ''
    return run.agent.event('video-analysis-incomplete', state=phase['state'],
        problems='; '.join(phase.get('problems') or [phase.get('reason', '')]), path=phase['file'], prompt=phase['prompt'])


def _scene_commit(run, scene):
    """HEAD commit of `scene`'s Git repo when available, else ''."""
    repo_cls = getattr(getattr(run, 'ports', None), 'SceneRepo', None)
    scene_json = Path(scene) / 'scene.json'
    if repo_cls is None or not scene_json.is_file():
        return ''
    try:
        return str(repo_cls.open(scene_json).head() or '')
    except Exception:  # noqa: BLE001 - plain test scene directories have no git repo
        return ''


def start_views_hash(scene, *, start=None, commit=''):
    """Content key for the driver's task-text start views: changes when scene.json, the scene commit, or a prefix
    start changes so stale views are never reused."""
    scene_json = Path(scene) / 'scene.json'
    scene_sha = digest(scene_json) if scene_json.is_file() else ''
    payload = dict(scene_sha256=scene_sha, commit=commit or '', start=start)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()


def _cached_start_views(cache_dir, scene_hash):
    """Cached [{camera, path}] for `scene_hash` when the manifest matches and every still exists with its sha256."""
    manifest_path = Path(cache_dir) / 'manifest.json'
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get('scene_hash') != scene_hash:
        return None
    rows = manifest.get('views')
    if not isinstance(rows, list) or not rows:
        return None
    out = []
    for row in rows:
        if not isinstance(row, dict) or not row.get('camera') or not row.get('path') or not row.get('sha256'):
            return None
        path = Path(row['path'])
        if not path.is_file() or digest(path) != row['sha256']:
            return None
        out.append(dict(camera=row['camera'], path=str(path)))
    return out


def _solver_cameras(bridge, scene):
    """Designated camera ids the solver sees, in rig order."""
    manifest = bridge.manifest() if hasattr(bridge, 'manifest') else {}
    names = list((manifest or {}).get('designated_cameras') or ())
    if names:
        return names
    scene_json = Path(scene) / 'scene.json'
    if scene_json.is_file():
        cams = (read(scene_json).get('camera_rig') or {}).get('cameras') or ()
        names = [c['id'] for c in cams if isinstance(c, dict) and c.get('id')]
    return names


async def _flush_pending_edits(editor):
    """Settle pending background commits and flush deferred scene edits before hashing or capturing."""
    startup = getattr(editor, 'startup', None)
    config = getattr(startup, 'config', None)
    if config is not None:
        await pending_commits.settled(Path(config).parent, ('commit', 'checks'))
    reloader = getattr(startup, 'reloader', None)
    tools = getattr(getattr(editor, 'service', None), 'tools', None)
    if isinstance(getattr(reloader, 'deferred', None), dict) and tools is not None and hasattr(tools, 'flush_scene'):
        await tools.flush_scene('the task-text review')


async def _reset_to_trial_start(run, stage, editor, workspace, scene, store, built):
    """Reset or restore the live worker to the exact state the solver's trial starts from: reload/reset to the
    committed scene's initial state (including start-in-hand / initial checkpoint), then apply any prefix-replay or
    boundary-checkpoint `start` in `built`."""
    startup = getattr(editor, 'startup', None)
    reloader = getattr(startup, 'reloader', None)
    tools = getattr(getattr(editor, 'service', None), 'tools', None)
    if reloader is not None:
        if hasattr(editor, 'lease_ready'):
            editor.lease_ready.clear()
        await reload(run, stage, editor, 'text-review-', reuse=True)
        await editor.ready()
    else:
        bridge = getattr(tools, 'bridge', None)
        if bridge is not None and hasattr(bridge, 'control') and hasattr(bridge, 'state'):
            state = await bridge.state()
            worker_cmd = getattr(getattr(run, 'ports', None), 'worker_command', None)
            cmd = (worker_cmd(state['generation'], 'reset', {}) if worker_cmd is not None
                   else dict(schema='ars.command.v1', request_id=f'text-review-{uuid.uuid4().hex}',
                             generation=state['generation'], name='reset', payload={}))
            receipt = await bridge.control(cmd)
            if receipt is None or receipt.get('status') != 'APPLIED':
                raise RuntimeError(f'reset to trial start failed: {receipt}')
        elif hasattr(editor, 'ready'):
            await editor.ready()
    start = built.get('start') if isinstance(built, dict) else None
    if start is None or (start := segments.parse_start(start)) is None:  # omitted or "cold": the reset state
        return
    raw = read(Path(workspace) / 'task.json') if (Path(workspace) / 'task.json').is_file() else {}
    plan_id = built.get('plan_id')
    prepared = segments.prepare(workspace, start, raw.get('goal'),
                                step_goals(run, store, plan_id) if store and plan_id else {},
                                lambda pid: step_goals(run, store, pid) if store and pid else {})
    episode = getattr(startup, 'episode', None)
    if prepared.get('checkpoint') and getattr(episode, 'restore', None) is not None:
        try:
            await episode.restore(prepared['checkpoint']['path'])
            return
        except ValueError:
            pass  # refused before anything changed: fall through to prefix replay
    source = read_samples(prepared['samples_path'])
    spec = Path(workspace) / 'robot_spec.json'
    robots = ({r['scene']['name'] for r in read(spec)['robots']} if spec.is_file() else set()) | {
        r['instance'] for r in source[0].get('model_robots', ())}
    goals = step_goals(run, store, plan_id) if store and plan_id and prepared['held'] else {}
    await segments.replay(editor.service.tools.bridge, prepared, robots=robots, source_samples=source,
                          step_goals={i: goals[i] for i in prepared['held'] if i in goals},
                          evaluator=lambda goal: run.ports.OnlineEvaluator(run.ports.Goal.parse(goal)).evaluator,
                          command_class=lambda name: run.ports.command_class('command', dict(name=name)),
                          check=stage.check if stage is not None and hasattr(stage, 'check') else (lambda: None),
                          goal=raw.get('goal'))


async def capture_start_views(run, stage, editor, workspace, scene, store=None, built=None):
    """Capture one still per designated camera the solver sees from the exact trial start state (after reset/restore
    and any start-in-hand or prefix-replay start), using the solver's renderer and resolution with no overlays, keyed
    to the current scene hash under `<workspace>/text-review-views/<hash[:16]>`. Re-renders when the scene changed."""
    await _flush_pending_edits(editor)
    start = built.get('start') if isinstance(built, dict) else None
    commit = _scene_commit(run, scene)
    scene_hash = start_views_hash(scene, start=start, commit=commit)
    cache_dir = Path(workspace) / START_VIEWS_DIR / scene_hash[:16]
    if (cached := _cached_start_views(cache_dir, scene_hash)) is not None:
        return dict(scene_hash=scene_hash, views=cached, cached=True)
    await _reset_to_trial_start(run, stage, editor, workspace, scene, store, built)
    bridge = getattr(getattr(getattr(editor, 'service', None), 'tools', None), 'bridge', None)
    if bridge is None or not hasattr(bridge, 'designated_cameras'):
        raise RuntimeError('no worker bridge to capture designated cameras')
    names = _solver_cameras(bridge, scene)
    if not names:
        raise RuntimeError('scene has no designated cameras')
    rows = await bridge.designated_cameras(names)
    by_name = {}
    for row in rows or ():
        if isinstance(row, dict) and row.get('camera') and isinstance(row.get('raw'), (bytes, bytearray)) and row['raw']:
            by_name.setdefault(row['camera'], row)
    if missing := [n for n in names if n not in by_name]:
        raise RuntimeError('missing start view for camera(s): ' + ', '.join(missing))
    cache_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for index, name in enumerate(names):
        row = by_name[name]
        raw = bytes(row['raw'])
        mime = str(row.get('mime') or '')
        suffix = '.png' if raw.startswith(b'\x89PNG') or 'png' in mime else '.jpg'
        safe = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._') or f'cam{index}'
        img_path = cache_dir / f'{index:02d}-{safe}{suffix}'
        img_path.write_bytes(raw)
        saved.append(dict(camera=name, path=str(img_path), sha256=hashlib.sha256(raw).hexdigest()))
    write(cache_dir / 'manifest.json', dict(scene_hash=scene_hash, commit=commit, start=start, views=saved))
    return dict(scene_hash=scene_hash, views=[dict(camera=r['camera'], path=r['path']) for r in saved], cached=False)


def _reviewer_by(run):
    """Reviewer role recorded in text-review.json: 'finisher' (multi-worker), 'worker' (single-worker), or 'driver'."""
    profile_id = getattr(getattr(run, 'agent', None), 'id', None)
    if not profile_id:
        return 'driver'
    from ars.agent_workflows_verified import assemble
    sessions = assemble.load(profile_id).manifest.get('sessions') or ()
    return 'finisher' if 'finisher' in sessions else 'worker' if 'worker' in sessions else 'driver'


def _record_captured_views(path, scene_hash, views):
    """Stamp the driver's scene_hash (and camera names when omitted) onto a reader-written review record."""
    try:
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return
    if not isinstance(doc, dict) or doc.get('status') == NO_START_VIEWS:
        return
    doc['scene_hash'] = scene_hash
    if not doc.get('views'):
        doc['views'] = [v['camera'] for v in views]
    write(path, doc)


def _write_no_start_views(request, scene_hash, error, attempt):
    """Record a start-view capture failure in <D>/evidence/text-review.json so HUM-17 and text-confirm report it."""
    write(request['path'], dict(schema='ars.h2s-text-review.v1', by='driver', status=NO_START_VIEWS,
                                error=str(error), attempt=attempt, scene_hash=scene_hash,
                                text_before=request['text'], views=[]))


async def text_review(run, editor, session, scene, handoff, *, stage=None, workspace=None, store=None, built=None):
    """human2sim HUM-17, advice only (agent_workflows_verified/refs/task-text.md): for every profile (single-worker,
    multi-worker), the driver resets/restores to the trial start state, captures one still per solver
    designated camera keyed to the current scene hash, and hands those views to a fresh blind reader (tagged by role:
    worker, finisher, or driver; never rendering itself). Any pre-existing review lacking a matching driver scene_hash
    is ignored and re-run on the driver's capture. If capture fails, the reader does not run, 'no start views' is
    recorded, and the main agent gets one turn to fix and retry once. When a review has no confirmation, the build
    session confirms its edits. Returns whether the build session had a turn (it may have rewritten the handoff)."""
    from ars.agent_workflows_verified.flows.human2sim.checks import card as task_card
    workspace = Path(workspace) if workspace is not None else Path(scene).parent
    by = _reviewer_by(run)
    had_turn = False
    for attempt in (1, 2):
        start = built.get('start') if isinstance(built, dict) else None
        reloader = getattr(getattr(editor, 'startup', None), 'reloader', None)
        has_deferred = isinstance(getattr(reloader, 'deferred', None), dict)
        prelim_hash = None if has_deferred else start_views_hash(scene, start=start, commit=_scene_commit(run, scene))
        request = task_card.review_request(scene, scene_hash=prelim_hash if not has_deferred else '__pending__',
                                           retry_missing_views=attempt > 1)
        if request is None:
            break
        try:
            captured = await capture_start_views(run, stage, editor, workspace, scene, store, built)
        except (BudgetLimit, BlockedHandoff, FrameworkError):
            raise
        except (RuntimeError, ValueError, OSError, KeyError, TypeError, ConnectionError) as error:
            scene_hash = start_views_hash(scene, start=start, commit=_scene_commit(run, scene))
            _write_no_start_views(request, scene_hash, error, attempt)
            if attempt == 1:
                note = f' Capture failed ({NO_START_VIEWS}): {error}.'
                await editor.turn(session, run.agent.event('text-confirm', path=request['path'], handoff=handoff, note=note))
                had_turn = True
                if Path(handoff).is_file():
                    with suppress(OSError, ValueError):
                        built = read(handoff)
                continue
            return had_turn
        if has_deferred:
            request = task_card.review_request(scene, scene_hash=captured['scene_hash'], retry_missing_views=attempt > 1)
            if request is None:
                break
        await editor.ready()
        reader = await start_agent(editor.service, port=editor.port, tier=1, proxy=run.agent_proxy)
        try:
            await editor.turn(reader, run.agent.event('text-review', by=by, text=json.dumps(request['text']),
                                                      images=json.dumps(captured['views']),
                                                      card=request['card'], path=request['path']))
        finally:  # the reader's session ends with its turn: an idle one would fail the next trial's agent stop
            with suppress(ValueError, ConnectionError):
                await editor.service.interrupt(reader, if_running=True)
                await editor.service.stop(reader)
        _record_captured_views(request['path'], captured['scene_hash'], captured['views'])
        break
    path = build_records.path(scene, task_card.REVIEW)
    try:
        review = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return had_turn  # no review (no card, or the reader wrote none): HUM-17 says so
    if isinstance(review, dict) and review.get('status') != NO_START_VIEWS and review.get('confirmed') is None:
        await editor.turn(session, run.agent.event('text-confirm', path=path, handoff=handoff, note=''))
        return True
    return had_turn
