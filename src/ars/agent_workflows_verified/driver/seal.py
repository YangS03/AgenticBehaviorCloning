"""Sealing a recon stage: the seal gate (checks, the driver's own verdicts, the scorecard, the warning cards and the
preconditions the seal cannot pass), the driver's final video, the loop that hands the warnings to the agent once, the
budget auto-finalize, the recon result and the seal stage. No rubric item blocks the seal (rubric v2)."""
import asyncio
from contextlib import suppress
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from ars.base.contracts.agent.log_codec import records
from ars.base.process import pending_commits
from ars.base.records.samples import read_samples
from ars.agent_workflows_verified.driver import session as human2sim
from ars.agent_workflows_verified.driver import segment as segments
from .stage import (STALL_TURNS, BlockedHandoff, BudgetLimit, digest, read, read_request, verify_records, write)

AUTO_FINALIZED = 'auto-finalized by the driver (budget)'


def driver_commit(repo, message, base=None):
    """Commit the scene working tree as the driver and record it as a rec edit; None when nothing changed."""
    base = base or repo.head()
    made = repo.commit(message, {'ARS-Tool': 'driver'})
    if made is not None:
        repo.record_event(dict(kind='edit', status='ok', base=base, commit=made['commit'], tree=made['tree'],
                               rationale=message, tool='driver', actor='driver'), made['patch'])
    return made


def log_note(repo, text, message):
    """One driver line appended to the scene's log.md, committed and recorded as a rec edit like log_trial's."""
    path = repo.root/'log.md'
    repo.require_clean()
    base = repo.head()
    path.write_text(path.read_text(encoding='utf-8').rstrip('\n')+f'\n> driver: {text}\n', encoding='utf-8')
    driver_commit(repo, message, base)


RESEALED = 'resealed by the driver (no agent session)'  # Pipeline.reseal


def trial_attempts(workspace):
    """Every finished trial of this workspace, for the GEN-07 log check (check-run inputs/task.json `attempts`). A trial
    the driver ran alone (a confirmation replay) is `driver_only`: it needs no agent entry; a trial a framework error
    ended (`framework_error`) is left out."""
    rows = []
    for path in segments.trial_records(workspace):
        record = read(path)
        if record.get('framework_error'):continue
        outcome = record['outcome']
        rows.append(dict(trial=int(path.stem.split('-')[1])+1, record=str(path), episode_id=outcome.get('episode_id'),
                         state=outcome['state'], reason=outcome.get('reason'),
                         **({'driver_only': True} if record.get('confirmation') else {})))
    return rows


def holds(run, state):
    """holds(goal) -> whether a Goal (dict) holds on one simulator state, judged alone (no earlier samples)."""
    return lambda goal: bool(run.ports.OnlineEvaluator(run.ports.Goal.parse(goal)).evaluator(state).success)


def start_holds(run, trial):
    """holds(goal) on a trial's first sample (HUM-18 at the seal), None when the samples cannot be read."""
    try:
        return holds(run, read_samples(trial['samples_path'])[0])
    except Exception:  # noqa: BLE001 - without the initial state HUM-18 is unknown, which the seal reports
        return None


def settled_start_holds(run, settled_path):
    """holds(goal) on the settled start state saved by final_stills (HUM-18 at scene-only seal), else None."""
    if settled_path is None or not Path(settled_path).is_file():
        return None
    try:
        return holds(run, read_samples(settled_path)[-1])
    except Exception:  # noqa: BLE001 - without a readable settled state HUM-18 is unknown
        return None


def identity_matches(ports, repo, commit, work, expected, *, trial_commit=None, live_sources=True):
    """Whether `commit` matches a stored physical identity `expected` from `trial_commit`.

    Checks `commit` under the current rule first; when `trial_commit` is given and differs from `commit`, also
    requires `trial_commit` and `commit` to match under the current rule (so deleting a physical file omitted by a
    legacy hash cannot falsely match). Pre-migration legacy hashes (`legacy_looks`, `legacy`) are accepted only by
    authenticating `expected` on `trial_commit`, then comparing `trial_commit` and `commit` under the current rule."""
    work = Path(work)
    if ports.evidence_identity(repo, commit, work/'candidate', live_sources=live_sources) == expected:
        if not trial_commit or trial_commit == commit:
            return True
        return (ports.evidence_identity(repo, trial_commit, work/'trial-current', live_sources=False)
                == ports.evidence_identity(repo, commit, work/'candidate-current', live_sources=False))
    if not trial_commit:
        return False
    same_commit = trial_commit == commit
    authenticated = False
    for index, opts in enumerate(({'legacy_looks': True}, {'legacy': True})):
        try:
            if ports.evidence_identity(repo, trial_commit, work/f'trial-legacy-{index}',
                                       live_sources=live_sources if same_commit else False, **opts) == expected:
                authenticated = True
                break
        except TypeError:
            break
    if not authenticated:
        return False
    if same_commit:
        return True
    return (ports.evidence_identity(repo, trial_commit, work/'trial-current', live_sources=False)
            == ports.evidence_identity(repo, commit, work/'candidate-current', live_sources=False))


async def bind_trial(run, stage, workspace, scene, store, accepted, success):
    """Check a finalized agent trial (stage.success) against its immutable F1 records and the scene it succeeded
    on, then bind it to the scene HEAD (trial['binding'])."""
    raw, trial, binding = success['raw'], success['trial'], success['binding']
    physical_identity, scene_sha256, trial_commit = success['identity'], success['scene_sha256'], success.get('commit')
    if read(workspace/'task.json')['goal'] != raw['goal']:
        raise RuntimeError('finalization changed the successful trial Goal')
    repo = run.ports.SceneRepo.open(scene/'scene.json')
    repo.require_clean()
    if not identity_matches(run.ports, repo, repo.head(), workspace/'identity-final', physical_identity,
                            trial_commit=trial_commit, live_sources=True):
        raise RuntimeError('finalization changed the successful trial scene or dependencies')
    if digest(trial['task_path']) != binding['task_sha256'] or digest(trial['outcome_path']) != binding['outcome_sha256']:
        raise RuntimeError('finalization changed immutable F1 records')
    await stage.command('-c',
        'import json,sys; from pathlib import Path; from ars.base.project.store import ProjectStore; '
        'from ars.base.project.plan import validate_trial_plan; '
        'a=json.loads(sys.argv[1]); '
        'validate_trial_plan(ProjectStore(a["store"]), a["plan_id"], '
        'json.loads(Path(a["task"]).read_text(encoding="utf-8")), json.loads(Path(a["outcome"]).read_text(encoding="utf-8")), '
        'task_sha256=a["task_sha256"], outcome_sha256=a["outcome_sha256"], scene_sha256=a["scene_sha256"])',
        json.dumps(dict(store=str(store), plan_id=accepted['plan_id'], task=trial['task_path'],
            outcome=trial['outcome_path'], task_sha256=binding['task_sha256'],
            outcome_sha256=binding['outcome_sha256'], scene_sha256=scene_sha256)))
    trial['binding'] = dict(binding, physical_identity=physical_identity,
        scene_sha256=scene_sha256, commit=repo.head(), tree=repo.git('rev-parse', 'HEAD^{tree}').strip(),
        **({'trial_commit': trial_commit} if trial_commit else {}))


def seal_modules(run):
    """The seal gate's check modules: the agent Session's (Session.seal_modules), for the profile a route turn chose
    when that is not the agent's own (as recon_prompt does)."""
    agent = run.agent if run.agent.profile['base'] == run.profile['id'] else human2sim.Session(run.profile['id'])
    return agent.seal_modules()


async def seal_gate(run, stage, workspace, scene, store, trial, accepted, built):
    """One seal-gate check run on the scene HEAD: the trial evidence in the check-run inputs, the checks, the
    scorecard, the warning cards (Session.warning_cards; they never block) and the preconditions the seal cannot pass
    (`reasons` text, `rows` for the agent: scene references the commit cannot hold, in scene mode task preconditions,
    physics that diverges at rest); sets
    stage.seal_blocked for those only."""
    await pending_commits.settled(scene)  # no seal on a stand-in hull, a running check or an unfinished proof render
    from ars.agent_workflows_verified.checks.seal import framework_rows, publish_robots, publish_trial
    from ars.agent_workflows_verified.scene_tools.workspace import Workspace
    # The final video / stills (VIS-09) are the driver's: rendered and committed before the check run reads this commit.
    scene_stop = getattr(run, 'mode', 'full') == 'scene'
    settled_path = None
    if scene_stop:
        unrendered, settled_path = await final_stills(run, stage, scene)
    elif run.profile['trial'] in ('agent', 'replay'):
        unrendered = await final_video(run, stage, scene, trial)
    else:
        unrendered = None
    ws = Workspace(scene)
    commit = run.ports.SceneRepo.open(scene/'scene.json').head()
    check_dir = ws.run_dir(commit)
    if run.profile['trial'] == 'agent':
        publish_trial(check_dir, store, accepted, trial,
                      skipped='trial stage did not run' if scene_stop else None)
    elif run.profile['trial'] == 'replay':
        evidence = check_dir/'inputs/task.json'
        evidence_data = read(evidence) if evidence.is_file() else {}
        states = Path(trial['replay_path']).parent/read(trial['replay_path'])['samples']['file']
        evidence_data['replay'] = dict(task=dict(path=trial['task_path'], sha256=digest(trial['task_path'])),
            outcome=dict(path=trial['outcome_path'], sha256=digest(trial['outcome_path'])),
            report=dict(path=trial['replay_path'], sha256=digest(trial['replay_path'])),
            samples=dict(path=str(states), sha256=digest(states)),
            scene_sha256=digest(scene/'scene.json'))
        write(evidence, evidence_data)
    if run.profile['trial'] != 'none':
        evidence = check_dir/'inputs/task.json'
        write(evidence, dict(read(evidence) if evidence.is_file() else {}, attempts=trial_attempts(workspace)))
    if (workspace/'robot_spec.json').is_file():  # ROB-01..03 evidence of every scene robot (seal.publish_robots)
        try:
            await asyncio.to_thread(publish_robots, check_dir, scene, read(workspace/'robot_spec.json'), run.repo)
        except Exception as error:  # noqa: BLE001 - evidence the driver could not write: a framework error, never a blocker
            run.framework_bug(stage, 'robot evidence', error)
    modules = seal_modules(run)
    try:
        await stage.command(*run.agent.checks_command(), '--scene', scene,
            '--only', ','.join(run.profile['checks'] if run.profile['trial'] == 'none' else modules), '--phase', 'all', '--no-scorecard',
            '--reuse')  # modules that read nothing changed since a run (of any commit: checks/reuse.py) are kept
    except RuntimeError as error:  # the check run itself failed: a framework error; the modules it wrote still count
        run.framework_bug(stage, 'seal checks', error)
    checks = [read(check_dir/'verdicts'/f'{name}.json') if (check_dir/'verdicts'/f'{name}.json').is_file()
              else dict(module=name, verdicts=[]) for name in modules]
    # A module that crashed writes no verdicts file: a framework error, listed, never a blocker.
    ran = [name for name in modules if (check_dir/'verdicts'/f'{name}.json').is_file()]
    renderer = unrendered or renderer_failure(run, stage)
    for row in (v for check in checks for v in check['verdicts']):
        if renderer and row['id'] == 'VIS-09' and row['verdict'] != 'pass':  # an unknown one: no seal render
            row.update(framework_error=True, verdict='fail', reason=f"{renderer}; {row.get('reason') or row.get('measure')}")
    # human2sim's own checkers (work sites, task tree, parameters) run in the driver; real2sim has none.
    plan_id = accepted.get('plan_id') or built.get('plan_id')
    start_fn = (settled_start_holds(run, settled_path) if scene_stop else start_holds(run, trial)) if run.agent.applies('HUM-18') else None
    own = run.agent.own_verdicts(scene, [v for check in checks for v in check['verdicts']],
                                  dict(store=str(store), plan_id=plan_id) if store and plan_id else None,
                                  start=start_fn)
    checks += [dict(module=name, verdicts=rows) for name, rows in own.items()]
    ran += list(own)
    from ars.base.process.stability import StabilityWatch, outcome
    watch = StabilityWatch.for_repo(run.ports.SceneRepo.open(scene/'scene.json'))
    status = await asyncio.to_thread(watch.wait)
    rest, reason = outcome(status)
    if reason and not any(v.get('reason') == reason for c in checks for v in c['verdicts']):
        checks.append(dict(module='stability', verdicts=[dict(id='PHY-02b', target='scene', verdict=rest, reason=reason)]))
    verdicts = [v for check in checks for v in check['verdicts']]
    advice = [v['report'] for v in verdicts if v['id'] == 'PHY-04' and v.get('report')]
    cards = run.agent.warning_cards(verdicts, ran=ran, modules=modules+run.agent.own_modules())
    warnings = [c for c in cards if c['level'] == 'warning']
    hints = [c for c in cards if c['level'] == 'hint']
    # Checker crashes, missing verdicts and renderer failures: listed as framework_error, never blockers.
    framework = framework_rows(verdicts, cards) + [
        dict(id=f'checks.{name}', target=None, verdict='framework_error',
             reason=f'check module did not run: {name} checker crashed (no verdicts; see {stage.root/"commands.log"})')
        for name in modules if name not in ran]
    for row in framework:
        if not str(row['reason']).startswith('not judged: '):  # a checker of a later batch is no bug
            run.framework_bug(stage, 'checker', row['reason'], item=row['id'], target=row['target'], commit=commit)
    card = stage.root/'scorecard.json'
    write(card, dict(schema='ars.pipeline-scorecard.v1',
        commit=commit, checks=checks, unknown=[v for v in verdicts if v['verdict']=='unknown'],
        summary=dict(warnings=warnings, hints=hints, collision_advice=advice), framework_errors=framework))
    run.summary['scorecard_path'] = str(card)
    # Seal reads the commit; a scene reference it cannot hold stops here, readably, not inside seal.
    from ars.base.contracts.scene.repo import reference_errors
    references = reference_errors(scene, read(scene/'scene.json'))
    precond_errors = [str(e) for check in checks for e in (check.get('preconditions') or ())] if scene_stop else []
    # Seal refuses physics that diverged (base/project/stability.seal_start); any other rest finding is a card.
    diverged = status.get('invalid') or next((v['measure']['invalid'] for v in verdicts if v['id'] == 'PHY-02b'
                                              and isinstance(v.get('measure'), dict) and v['measure'].get('invalid')), None)
    reasons = (['scene reference: '+e for e in references] + ['task precondition: '+e for e in precond_errors]
               + (['physics diverges at rest: '+diverged] if diverged else []))
    stage.seal_blocked = 'seal blocked: '+ '; '.join(reasons)+'; see '+str(card) if reasons else None
    rows = [dict(id='scene reference', reason=e) for e in references]
    rows += [dict(id='task precondition', target='task.json', verdict='fail', reason=e) for e in precond_errors]
    rows += [dict(id='PHY-02b', target='scene', verdict='fail', reason=diverged)] if diverged else []
    return dict(commit=commit, card=card, reasons=reasons, rows=rows, cards=cards, warnings=warnings, hints=hints,
                collision_advice=advice, framework=framework)


async def final_video(run, stage, scene, trial):
    """The seal render of the final video (scene_tools/final_video.py, rubric VIS-09): the successful trial's samples
    at the scene HEAD with the fixed settings, committed by the driver under evidence/final/video/, so the seal
    packages it. A committed render of the same samples whose look nothing changed since is kept; so is the render
    start_final_video began at the trial success (awaited), else it is stopped. It waits for a GPU slot like the
    agent's renders. Returns why it did not render or rendered only part (final_video.incomplete_text; a framework
    error, never the agent's), else None; run.summary['final_video'] says complete, partial or missing. An agent
    trial's binding moves to the new commit (only evidence/final/ changed)."""
    from ars.agent_workflows_verified.scene_tools import final_video
    from ars.agent_workflows_verified.checks.final import RECORD_CHANGES
    if str(run.device) == 'cpu':
        return 'final video not rendered: this run has no GPU (device cpu)'
    repo = run.ports.SceneRepo.open(scene/'scene.json')
    samples = final_video.trial_samples(trial)
    head = repo.head()
    early, stage.early_final = stage.early_final, None

    def unchanged(since):  # only record files (RECORD_CHANGES) differ between commit `since` and HEAD
        try:
            changed = repo.git('diff', '--name-only', since, head).splitlines()
        except Exception:  # noqa: BLE001 - an unknown commit: render again
            changed = ['?']
        return not [name for name in changed if name and not RECORD_CHANGES.fullmatch(name)]

    previous = read(scene/final_video.RECORD) if (scene/final_video.RECORD).is_file() else {}
    if previous.get('samples_sha256') == digest(samples) and previous.get('scene_commit') and unchanged(previous['scene_commit']):
        await drop_early_final(early)
        partial = final_video.incomplete_text(previous)
        run.summary['final_video'] = dict(state='partial', reason=partial) if partial else dict(state='complete')
        return partial
    out = None
    if early is not None and early['samples'] == digest(samples) and unchanged(early['head']):
        try:  # the render started at the trial success shows this scene: wait for it instead of rendering again
            out = await early['task']
        except Exception as error:  # noqa: BLE001 - render again below; the early one's failure is a diagnostic
            run.framework_bug(stage, 'early final video', error)
    else:
        await drop_early_final(early)
    try:
        if out is None:
            out = await render_final(run, stage, scene, samples, head, trial.get('samples_sha256'))
        target = scene/final_video.DIR
        if target.is_dir():
            shutil.rmtree(target)  # the earlier seal render of this scene, superseded (git keeps it)
        target.mkdir(parents=True)
        for path in sorted(out.iterdir()):
            if path.is_file():
                shutil.copy2(path, target/path.name)
        final_video.scene_relative(scene)
        driver_commit(repo, 'Final video (seal render)', head)
    except Exception as error:  # noqa: BLE001 - the driver's own render: a framework error, never a blocker
        run.framework_bug(stage, 'final video', error)
        repo.git('checkout', '-q', '--', '.')  # leave the scene as committed
        repo.git('clean', '-q', '-fd', '--', final_video.DIR)
        reason = f'final video render failed: {type(error).__name__}: {str(error)[:300]}'
        run.summary['final_video'] = dict(state='missing', reason=reason)
        return reason
    if 'binding' in trial:
        trial['binding'].update(commit=repo.head(), tree=repo.git('rev-parse', 'HEAD^{tree}').strip())
    # Cameras the render left short or missing (renderer crashes past every retry): committed as far as they
    # played, reported as a framework error (VIS-09) and in the run summary, never as a plain success.
    partial = final_video.incomplete_text(read(scene/final_video.RECORD))
    if partial:
        run.framework_bug(stage, 'final video', partial)
    run.summary['final_video'] = dict(state='partial', reason=partial) if partial else dict(state='complete')
    return partial


async def final_stills(run, stage, scene):
    """The scene-mode seal render (scene_tools/final_stills.py, rubric VIS-09): settled final-quality stills for every
    designated camera and video viewpoint, side-by-side pairs against source frames, and one contact sheet, committed
    under evidence/final/stills/. Returns an error string (framework error, never a blocker) or None."""
    from ars.agent_workflows_verified.scene_tools import final_stills as stills_mod
    from ars.agent_workflows_verified.checks.final import RECORD_CHANGES
    from ars.base.contracts.render.gpu_slots import gpu_slot
    if str(run.device) == 'cpu':
        return 'final stills not rendered: this run has no GPU (device cpu)', None
    repo = run.ports.SceneRepo.open(scene/'scene.json')
    head = repo.head()

    def unchanged(since):
        try:
            changed = repo.git('diff', '--name-only', since, head).splitlines()
        except Exception:  # noqa: BLE001
            changed = ['?']
        return not [name for name in changed if name and not RECORD_CHANGES.fullmatch(name)]

    settled_path = stage.root/'final-stills'/f'{head[:12]}-settled.npz'
    previous = read(scene/stills_mod.RECORD) if (scene/stills_mod.RECORD).is_file() else {}
    if previous.get('scene_commit') and unchanged(previous['scene_commit']):
        run.summary['final_stills'] = _stills_summary(scene, previous)
        prev_settled = stage.root/'final-stills'/f"{previous['scene_commit'][:12]}-settled.npz"
        return None, (prev_settled if prev_settled.is_file() else None)
    out = stage.root/'final-stills'/f'{head[:12]}-{time.time_ns()}'
    try:
        async with gpu_slot():
            await stage.command('-m', 'ars', 'render-stills', scene, '--commit', head, '--inputs', run.inputs,
                                '--out', out, '--device', run.device, '--settled-out', settled_path)
        target = scene/stills_mod.DIR
        if target.is_dir():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for path in sorted(out.iterdir()):
            if path.is_file():
                shutil.copy2(path, target/path.name)
        stills_mod.scene_relative(scene)
        driver_commit(repo, 'Final stills (seal render)', head)
    except Exception as error:  # noqa: BLE001 - driver's own render: a framework error, never a blocker
        run.framework_bug(stage, 'final stills', error)
        repo.git('checkout', '-q', '--', '.')
        repo.git('clean', '-q', '-fd', '--', stills_mod.DIR)
        reason = f'final stills render failed: {type(error).__name__}: {str(error)[:300]}'
        run.summary['final_stills'] = dict(state='missing', reason=reason)
        return reason, (settled_path if settled_path.is_file() else None)
    record = read(scene/stills_mod.RECORD)
    run.summary['final_stills'] = _stills_summary(scene, record)
    return None, (settled_path if settled_path.is_file() else None)


def _stills_summary(scene, record):
    from ars.agent_workflows_verified.scene_tools import final_stills as stills_mod
    base = Path(scene) / stills_mod.DIR
    sheet = (record.get('contact_sheet') or {}).get('file')
    return dict(
        state='complete' if record.get('stills') else 'missing',
        renderer=record.get('renderer'),
        profile=record.get('profile'),
        renderer_choice=record.get('renderer_choice'),
        settle_s=record.get('settle_s'),
        settle_finite=record.get('settle_finite'),
        record=str(Path(scene) / stills_mod.RECORD),
        contact_sheet=str(base / sheet) if sheet else None,
        stills=[dict(view=r['view'], kind=r.get('kind'), frame=r.get('frame'), path=str(base / r['still']))
                for r in record.get('stills') or []],
        side_by_side=[dict(view=r['view'], frame=r.get('frame'), path=str(base / r['side_by_side']))
                      for r in record.get('side_by_side') or []],
    )


async def render_final(run, stage, scene, samples, commit, expected_sha=None):
    """`ars render-final` of ``samples`` at scene ``commit`` into a new stage directory (held GPU slot); returns it.
    A render that recorded a final video with cameras short or missing (exit final_video.INCOMPLETE_EXIT) is
    returned too: its playable videos are kept and the record's ``incomplete`` says what is missing."""
    from ars.base.contracts.render.gpu_slots import gpu_slot
    out = stage.root/'final-video'/f'{commit[:12]}-{time.time_ns()}'
    async with gpu_slot():
        try:
            await stage.command('-m', 'ars', 'render-final', scene, '--samples', samples, '--commit', commit,
                                '--out', out, '--device', run.device, '--samples-sha256', expected_sha or digest(samples))
        except RuntimeError:
            if not (out/'final_video.json').is_file() or not read(out/'final_video.json').get('incomplete'):
                raise
    return out


def start_final_video(run, stage, scene, trial):
    """Start the seal render (render_final, which final_video awaits) of a trial that just succeeded, at the scene HEAD, while the agent's
    next turn (finalize, replay review) runs: the seal takes it when the samples are the same and only record files
    changed since that commit; otherwise it is stopped and the seal renders again. It holds one GPU slot like any
    render (gpu_slots), so the agent's own renders keep the other."""
    if str(run.device) == 'cpu' or run.profile['trial'] not in ('agent', 'replay'):
        return
    from ars.agent_workflows_verified.scene_tools import final_video
    try:
        samples = final_video.trial_samples(trial)
        head = run.ports.SceneRepo.open(scene/'scene.json').head()
        sha256 = digest(samples)
        trial['samples_sha256'] = sha256
    except Exception as error:  # noqa: BLE001 - no early render; the seal renders as before
        run.framework_bug(stage, 'early final video', error)
        return
    previous, stage.early_final = stage.early_final, dict(
        head=head, samples=sha256, task=asyncio.create_task(render_final(run, stage, scene, samples, head, sha256)))
    if previous is not None:
        previous['task'].cancel()



async def drop_early_final(early):
    """Stop an early final render the seal does not use (stage.command kills its process tree)."""
    if early is not None:
        early['task'].cancel()
        with suppress(asyncio.CancelledError, Exception):
            await early['task']


def renderer_failure(run, stage):
    """Why the ray-traced renderer failed in this stage, or None: some ars_recording_render call with a ray-traced
    renderer crashed or timed out (tools.jsonl) and none completed. A renderer failure is a framework diagnostic,
    not the agent's (VIS-09)."""
    from ars.base.contracts.render.optical import ray_traced
    failed, completed = [], False
    for path in stage.root.glob('data/**/tools.jsonl'):
        for row in records(path):
            if row.get('tool') != 'ars_recording_render':continue
            if not ray_traced((row.get('arguments') or {}).get('renderer') or 'auto'):continue
            if row.get('status') == 'completed':completed = True
            elif re.search(r'video operation (failed|exceeded)', str(row.get('result'))):
                failed.append(str(row.get('result'))[:300])
    return f'renderer failed: {failed[-1]}' if failed and not completed else None


async def auto_finalize(run, stage, task, budget):
    """The recon stage hit a budget cap. When the latest trial succeeded (stage.success) on the
    current committed scene, the driver finalizes and seals that trial itself, without the agent: a log.md line
    marks it, the trial plan is the final plan, and every warning card is recorded as an auto-finalize warning. Only
    a precondition the seal cannot pass (seal_gate `reasons`) stops it. Otherwise the budget stop stands as before."""
    task.cancel()  # closes the editor: the agent is stopped before the driver writes
    with suppress(asyncio.CancelledError, Exception):await task
    success, workspace = stage.success, stage.root/'workspace'
    if success is None:raise budget
    scene, store = workspace/'scene', workspace/'plan-store'
    await pending_commits.settled(scene)  # the closed editor's fitted collisions: committed before the identity check
    trials = segments.trial_records(workspace)
    trial, raw = success['trial'], success['raw']
    try:
        if read(trials[-1])['outcome_path'] != trial['outcome_path']:raise ValueError('a later trial did not succeed')
        if read(workspace/'task.json') != raw:raise ValueError('task.json changed after the successful trial')
        repo = run.ports.SceneRepo.open(scene/'scene.json')
        if not identity_matches(run.ports, repo, repo.head(), workspace/'identity-auto', success['identity'],
                                trial_commit=success.get('commit'), live_sources=True):
            raise ValueError('the committed scene is not the one the trial succeeded on')
        if 'records' in success:verify_records(*success['records'])
        log_note(repo, f'{AUTO_FINALIZED}: {budget}', 'Auto-finalize after the budget stop')
        accepted = {}
        if run.profile['trial'] == 'agent':
            accepted = dict(plan_id=success['binding']['plan_id'])
            await bind_trial(run, stage, workspace, scene, store, accepted, success)
        gate = await seal_gate(run, stage, workspace, scene, store, trial, accepted, {})
    except Exception as error:  # noqa: BLE001 - whatever stops the driver's finalize, the stage ends on its budget
        raise BudgetLimit(f'{budget}; not auto-finalized: {error}') from error
    if gate['reasons']:
        stage.seal_blocked = 'seal blocked: '+'; '.join(gate['reasons'])+'; see '+str(gate['card'])
        raise budget
    stage.seal_blocked = None
    result = await recon_result(run, stage, workspace, scene, store, raw, trial, accepted, gate)
    result['auto_finalized'] = dict(reason=str(budget), trial=len(trials), episode_id=trial['outcome']['episode_id'],
        warnings=[dict(c, reason=f"{AUTO_FINALIZED}: {c.get('reason')}") for c in gate['cards']])
    return result


async def until_sealable(run, stage, editor, session, workspace, scene, store, built, raw, trial, accepted, *,
                         retrial, frozen=None, before_gate=None):
    """Run the seal gate until no precondition stops it. The first gate with warning cards for the agent, and every
    gate with a precondition the seal cannot pass, goes back to the agent (seal-warnings); after that one warnings turn
    the agent has decided and the driver seals. A changed
    physical identity, or for an agent trial a new plan the agent selected in seal-plan.json, runs the trials again
    (`retrial(selected)` -> (task.json, trial, accepted)). `frozen(raw, trial)` -> (note, check): the flow's guard of
    the records the agent must not change (the note goes with the prompt, check() runs after the turn);
    `before_gate(accepted)`: the flow's step before each gate. STALL_TURNS turns without progress block the stage.
    Returns (gate, task.json, trial, accepted)."""
    scene_stop = getattr(run, 'mode', 'full') == 'scene'
    agent_trial = run.profile['trial'] == 'agent' and not scene_stop
    trials = run.profile['trial'] != 'none' and not scene_stop
    idle, warned = 0, False
    while True:
        if before_gate is not None:
            await before_gate(accepted)
        gate = await seal_gate(run, stage, workspace, scene, store, trial, accepted, built)
        agent_cards = [c for c in gate['cards'] if c['actor'] == 'agent']
        if not gate['reasons'] and (warned or not agent_cards):
            return gate, raw, trial, accepted
        warned = True
        if idle >= STALL_TURNS:
            stage.reason = stage.seal_blocked+f'; stalled: {idle} continue turns without progress'
            stage.blocked = dict(status='blocked', reason=stage.reason)
            raise BlockedHandoff(stage.blocked)
        repo = run.ports.SceneRepo.open(scene/'scene.json')
        if trials:
            identity = run.ports.evidence_identity(repo, gate['commit'], workspace/'identity-seal-before', live_sources=True)
        note, check = frozen(raw, trial) if frozen is not None else ('', None)
        selection = workspace/'seal-plan.json'
        if agent_trial:
            write(selection, accepted)
            note += f' To select a revised draft, write its plan_id and start to {selection} (cold or a retained checkpoint).'
        if gate.get('collision_advice'):
            note += '\n' + '\n'.join(gate['collision_advice'])
        before = editor.progress()
        await editor.turn(session, run.agent.event('seal-warnings', rows=json.dumps(gate['rows']),
                                                   cards=json.dumps(agent_cards), scorecard=gate['card'])+note)
        await pending_commits.settled(scene)  # a fit, check or render the turn started ends before the identity and binding are read
        idle = 0 if editor.progress() != before else idle+1
        if check is not None:
            check()
        selected = read_request(selection, fields=('plan_id',)) if agent_trial else {}
        if (agent_trial and selected['plan_id'] != accepted['plan_id']) or (trials and run.ports.evidence_identity(
                repo, repo.head(), workspace/'identity-seal-after', live_sources=True) != identity):
            raw, trial, accepted = await retrial(selected)
        elif agent_trial:
            trial['binding'].update(commit=repo.head(), tree=repo.git('rev-parse', 'HEAD^{tree}').strip())
        elif scene_stop:
            task_file = workspace / 'task.json'
            if task_file.is_file():
                raw = read(task_file)


async def recon_result(run, stage, workspace, scene, store, raw, trial, accepted, gate):
    recon = workspace/'scene.arsrecon'
    await stage.command('-m', 'ars', 'project', 'pack', store, recon)
    await stage.command('-m', 'ars', 'recon', 'pack', scene, '--out', recon,
        *[arg for directory in stage.run_dirs for arg in ('--run-dir', directory)],
        *(['--session-blobs'] if run.session_blobs else []))
    extra = {}
    if getattr(run, 'mode', 'full') == 'scene':
        extra['mode'] = 'scene'
        if 'final_stills' in run.summary:
            extra['final_stills'] = run.summary['final_stills']
    return dict(scene=str(scene/'scene.json'), recon=str(recon), plan_id=accepted.get('plan_id'),
        commit=gate['commit'], task=raw, cwd=str(workspace), trial=trial, run_dirs=stage.run_dirs,
        scorecard_path=str(gate['card']), warnings=gate['warnings'], hints=gate['hints'], **extra)


async def seal(run, stage):
    recon = run.summary['stages']['recon']['result']
    scene = stage.root/'scene.arsscene'
    evidence = (['--trial-outcome', recon['trial']['outcome_path']]
                if recon.get('trial') and recon.get('plan_id') and run.profile['plan'] else [])
    await stage.command('-m', 'ars', 'scene', 'seal', recon['recon'], '--commit', recon['commit'],
                        *(['--plan', recon['plan_id']] if run.profile['plan'] and recon.get('plan_id') else []), *evidence, '--out', scene)
    if (feedback := run.agent.knowledge_feedback(Path(recon['scene']).parent)) is not None:  # for tree growth
        write(run.out/'knowledge-feedback.json', feedback)
    scene_file_id = hashlib.sha256(run.ports.canonical(run.ports.read_scene_manifest(scene))).hexdigest()
    rest = run.ports.read_scene_rest(scene)
    if rest and rest['verdict'] != 'pass':
        run.summary.setdefault('warnings', []).append(f"Sealed scene, rest check {rest['verdict']}: {rest['reason']}")
    result = dict(scene=str(scene), scene_file_id=scene_file_id, rest=rest,
                  plan_id=run.ports.read_scene_plan_id(scene), warnings=recon.get('warnings', []),
                  hints=recon.get('hints', []))
    if (recon.get('task') or {}).get('goal'):  # what `ars agent rollout --task` takes for this scene
        result['task'] = str(stage.root/'task.json')
        write(stage.root/'task.json', dict(recon['task'], text=run.flow.episode_text(run, recon['task'])))
    if getattr(run, 'mode', 'full') == 'scene':
        result.update(_write_scene_only_handover(run, stage, recon, scene, scene_file_id, rest))
    return result


def _write_scene_only_handover(run, stage, recon, scene_bundle, scene_file_id, rest=None):
    """Materialize the scene-only seal hand-over under stage.root: a directly loadable sealed scene directory
    (`scene/`), copied final renders (`renders/`), and `scene-seal.json` (`ars.scene-only-seal.v1`, seal_kind
    'scene-only') so a later run can continue from this sealed scene to build a task."""
    from ars.agent_workflows_verified.scene_tools import final_stills as stills_mod
    scene_dir = stage.root / 'scene'
    if not (scene_dir / '.git').exists():
        run.ports.open_scene(scene_bundle, dest=scene_dir)
    renders_dir = stage.root / 'renders'
    src_stills = Path(recon['scene']).parent / stills_mod.DIR
    renders_record = None
    if src_stills.is_dir():
        if renders_dir.exists():
            shutil.rmtree(renders_dir)
        shutil.copytree(src_stills, renders_dir)
        rec_path = renders_dir / 'final_stills.json'
        if rec_path.is_file():
            raw_rec = read(rec_path)
            sheet = (raw_rec.get('contact_sheet') or {}).get('file')
            renders_record = dict(
                record='renders/final_stills.json',
                renderer=raw_rec.get('renderer'),
                profile=raw_rec.get('profile'),
                renderer_choice=raw_rec.get('renderer_choice'),
                settle_s=raw_rec.get('settle_s'),
                settle_finite=raw_rec.get('settle_finite'),
                contact_sheet=f'renders/{sheet}' if sheet else None,
                stills=[dict(view=r['view'], kind=r.get('kind'), frame=r.get('frame'), file=f"renders/{r['still']}")
                        for r in raw_rec.get('stills') or []],
                side_by_side=[dict(view=r['view'], frame=r.get('frame'), file=f"renders/{r['side_by_side']}")
                              for r in raw_rec.get('side_by_side') or []],
            )
    records_dir = Path(recon['scene']).parent / '.agent' / 'records'
    video_analysis = records_dir / 'video-analysis.md'
    inventory = records_dir / 'evidence' / 'inventory.json'
    task_card = records_dir / 'evidence' / 'task-card.json'
    params_file = records_dir / 'evidence' / 'params.json'
    manifest_path = Path(run.inputs) / 'manifest.json'
    task_raw = recon.get('task') if isinstance(recon.get('task'), dict) else {}
    sealed_scene_json = scene_dir / 'scene.json'
    sealed_robots = [r.get('name') for r in (read(sealed_scene_json).get('robots') or [])] if sealed_scene_json.is_file() else []
    missing = []
    if not sealed_robots:
        missing.append('robots')
    if not task_card.is_file():
        missing.append('task_card')
    if not task_raw.get('goal'):
        missing.append('goal')
    if not recon.get('plan_id'):
        missing.append('plan')
    missing.append('trial')
    seal_record = dict(
        schema='ars.scene-only-seal.v1',
        seal_kind='scene-only',
        mode='scene',
        profile=run.agent.id,
        scene_file_id=scene_file_id,
        scene_commit=recon['commit'],
        rest=rest,
        scene_bundle='scene.arsscene',
        scene_dir='scene',
        recon_bundle=str(recon['recon']),
        plan_id=recon.get('plan_id'),
        robots=sealed_robots,
        task_text=task_raw.get('text'),
        goal=task_raw.get('goal'),
        source_input=dict(dir=str(run.inputs),
                          manifest_sha256=digest(manifest_path) if manifest_path.is_file() else None),
        video_analysis=str(video_analysis) if video_analysis.is_file() else None,
        inventory=str(inventory) if inventory.is_file() else None,
        task_card=str(task_card) if task_card.is_file() else None,
        params=str(params_file) if params_file.is_file() else None,
        final_stills=renders_record,
        missing_for_task=missing,
    )
    seal_record_path = stage.root / 'scene-seal.json'
    write(seal_record_path, seal_record)
    run.summary['seal_kind'] = 'scene-only'
    if renders_record is not None:
        run.summary['final_stills'] = dict(
            run.summary.get('final_stills') or {},
            seal_renders_dir=str(renders_dir),
            seal_contact_sheet=str(stage.root / renders_record['contact_sheet']) if renders_record.get('contact_sheet') else None,
        )
    return dict(seal_kind='scene-only', scene_dir=str(scene_dir), seal_record=str(seal_record_path),
                renders_dir=str(renders_dir) if renders_dir.is_dir() else None, final_stills=renders_record)


