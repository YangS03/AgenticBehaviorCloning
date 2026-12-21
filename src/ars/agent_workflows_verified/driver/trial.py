"""A recon stage's trials: the episode task of a trial, the agent trial loop (cold start or recorded prefix, the
confirmation replay, the handoffs after each trial), the evidence the driver adds to a trial record (diagnostics, plan
steps, falls, health, the plateau) and the trial-start checks."""
import asyncio
import json
import os
from pathlib import Path
import time

from ars.base.contracts.agent import budgets
from ars.base.records.samples import read_samples
from ars.agent_workflows_verified.driver import session as human2sim
from ars.agent_workflows_verified.driver import plateau as plateaus
from ars.agent_workflows_verified.driver import diagnostics
from ars.agent_workflows_verified.driver import segment as segments
from .editor import agent_turn, flush_edits, reload, repair_task
from .seal import bind_trial, start_final_video
from .stage import BlockedHandoff, BudgetLimit, budget_text, digest, infra_retry, read, read_request, reject, write

PLATEAU = ('Trial {trial}: progress {score}, gap {gap} (progress: the plan steps reached in order plus the next step\'s '
           'best Goal reward, over the steps and the final Goal; without plan steps the best Goal reward; gap: the '
           'nearest unmet predicate\'s closest excess over its band width or tolerance, None when none); best '
           '{best_score}, gap {best_gap}. {trials_since_best} trials since the last progress (trial {best_trial}: a '
           'higher progress, or at the best progress the gap closed by a fifth). When small edits stop making progress, '
           'test a different hypothesis from the evidence. ')
DIAGNOSTICS = ('The driver\'s diagnostics of this trial ({path}; summary in the evidence) are the same for every task: '
               'joint tracking per robot joint group against the commands and the recorded state, the trajectory of each '
               'object the Goal names, contact intervals per body pair and per robot-object relation with flags where a '
               'relation contradicts the Goal, and each Goal predicate over time with the unmet Goal that failed first. '
               'Use them to find where the trial departs from the reference before you choose what to change. ')
PLAN_STEPS = 'Plan steps in order, with the trial step at which each done_when first held (None: never): {steps}. '
STEP_PROGRESS = ('Plan steps reached in order: {reached} of {steps}; next {next}, its best reward {next_reward}; the final '
                 'Goal\'s best reward {goal_score}. ')
FELL = ('Scene error: {body} fell to z = {lowest_z} m at {at_s} s, more than 0.5 m below the lowest support '
        '(z = {support_z} m). ')
FELL_HINT = {False: 'The scene has no ground (scene.json implicit_ground false) and nothing under it caught it: turn the '
                    'ground on with ars_scene_set_ground, or model a floor under the whole workspace. ',
             True: 'It went through the ground or a support: check its collision geometry. '}
IDENTITY = {True: 'The physical identity of this trial (base/project/bundle.py evidence_identity) differs from the previous '
                  "trial's: the scene changed. ",
            False: "The physical identity of this trial equals the previous trial's: only the policy changed. "}
BOUNDARIES = ('Segment boundaries of this trial (plan step: the step it first held, the first command after it): {rows}. '
              'Only the listed available starts have retained checkpoints. ')
MARKS = 'Your marks in this trial (ars_trial_mark; label: step, first command after it): {rows}. '
SEGMENT = ('\nThe driver replayed trial {from_trial} commands {first_command}..{kept_command} (requested '
           '{first_command}..{requested_command}) through the robot channel before this prompt: now at step {kept_step}, '
           '{replay_s} s, {skipped_queries} query commands skipped; {motion}. The prefix re-sends the recorded commands, '
           'not the recorded states: contact-rich motion can diverge from the record, more so under DET_DOWNGRADED. ')
RESUMED = '\nResumed from {at} of trial {from_trial} in {replay_s} s: now at step {kept_step}. '
SEGMENT_DIVERGED = ('For information: it first differed from the record at command {command} ({name}, step {step}), '
                    '{rule}: {detail}; {mismatched_count} commands had another outcome than in the record. ')
SEGMENT_NOT_HELD = ('Not a good prefix: plan steps {steps} held before the boundary in trial {from_trial} but not in this '
                    'replay. ')
SEGMENT_STEPS = 'Plan steps (source step -> replayed step): {rows}. '
TRIAL_START_ROWS = ('\nTrial-start checks on this candidate that did not pass (recorded on the trial; it runs anyway): '
                    '{rows}. ')
START_CHOICE = ('Write plan_id and start to the ready file. Use "start":"cold" or an available start with '
                'from_trial, for example "start":{"from_trial":3,"at_mark":"thirds_aligned"}.')
SEGMENT_GO = 'Continue the trial from this state; the F1 evaluator has run since step 0. '
SEGMENT_ERROR = ('The trial ended in a framework error ({reason}); the error is ours, not yours. After a prefix start, '
                 'start the next trial cold ("start":"cold") or from another prefix. ')
CONFIRM_SETTLE_S = 2.  # the episode's evaluation of the final replayed state (display cadence well below this)
CONFIRM_FAILED = ("\nThe driver's confirmation replay of trial {trial} (its whole command chain from reset, no agent) "
                  'did not reproduce the success ({reason}). This trial is a full cold start that you drive. ')
REVISION_COST = ('Your last {kind} revision took {wall_s} s wall, {turns} agent turns and {tokens} tokens (trial-failed '
                 "handoff to trial start, the driver's trial-start checks included). ")


STEP_LIMIT = 'budget:sim_steps'
STEP_LIMIT_NOTE = ("The trial ran to its task max_steps ({reason}) before the Goal held; that ended only this trial. "
                   "Raise max_steps in task.json if the motion needs more steps. ")



def stage_budget(trial):
    """Whether a trial's budget outcome ends the recon stage. The trial's own step limit (task max_steps, which the agent
    chooses) ends only that trial and goes back to the agent like a failed trial."""
    return trial['outcome']['state'] == 'budget' and trial['outcome'].get('reason') != STEP_LIMIT


def log_trial(repo, number, trial, record):
    """The driver's entry for one finished trial in the scene's log.md (rubric GEN-07), committed and recorded as a rec
    edit; the agent completes it in its own words. The outcome, step and records come from the pipeline itself."""
    outcome = trial['outcome']
    path = repo.root/'log.md'
    repo.require_clean()
    base = repo.head()
    text = path.read_text(encoding='utf-8') if path.is_file() else '# Reconstruction log\n'
    line = (f"> driver: run {outcome.get('episode_id')}; {outcome['state']}: {' '.join(str(outcome.get('reason')).split())}; "
            f"step {(outcome.get('coord') or {}).get('step')}; scene commit {base[:12]}; record {Path(record).name}"
            + (f"; prefix: {'resumed' if s.get('resumed') else 'replayed'} trial {s['from_trial']} commands 0..{s['kept_command']}"
               if 'kept_command' in (s := trial.get('segment') or {}) else '')
            + (f"; confirmation replay of trial {c['of_trial']}" if (c := trial.get('confirmation')) else ''))
    path.write_text(text.rstrip('\n')+f"\n\n## Trial {number}: {outcome['state']}\n{line}\n", encoding='utf-8')
    made = repo.commit(f'Log trial {number}', {'ARS-Tool': 'driver'})
    repo.record_event(dict(kind='edit', status='ok', base=base, commit=made['commit'], tree=made['tree'],
                           rationale=f'Log trial {number}', tool='driver', actor='driver'), made['patch'])




def episode_task(raw, scene, text, limits, *, plan_id=None, scene_file_id=None):
    """The ars.task.v2 the driver runs from the agent's task.json, within the run's episode `limits` (the agent's
    task.json budgets may lower them); a replay's actuator mapping stays in task.json."""
    own = raw.get('budgets', {})
    limits = {key: min(value, own.get(key, value)) for key, value in limits.items()}
    raw = {key: value for key, value in raw.items() if key != 'replay'}
    return dict(raw, scene=str(scene), scene_sha256=digest(scene), text=text,
        instructions=[text], roles=[dict(role='teacher', tier=2), dict(role='student', tier=3)],
        plan_id=plan_id, scene_file_id=scene_file_id, budgets=limits, terminate_on_success=True)


def collection_task(task):
    """An episode_task for teacher/student collection: its attempts run to the episode's step limit (budgets.sim_steps).
    The max_steps of the recon agent's task.json was chosen for its script, which needs no time to look or think."""
    return dict(task, max_steps=task['budgets']['sim_steps'])


def task(run, raw, scene, *, plan_id=None, scene_file_id=None, recon_tokens=None):
    limits = budgets.section(run.limits, 'episode')
    if recon_tokens is not None:limits["tokens"] = int(recon_tokens)
    # The flow's task text: human2sim's task card statement, else the task.md text (flows/*/flow.py episode_text).
    return episode_task(raw, scene, run.flow.episode_text(run, raw), limits, plan_id=plan_id, scene_file_id=scene_file_id)


def trial_success(workspace, profile):
    """(number, stage.success, accepted) of the last trial of an agent recon workspace, rebuilt from the records
    agent_trials wrote (trial-n, its candidate, task.json and the accepted file the agent wrote after it; the
    trial's own plan without one), for Pipeline.reseal. The last trial must be a final success."""
    trials = segments.trial_records(workspace)
    if not trials:raise RuntimeError('the recon workspace has no trial')
    record = read(trials[-1])
    trial = {key: value for key, value in record.items() if key != 'candidate'}
    unconfirmed = trial.get('segment') and not trial['segment'].get('refused')
    if (trial['outcome']['state'] != 'succeeded' or unconfirmed
            or (trial.get('confirmation') or {}).get('stopped')):
        raise RuntimeError(f'the last trial ({trials[-1].name}) is no final success')
    candidate, number = read(record['candidate']), int(trials[-1].stem.split('-')[1])
    binding = dict(plan_id=candidate['plan_id'], task_sha256=digest(trial['task_path']),
                   outcome_sha256=digest(trial['outcome_path']))
    success = dict(raw=read(Path(workspace)/'task.json'), trial=trial, identity=candidate['physical_identity'],
                   binding=binding, scene_sha256=candidate['task']['scene_sha256'],
                   **({'commit': candidate['commit']} if candidate.get('commit') else {}))
    accepted = dict(plan_id=binding['plan_id'])
    for path in (Path(workspace)/f'accepted-{number:04d}.json', Path(workspace)/'accepted.json'):
        if path.is_file():
            if path.stat().st_mtime >= trials[-1].stat().st_mtime:  # finalized after this trial
                accepted = dict(plan_id=read(path)['plan_id'])
            break
    return number, success, accepted





def trial_plateau(run, scene, workspace):
    """The trial loop's progress counter (information for the agent, never a stop), seeded from this workspace's
    finished trials (a resumed stage keeps it)."""
    return plateaus.Plateau([trial_score(run, read(p)) for p in segments.trial_records(workspace)
                             if not read(p).get('framework_error')])


def trial_score(run, trial, samples=None):
    """(score, gap) of a finished trial record for the plateau: stored, else the diagnostics' progress, else the
    Goal over the trial's samples ([{t_s, state}]; read from the record when not given)."""
    if 'score' in trial:return trial['score'], trial.get('gap')
    if trial['outcome']['state'] == 'succeeded':return 1., None
    if 'progress' in trial.get('diagnostics', {}).get('summary', {}):
        progress = trial['diagnostics']['summary']['progress']
        return progress['score'], progress['gap']
    if samples is None and trial.get('replay_path'):
        from ars.agent_workflows_verified.driver.replay import replay_samples
        samples = replay_samples(trial['replay_path'])
    elif samples is None and trial.get('samples_path'):
        samples = [dict(t_s=s['time_s'], state=s) for s in read_samples(trial['samples_path'])]
    witnessed = (plateaus.reward(trial['goal_results']) if 'goal_results' in trial else 0.), None
    if not samples:return witnessed  # nothing of the Goal is witnessed beyond the final Goal results, if any
    goal = run.ports.Goal.parse(read(trial['task_path'])['goal'])
    try:
        progress = diagnostics.progress(diagnostics.goals(samples, goal.to_dict(), run.ports.OnlineEvaluator(goal).evaluator))
    except Exception as error:  # noqa: BLE001 - diagnostics are evidence: their failure falls back, never ends the stage
        trial.setdefault('diagnostics_error', f'{type(error).__name__}: {error}')
        return witnessed
    return progress['score'], progress['gap']



def trial_notes(trial, revisions=(), revision=None):
    """The driver's notes on a failed agent trial for the next prompt, for every agent: the plateau status, where
    the diagnostics are when they were written, where each plan step first held, whether the physical identity
    changed since the previous trial (`revision`: this trial's candidate `revision` row, None for a trial without
    a revision before it), and what the last scene and policy-only revisions (`revisions`: the candidates'
    `revision` rows, oldest first) cost."""
    notes = PLATEAU.format(**trial['plateau']) + (
        DIAGNOSTICS.format(path=trial['diagnostics']['path']) if 'diagnostics' in trial else '') + (
        SEGMENT_ERROR.format(reason=trial['outcome']['reason']) if 'framework_error' in trial else '')
    if 'plan_steps' in trial:
        notes += PLAN_STEPS.format(steps=', '.join(f"{s['id']} {s['step']}" for s in trial['plan_steps']))
    if 'step_progress' in trial:
        notes += STEP_PROGRESS.format(**dict(trial['step_progress'], next=trial['step_progress']['next'] or 'the final Goal'),
                                      goal_score=trial['goal_score'])
    for row in trial.get('scene_errors', ()):
        notes += FELL.format(**row) + FELL_HINT[row['ground']]
    if trial.get('marks'):
        notes += MARKS.format(rows=', '.join(f"{m['label']}: step {m['step']}, command {m['command']}" for m in trial['marks']))
    if trial.get('boundaries'):
        notes += BOUNDARIES.format(rows=', '.join(f"{b['id']}: {b['step']}, {b['command']}" for b in trial['boundaries']))
    if 'available_starts' in trial:
        notes += 'Available starts (add from_trial to one): '+json.dumps(trial['available_starts'])+'. '
    if trial['outcome'].get('reason') == STEP_LIMIT:
        notes += STEP_LIMIT_NOTE.format(reason=STEP_LIMIT)
    if revision:
        notes += IDENTITY[revision['scene_changed']]
    for kind, changed in (('scene', True), ('policy-only', False)):
        last = next((r for r in reversed(revisions) if r['scene_changed'] == changed), None)
        if last:
            notes += REVISION_COST.format(kind=kind, **last)
    return notes




def step_goals(run, store, plan_id):
    """{plan step id: done_when} of a stored plan."""
    plan = run.ports.read_plan(run.ports.ProjectStore(store), plan_id)
    return {s['id']: s['done_when'] for s in plan.get('steps', ()) if s.get('done_when')}


def segment_start(run, stage, editor, workspace, raw, store, built, confirm=None):
    """(before_prompt, report) for a trial that starts from a recorded prefix: the requested `start` of `built`,
    or with `confirm` (a succeeded segment trial and its number) the confirmation replay of its whole command
    chain without the agent (D2: before_prompt returns None; the trial outcome judges it).
    report is filled by the replay; (None, None) when nothing is replayed."""
    report = {}
    try:
        if confirm is not None:
            trial, number = confirm
            journal = read(segments.journal_path(trial))
            commands, first = journal['commands'], segments.first_command(journal)
            prepared = dict(from_trial=number, first=first, at_command=len(commands)-1, commands=commands[first:],
                            samples_path=trial['samples_path'], held={r['id']: r['step'] for r in trial.get('plan_steps', ())
                                                                      if r['step'] is not None})
        elif (start := segments.parse_start(built['start'])) is not None:
            prepared = segments.prepare(workspace, start, raw['goal'],
                                        step_goals(run, store, built['plan_id']), lambda plan_id: step_goals(run, store, plan_id))
            if prepared['checkpoint'] is None:
                raise ValueError('no retained checkpoint at this boundary. Available starts: '+json.dumps(prepared['available']))
        else:
            return None, None
        goals = step_goals(run, store, built['plan_id']) if prepared['held'] else {}
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise ValueError(f'trial start refused: {error}') from error

    async def run_prefix():
        if confirm is None and prepared.get('checkpoint'):
            try:
                report.update(await segments.resume(editor.startup.episode, prepared))
                start = built['start']
                at = (f"mark {start['at_mark']}" if 'at_mark' in start else f"plan step {start['at_goal']}" if 'at_goal' in start
                      else f"checkpoint {start['at_checkpoint']}" if 'at_checkpoint' in start else f"command {start['at_command']}")
                return RESUMED.format(at=at, **report) + SEGMENT_GO
            except ConnectionError as error:
                report['restore_error'] = str(error)
                raise
            except ValueError as error:  # refused before anything changed: replay the prefix
                report['resume_refused'] = str(error)
        source = read_samples(prepared['samples_path'])
        spec = workspace/'robot_spec.json'
        robots = ({r['scene']['name'] for r in read(spec)['robots']} if spec.is_file() else set()) | {
            r['instance'] for r in source[0].get('model_robots', ())}
        episode = editor.startup.episode
        report.update(await segments.replay(editor.service.tools.bridge, prepared, robots=robots,
            source_samples=source, step_goals={i: goals[i] for i in prepared['held'] if i in goals},
            evaluator=lambda goal: run.ports.OnlineEvaluator(run.ports.Goal.parse(goal)).evaluator,
            command_class=lambda name: run.ports.command_class('command', dict(name=name)), check=stage.check,
            active=lambda: episode.active, goal=raw['goal'], judged=episode.replay_evidence,
            limit_command=episode.limit_replay))
        if report['diagnostic_errors']:
            raise ValueError(str(report['diagnostic_errors']))
        if confirm is not None:
            # The worker's trial judges every publish: wait until it has judged the state after the last command.
            deadline = time.monotonic() + CONFIRM_SETTLE_S
            while episode.active and time.monotonic() < deadline:
                if episode.evaluated_step >= report['kept_step']:
                    await asyncio.sleep(CONFIRM_SETTLE_S/4)
                    break
                await asyncio.sleep(.05)
            if episode.active:  # the chain ran out without the success that ends the episode
                episode.request_revision(episode.id, 'confirmation replay ended without success')
            return None
        text = SEGMENT.format(**report, motion=segments.motion(report))
        if found := report['diverged']:
            text += SEGMENT_DIVERGED.format(**{**found, 'detail': found.get('detail') or
                f"recorded {found['recorded']}, replayed {found['replayed']}"}, mismatched_count=report['mismatched_count'])
        if report['not_held']:
            text += SEGMENT_NOT_HELD.format(steps=', '.join(report['not_held']), from_trial=report['from_trial'])
        if report['plan_steps']:
            text += SEGMENT_STEPS.format(rows=', '.join(f"{r['id']} {r['source']} -> {r['replay']}" for r in report['plan_steps']))
        return text + SEGMENT_GO

    async def before_prompt():
        try:
            return await run_prefix()
        except (BudgetLimit, BlockedHandoff):
            raise
        except Exception as error:
            reason = f'prefix replay: {type(error).__name__}: {error}'
            report['error'] = reason
            episode = editor.startup.episode
            if episode.active:await episode.finish('error', reason, episode.coord(), episode.usage())
            return None
    return before_prompt, report


def plan_steps(run, trial, store, plan_id, samples):
    """Write each plan step's first trial step at which its done_when held (None: never) into the trial record.
    Evidence for the next prompt, not a gate: a failure is recorded as plan_steps_error."""
    try:
        plan = run.ports.read_plan(run.ports.ProjectStore(store), plan_id)
        rows = [dict(name=s['id'], goal=s['done_when']) for s in plan.get('steps', ()) if s.get('done_when')]
        states = [s['state'] for s in samples]
        trial['plan_steps'] = [dict(id=m['name'], step=None if m['sample'] is None else states[m['sample']]['step'])
                               for m in run.ports.goal_moments(rows, states)]
    except Exception as error:  # noqa: BLE001 - any failure of the evidence builder is reported, not raised
        trial['plan_steps_error'] = f'{type(error).__name__}: {error}'


def plateau_add(run, plateau, trial, samples=None, store=None, plan_id=None):
    """The trial's plateau score and gap: its progress along the ordered plan steps when it has them
    (step_progress), else the final Goal's (trial_score), which stays in goal_score and goal_gap."""
    trial['goal_score'], trial['goal_gap'] = trial['score'], trial['gap'] = trial_score(run, trial, samples)
    if store and trial.get('plan_steps') and samples and trial['outcome']['state'] != 'succeeded':
        try:
            trial['step_progress'] = step_progress(run, trial, store, plan_id, samples)
            trial['score'], trial['gap'] = trial['step_progress']['score'], trial['step_progress']['gap']
        except Exception as error:  # noqa: BLE001 - evidence: a failure falls back to the final Goal's score
            trial['progress_error'] = f'{type(error).__name__}: {error}'
    trial['plateau'] = plateau.add(trial['score'], trial['gap'])


def step_progress(run, trial, store, plan_id, samples):
    """How far a trial got along the ordered plan steps: the steps reached in order (trial['plan_steps'], each
    first held no earlier than the one before) plus the next step's best reward over the trial, over the steps and
    the final Goal as a last step, so reaching step 6 of 9 beats step 2 whatever the final Goal's reward. The next
    step is judged on its scored parts (diagnostics.scored_parts: keep conditions are no progress) and its gap is
    the trial's gap; after the last step the final Goal is next (goal_score, goal_gap)."""
    steps, reached, last = trial['plan_steps'], 0, -1
    for row in steps:
        if row['step'] is None or row['step'] < last:
            break
        reached, last = reached + 1, row['step']
    if reached < len(steps):
        done_when = step_goals(run, store, plan_id)[steps[reached]['id']]
        goal = run.ports.Goal.parse(diagnostics.joined(diagnostics.scored_parts(done_when) or [done_when]))
        measure = diagnostics.progress(diagnostics.goals(samples, goal.to_dict(), run.ports.OnlineEvaluator(goal).evaluator))
        step, reward, gap = steps[reached]['id'], measure['score'], measure['gap']
    else:
        step, reward, gap = None, trial['goal_score'], trial['goal_gap']
    return dict(steps=len(steps), reached=reached, next=step, next_reward=reward, gap=gap,
                score=round((reached + reward) / (len(steps) + 1), 9))


def falls(trial, scene, samples):
    """Scene errors for bodies that fell far below every support (diagnostics.falls) as trial['scene_errors'],
    so a trial a fall spoiled is reported, not silently lost; a failure is recorded as falls_error."""
    try:
        from ars.base.contracts.scene.config import implicit_ground_height
        ground = implicit_ground_height(read(scene/'scene.json'))
        rows = diagnostics.falls(samples, ground)
    except Exception as error:  # noqa: BLE001 - any failure of the evidence builder is reported, not raised
        trial['falls_error'] = f'{type(error).__name__}: {error}'
        return
    if rows:
        trial['scene_errors'] = [dict(row, error='fell below every support', ground=ground is not None) for row in rows]


def health_diagnostic(run, stage, trial):
    """An INVALID health grade never voids the trial (rubric v2: no requirement blocks; PHY-09 and EFF-01 warn at the
    seal). It is recorded in the trial record; every flag but NONFINITE is also a framework diagnostic: penetration,
    cloth blow-up, speed and overflow limits are our bar, not the agent's. NONFINITE state is the
    scene's (EFF-01, a warning card). trial_state (the Outcome state: succeeded/failed) tells a sealed trial's bug
    from an abandoned attempt's."""
    health = trial.get('health') or {}
    if health.get('severity') != 'INVALID':return
    row = dict(kind='health', flags=sorted(health.get('flags') or ()), first_failure=health.get('first_failure'),
               outcome=trial['outcome'].get('episode_id'), trial_state=trial['outcome'].get('state'))
    trial.setdefault('framework_diagnostics', []).append(row)
    if set(row['flags']) - {'NONFINITE'}:
        run.framework_bug(stage, 'health', ', '.join(row['flags']), first_failure=row['first_failure'],
                           episode_id=row['outcome'], trial_state=row['trial_state'])


def diagnose(run, trial, robots, samples, *, contacts=None, contacts_reason=None, recording=None, mapping=None):
    """Write the trial's generic diagnostics next to its Outcome; the trial record keeps the path and summary.
    Diagnostics are evidence, not a gate: a failure is recorded as diagnostics_error and the trial loop goes on."""
    try:
        goal = run.ports.Goal.parse(read(trial['task_path'])['goal'])
        comparisons = read(trial['comparisons_path']) if trial.get('comparisons_path') else ()
        result = diagnostics.diagnose(samples, goal.to_dict(), run.ports.OnlineEvaluator(goal).evaluator, robots,
            contacts_per_sample=contacts, contacts_reason=contacts_reason, recording=recording, mapping=mapping,
            comparisons=comparisons)
        outcome = Path(trial['outcome_path'])
        path = outcome.with_name(outcome.name.replace('-outcome.json', '-diagnostics.json'))
        write(path, result)
    except Exception as error:  # noqa: BLE001 - any failure of the evidence builder is reported, not raised
        trial['diagnostics_error'] = f'{type(error).__name__}: {error}'
        return
    trial['diagnostics'] = dict(path=str(path), sha256=digest(path), summary=result['summary'])


async def trial_start(run, stage, scene, commit, physical_identity, checked):
    """The driver's TRIAL_START check of a committed candidate, before every trial (agent and replay):
    (rows that did not pass, the candidate's check fields); the trial runs either way and records them. Same
    physical identity as a full check run (`checked`: identity -> commit, updated here): its physical verdicts
    stand and only the modules of the items that read anything else run again (Session.trial_start_reusable). A module without verdicts, an unset threshold or a checker crash is
    the framework's: recorded as a diagnostic, not a row."""
    from ars.base.process.stability import StabilityWatch, outcome
    from ars.base.contracts.render.camera import camera_size_problems
    from ars.agent_workflows_verified.scene_tools.final_video import scene_cameras
    path = scene/'scene.json'
    cameras = scene_cameras(read(path), getattr(run.ports, 'load_project', None), path)
    if problems := list(camera_size_problems(cameras)):
        return [dict(id='VIS-09', target='scene', verdict='fail', reason=why) for why in problems], {}
    watch = StabilityWatch.for_repo(run.ports.SceneRepo.open(scene/'scene.json'))
    status = await asyncio.to_thread(watch.wait)
    reuse = checked.get(physical_identity)
    modules = run.agent.trial_start_modules() if reuse is None else run.agent.trial_start_reusable()[1]
    started, ran = time.monotonic(), True
    if modules:
        try:
            await stage.command(*run.agent.checks_command(), '--scene', scene,
                '--only', ','.join(modules), '--phase', 'pre-trial', '--no-scorecard', '--reuse')
        except RuntimeError as error:  # the check run failed: a framework error, not a refusal
            ran = False
            run.framework_bug(stage, 'trial-start checks', error, commit=commit)
    checks = dict(trial_start_checks_s=round(time.monotonic()-started, 3),
                  **({'trial_start_checks_reused_from': reuse} if reuse else {}))
    if reuse is None and ran:
        checked[physical_identity] = commit
    refused = run.agent.trial_refusal(scene, commit, reuse_from=reuse)
    if framework := [r for r in refused if human2sim.framework_error(r)]:
        checks['framework_diagnostics'] = framework
        for row in framework:
            run.framework_bug(stage, 'trial-start checks', human2sim.reason_text(row), item=row['id'], commit=commit)
    rest, reason = outcome(status)
    if reason and not any(r.get('reason') == reason for r in refused):
        refused.append(dict(id='PHY-02b', target='scene', verdict=rest, reason=reason))
    return [r for r in refused if not human2sim.framework_error(r)], checks


async def agent_trials(run, stage, editor, session, workspace, scene, store, built):
    """The agent trial loop from the build handoff `built` until a trial succeeds and the agent finalizes it: each
    candidate is checked (trial_start), reloaded, and run cold or from a recorded prefix; a failed trial goes back to
    the agent with the driver's notes. No check refuses a candidate (rubric v2: HUM-18 warns at the seal). Returns
    (task.json, trial, accepted)."""
    attempt = len(segments.trial_records(workspace))
    if 'start' not in built:
        revised = workspace/f'candidate-{attempt:04d}-ready.json'
        built = await editor.handoff(session, 'Trial start missing. '+START_CHOICE, revised, fields=('plan_id','start'))
    plateau = trial_plateau(run, scene, workspace)
    task_idle = start_idle = 0
    candidates = [read(p) for p in sorted(workspace.glob('candidate-[0-9][0-9][0-9][0-9].json'))]
    previous = candidates[-1].get('physical_identity') if candidates else None
    revisions = [c['revision'] for c in candidates if 'revision' in c]
    # physical identity -> commit of its full trial-start check run; start (time, usage) and cost of a revision
    checked, since, revision = {}, None, None
    confirm, confirm_failed = None, ''  # (succeeded segment trial, its number) awaiting the D2 confirmation replay
    fresh_worker = False
    while True:
        stage.check()
        loaded, start_idle = await flush_edits(stage, editor, session, start_idle)
        if not loaded:
            continue
        raw = read(workspace/'task.json')
        commit = run.ports.SceneRepo.open(scene/'scene.json').head()
        physical_identity = run.ports.evidence_identity(run.ports.SceneRepo.open(scene/'scene.json'), commit,
                                              workspace/f'identity-{attempt:04d}-before', live_sources=True)
        rows, checks = await trial_start(run, stage, scene, commit, physical_identity, checked)
        if rows:  # recorded on the candidate and told to the agent; framework requirements never refuse a trial
            checks['trial_start_rows'] = rows
        os.environ['ARS_AGENT_PLAN_ID'] = built['plan_id']
        editor.lease_ready.clear()
        await reload(run, stage, editor, 'trial-', reuse=not fresh_worker)
        fresh_worker = False
        await editor.ready()
        trial_task = task(run, raw, scene/'scene.json', plan_id=built['plan_id'],
            recon_tokens=stage.caps['tokens'] - stage.usage()['tokens'])
        if since:  # the agent's revision since the last trial-failed handoff, the checks included
            usage = stage.usage()
            revision = dict(wall_s=round(usage['wall_s']-since[1]['wall_s'], 1), tokens=usage['tokens']-since[1]['tokens'],
                            turns=usage['turns']-since[1]['turns'], scene_changed=physical_identity != previous)
            revisions.append(revision)
            since = None
        try:
            before_prompt, segment = segment_start(run, stage, editor, workspace, raw, store, built, confirm)
        except ValueError as error:
            if confirm is not None:
                confirm_failed = CONFIRM_FAILED.format(trial=confirm[1], reason=error)
                confirm, built = None, dict(built, start='cold')
                continue
            revised = workspace/f'candidate-{attempt:04d}-ready.json'
            reason = reject(revised, error) if revised.is_file() else str(error)
            built = await editor.handoff(session, reason+' '+START_CHOICE, revised, fields=('plan_id','start'))
            continue
        candidate = workspace/f'candidate-{attempt:04d}.json'
        write(candidate, dict(commit=commit, task=trial_task, plan_id=built['plan_id'], physical_identity=physical_identity,
                              **checks, **({'revision': revision} if revision else {}),
                              **({'start': built['start']} if confirm is None else {}),
                              **({'confirms_trial': confirm[1]} if confirm else {})))
        previous = physical_identity
        try:
            trial = await editor.rollout(trial_task, session=session, trial_prompt=lambda run_id: run.agent.event('trial-start',
                scene_revision=commit, plan_id=built['plan_id'], run_id=run_id, budgets=budget_text(trial_task['budgets']))
                + ('\nCold start.' if before_prompt is None else '') + (TRIAL_START_ROWS.format(rows=json.dumps(rows)) if rows else '') + confirm_failed,
                before_prompt=before_prompt)
        except run.ports.TaskError as error:  # load_task at the episode start: the agent's task.json
            task_idle = await repair_task(stage, editor, session, workspace, task_idle,
                'The trial did not start because task.json does not load as the episode task', str(error))
            continue
        if segment and 'restore_error' in segment:
            await infra_retry(run, stage, 'checkpoint restore', segment['restore_error'], trial=attempt+1,
                              outcome_path=trial['outcome_path'])
            fresh_worker = True
            continue
        if segment is not None:
            trial['confirmation' if confirm else 'segment'] = dict(segment, **({'of_trial': confirm[1]} if confirm else {}))
        if (trial.get('segment') or {}).get('resumed'):
            segments.compose(workspace, trial)
        trial['saves'] = segments.saves(trial)
        samples = ([dict(t_s=s['time_s'], state=s) for s in read_samples(trial['samples_path'])]
                   if 'samples_path' in trial else None)
        if samples:
            spec = workspace/'robot_spec.json'
            cpath = Path(trial['samples_path']).with_name(Path(trial['samples_path']).name.replace('-samples.npz', '-contacts.json'))
            trial_contacts = read(cpath) if cpath.is_file() else None
            if trial_contacts is not None and len(trial_contacts) != len(samples):
                trial_contacts = None
            await asyncio.to_thread(diagnose, run, trial, read(spec)['robots'] if spec.is_file() else [], samples, contacts=trial_contacts)
            if store:
                await asyncio.to_thread(plan_steps, run, trial, store, built['plan_id'], samples)
            await asyncio.to_thread(falls, trial, scene, samples)
        trial['available_starts'] = []
        if samples and (trial.get('saves') or trial.get('plan_steps')):
            try:
                commands = read(segments.journal_path(trial))
                trial['boundaries'] = segments.boundaries(trial, commands)
                trial['available_starts'] = segments.available_starts(trial, commands)
            except (OSError, ValueError, KeyError, TypeError) as error:
                trial['boundaries_error'] = f'{type(error).__name__}: {error}'
        if not confirm:  # a confirmation replay is the driver's, not an agent attempt (plateau D3)
            plateau_add(run, plateau, trial, samples, store, built['plan_id'])
        health_diagnostic(run, stage, trial)
        write(workspace/f'trial-{attempt:04d}.json', dict(candidate=str(candidate), **trial))
        changed = ('scene changed during physical trial' if digest(scene/'scene.json') != trial_task['scene_sha256']
                   or run.ports.SceneRepo.open(scene/'scene.json').head() != commit else
                   'task changed during physical trial' if read(workspace/'task.json') != raw else None)
        if changed:  # the trial's records do not bind it: a driver error; the trial runs again on the committed HEAD
            trial['framework_error'] = changed
            write(workspace/f'trial-{attempt:04d}.json', dict(candidate=str(candidate), **trial))
            await infra_retry(run, stage, 'trial records', changed, trial=attempt+1)
            attempt += 1
            continue
        await asyncio.to_thread(log_trial, run.ports.SceneRepo.open(scene/'scene.json'), attempt+1, trial,
                                workspace/f'trial-{attempt:04d}.json')
        # Scene writes persist the live object joints as initial_joints; return to the committed start state so
        # the trial's end state (an opened drawer, a closed lid) never becomes the next candidate's start.
        editor.lease_ready.clear()
        await reload(run, stage, editor, 'trial-end-', reuse=True)
        await editor.ready()
        succeeded = trial['outcome']['state'] == 'succeeded'
        if trial['outcome']['state'] != 'error':stage.infra_retries = 0
        if confirm:  # A successful replay counts as the trial.
            if succeeded:break
            if stage_budget(trial):raise BudgetLimit(trial['outcome']['reason'])
            confirm_failed = CONFIRM_FAILED.format(trial=confirm[1], reason=trial['outcome'].get('reason'))
            confirm, built = None, dict(built, start='cold')
            attempt += 1
            continue
        confirm_failed = ''
        if succeeded and trial.get('segment') and not trial['segment'].get('refused'):
            confirm = (trial, attempt+1)
            attempt += 1
            continue
        if succeeded:break
        if stage_budget(trial):raise BudgetLimit(trial['outcome']['reason'])
        if trial['outcome']['state'] not in ('failed', 'budget'):
            # An Outcome state the trial loop does not know (e.g. error): the driver's, retried without the agent.
            trial['framework_error'] = 'feasibility trial: '+str(trial['outcome']['reason'])
            write(workspace/f'trial-{attempt:04d}.json', dict(candidate=str(candidate), **trial))
            if 'worker_exit' not in trial and (not trial.get('segment') or trial['segment'].get('refused')):
                await infra_retry(run, stage, 'trial outcome', trial['framework_error'], trial=attempt+1)
                attempt += 1
                continue
            run.framework_bug(stage, 'worker exit' if 'worker_exit' in trial else 'segment trial', trial['framework_error'],
                               trial=attempt+1, **trial.get('worker_exit', {}))  # a dead worker or a failing prefix: the agent's
        stage.check()
        attempt += 1
        revised = workspace/f'candidate-{attempt:04d}-ready.json'
        notes = trial_notes(trial, revisions, revision)
        since, revision = (time.monotonic(), stage.usage()), None
        built = await editor.handoff(session, run.agent.event('trial-failed', records=json.dumps(trial), revised=revised,
                                                               driver_notes=notes,
                                                               knowledge=run.agent.knowledge_pointer(scene, trial)),
                                     revised, fields=('plan_id','start'))
    binding = dict(plan_id=built['plan_id'], task_sha256=digest(trial['task_path']),
                   outcome_sha256=digest(trial['outcome_path']))
    stage.success = dict(raw=raw, trial=trial, identity=physical_identity, binding=binding,
                         scene_sha256=trial_task['scene_sha256'], commit=commit)
    start_final_video(run, stage, scene, trial)  # renders while the agent finalizes
    final = workspace/'accepted.json'
    if final.exists():
        final = workspace/f'accepted-{attempt:04d}.json'
    accepted = await editor.handoff(session, run.agent.event('trial-succeeded', trial=trial,
        store=store, binding=json.dumps(binding), final=final, samples=trial.get('samples_path')), final, fields=('plan_id',))
    await bind_trial(run, stage, workspace, scene, store, accepted, stage.success)
    return raw, trial, accepted
