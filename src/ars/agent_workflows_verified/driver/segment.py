"""Segment trials: a trial may start by the driver replaying a recorded
trial's command prefix on the current scene revision, through the robot channel, before the agent acts. The run is
still one full physical trial from reset with the F1 evaluator on; only the prefix commands come from the record.

A replay is good when it meets the agent's own success conditions. A prefix replay sends every
prefix command and is good when each plan step that held before the boundary in the source has held again (its
done_when) by the boundary, in any order and at any step; the agent continues from its end either way and is told
which steps did not hold. The confirmation replay of a prefixed success sends the whole chain and passes when the
trial succeeds. Agreement with the record is information only: the report keeps the first difference (a command
outcome, a plan step held more than LATCH_SLACK_STEPS late or out of the source order, a Goal leaf holding in one run
and not in the other for more than LATCH_SLACK_STEPS, a non-robot body whose motion since the start differs by more
than POSITION_M or ROTATION_RAD), the commands with another outcome and the drift per scene entity. The prefix re-sends
commands, not states: contact-rich prefixes can diverge, more so on CUDA without deterministic mode.
Commands the record shows REJECTED had no effect there and are not sent.

When the source trial saved a checkpoint exactly at the boundary (a worker with boundary checkpoints saves at each
ars_trial_mark and settled Goal, app.runtime.session.segments), the trial resumes from it instead (resume): the restore
refuses another physics identity or a corrupt save, and the prefix is then replayed as above. A resumed trial is judged
and recorded as a replay of the prefix would be: its samples and command journal (compose) hold the source chain up
to the boundary in front of its own.
"""
import math
import time
import uuid
from pathlib import Path

AT = ('at_command', 'at_goal', 'at_mark', 'at_checkpoint')
REQUEST_PREFIX = 'segment-'  # request_id prefix of the driver's replayed commands: they never count as agent commands
# Report drift for every non-robot body. GPU replay is not bit-reproducible.
POSITION_M, ROTATION_RAD = .025, .4
LATCH_SLACK_STEPS = 100  # late plan steps and Goal leaf disagreement; S1 plan steps held within 45 steps of the source
MISMATCH_ROWS = 20  # commands with another outcome a replay report lists (it counts them all)


def trial_records(workspace):
    """The trial-nnnn.json records of a recon workspace, in trial order. The workspace holds other trial-*.json files
    that are no trial record (trial-plan.json, the plan selection the driver asks for after a refused start)."""
    return sorted(Path(workspace).glob('trial-[0-9][0-9][0-9][0-9].json'))


def parse_start(value):
    """The `start` request of a candidate handoff: "cold" (the committed scene's initial state: None, nothing to
    restore or replay) or {from_trial, at_command | at_goal | at_mark | at_checkpoint}; ValueError says why not. Every
    reader of a handoff start (the trial driver, the blind task-text review) parses it here."""
    if value == 'cold':
        return None
    if not isinstance(value, dict):
        raise ValueError('start must be "cold" or an object {from_trial, ' + ' | '.join(AT) + '}')
    if unknown := set(value) - {'from_trial', *AT}:
        raise ValueError('start has unknown fields '+', '.join(sorted(unknown)))
    trial = value.get('from_trial')
    if type(trial) is not int or trial < 1:
        raise ValueError('start.from_trial must be a trial number (1 or more)')
    if len(set(value) & set(AT)) != 1:
        raise ValueError('start needs exactly one of '+', '.join(AT))
    if 'at_command' in value and (type(value['at_command']) is not int or value['at_command'] < 0):
        raise ValueError('start.at_command must be a command index (0 or more)')
    for key, what in (('at_goal', 'a plan step id'), ('at_mark', 'a mark label'), ('at_checkpoint', 'a checkpoint label')):
        if key in value and (not isinstance(value[key], str) or not value[key]):
            raise ValueError(f'start.{key} must be {what}')
    return dict(value)


def journal_path(trial):
    outcome = Path(trial['outcome_path'])
    return outcome.with_name(outcome.name.replace('-outcome.json', '-commands.json'))


def first_command(journal):
    """Journal index of the trial's own first command. A trial reload resets the worker in place, so the journal
    of one worker also holds the commands before the trial: earlier trials, the agent's turns between them and the
    driver's scene carry and reset."""
    return journal['start']['sequence'] if journal.get('start') else 0


def boundaries(trial, journal):
    """[{id, step, command}] per plan step that held in `trial` (its plan_steps): the first own command of the trial
    that starts at or after that step, the boundary an `at_goal` start resolves to (command None: no command after
    it). Command indices are journal indices, like ars_trial_mark's."""
    commands, out = journal['commands'], []
    own = range(first_command(journal), len(commands))
    for row in trial.get('plan_steps', ()):
        if row['step'] is None:
            continue
        index = next((i for i in own if commands[i]['before']['step'] >= row['step']), None)
        out.append(dict(id=row['id'], step=row['step'], command=index))
    return out


def available_starts(trial, journal):
    saved = {(s['command'], s['step']) for s in trial.get('saves', ()) if Path(s['path']).is_file()}
    first = first_command(journal)
    commands = {i for i, row in enumerate(journal['commands']) if i >= first and (i+1, row['after']['step']) in saved}
    return ([dict(at_mark=m['label']) for m in trial.get('marks', ())
             if m['command'] > first and (m['command'], m['step']) in saved] +
            [dict(at_goal=b['id']) for b in boundaries(trial, journal)
             if b['command'] is not None and b['command']-1 in commands] +
            [dict(at_command=i) for i in sorted(commands)] +
            [dict(at_checkpoint=s['label']) for s in trial.get('saves', ())
             if s['label'].startswith('goal:') and Path(s['path']).is_file()])


def prepare(workspace, start, goal, plan_steps, read_steps):
    """What to replay for a valid `start`: {from_trial, first, at_command, commands, source, samples_path, held}, with
    commands the source trial's own journal rows first..at_command (first_command); ValueError says why the trial
    cannot use this start. The source trial's record and journal must exist, its task Goal must equal
    `goal`, and each plan step that held before the boundary must keep its condition: `plan_steps` is the current
    plan's {id: done_when}, `read_steps(plan_id)` gives the source plan's."""
    from ars.agent_workflows_verified.driver.stage import read
    path = Path(workspace)/f"trial-{start['from_trial']-1:04d}.json"
    if not path.is_file():
        raise ValueError(f"trial {start['from_trial']} has no record")
    trial = read(path)
    if not trial.get("samples_path"):
        raise ValueError(f"trial {start['from_trial']} has no samples (its worker exited)")
    journal = journal_path(trial)
    if not journal.is_file():
        raise ValueError(f'trial {start["from_trial"]} has no command journal {journal.name}')
    journal = read(journal)
    commands, first = journal['commands'], first_command(journal)
    if read(trial['task_path'])['goal'] != goal:
        raise ValueError(f"the task Goal changed since trial {start['from_trial']}")
    if 'at_checkpoint' in start:
        found = next((s for s in trial.get('saves', ()) if s['label'] == start['at_checkpoint'] and Path(s['path']).is_file()), None)
        if found is None:raise ValueError(f"no retained checkpoint named {start['at_checkpoint']} in trial {start['from_trial']}")
        last = found['command'] - 1
    elif 'at_goal' in start:
        found = next((b for b in boundaries(trial, journal) if b['id'] == start['at_goal']), None)
        if found is None or found['command'] is None:
            raise ValueError(f"plan step {start['at_goal']} has no boundary in trial {start['from_trial']}")
        last = found['command'] - 1
    elif 'at_mark' in start:
        found = next((m for m in trial.get('marks', ()) if m['label'] == start['at_mark']), None)
        if found is None:
            known = ', '.join(m['label'] for m in trial.get('marks', ())) or 'none'
            raise ValueError(f"trial {start['from_trial']} has no mark {start['at_mark']} (marks: {known})")
        last = found['command'] - 1
    else:
        last = start['at_command']
    initial = 'at_checkpoint' in start and last == first-1
    if not initial and not first <= last < len(commands):
        raise ValueError(f"trial {start['from_trial']} has commands {first}..{len(commands)-1}")
    step = found['step'] if 'at_mark' in start or 'at_checkpoint' in start else commands[last]['after']['step']
    held = {r['id']: r['step'] for r in trial.get('plan_steps', ()) if r['step'] is not None and r['step'] <= step}
    source = read_steps(read(trial['candidate'])['plan_id']) if held else {}
    if changed := [i for i in held if i not in plan_steps or plan_steps[i] != source.get(i)]:
        raise ValueError('plan steps that held before the boundary changed: '+', '.join(changed))
    if 'at_checkpoint' in start:
        saved = found
    else:
        saved = next((r for r in trial.get('saves', ()) if r['command'] == last+1 and r['step'] == step and Path(r['path']).is_file()), None)
    prefix = commands[first:last+1]
    if saved:prefix = prefix_through(prefix, step)
    return dict(from_trial=start['from_trial'], first=first, at_command=last, commands=prefix,
                available=available_starts(trial, journal), source=str(path), samples_path=trial.get('samples_path'), held=held, checkpoint=saved)


def saves(trial):
    """[{label, command, step, path, bytes}] of the boundary checkpoints `trial` saved and kept (its outcome's checkpoints
    rows; the editor evicts all but its marks' and the newest few), `command` the journal index of the command after
    the save (like a mark's), for a later resume at that boundary."""
    rows = trial['outcome'].get('checkpoints')
    if not isinstance(rows, list):
        return []  # none, or pruned
    index = command_index(trial)
    return [dict(label=r.get('description', r['label']) if r['label'].startswith('goal:') else r['label'],
                 command=index(r['receipt_count']), step=r['step'], bytes=r['bytes'],
                 path=str(Path(r['root'])/'blobs'/(r['checkpoint_id']+'.npz')))
            for r in rows if 'error' not in r and 'checkpoint_id' in r and 'root' in r and not r.get('evicted')]


def command_index(trial):
    """Worker receipt count -> journal index of the trial's command chain: the same number, except in a resumed trial,
    whose journal compose() rebuilt (the source chain up to the boundary, then its own commands)."""
    resumed = (trial.get('segment') or {}).get('resumed')
    if not resumed:
        return lambda count: count
    own = resumed['own_sequences']
    return lambda count: resumed['prefix'] + sum(1 for s in own if s < count)


def prefix_through(rows, step):
    if rows and rows[-1]['after']['step'] > step:
        last = rows[-1]
        return rows[:-1] + [dict(last, after=dict(last['after'], step=step), replay_steps=step-last['before']['step'])]
    return rows


def compose(workspace, trial):
    """A resumed trial's command journal and marks as the replayed trial's would be: the source trial's chain up to the
    boundary in front of its own commands (without the checkpoint_restore), its marks renumbered to that journal."""
    from ars.agent_workflows_verified.driver.stage import read, write
    report = trial['segment']
    source = read(journal_path(read(Path(workspace)/f"trial-{report['from_trial']-1:04d}.json")))
    prefix = source['commands'][report['first_command']:report['requested_command']+1]
    prefix = prefix_through(prefix, report['kept_step'])
    path = journal_path(trial)
    journal = read(path)
    own = [r for r in journal['commands'][first_command(journal):] if r['command']['name'] != 'checkpoint_restore']
    report['resumed'].update(prefix=len(prefix), own_sequences=[r['sequence'] for r in own])
    index = command_index(trial)
    trial['marks'] = [dict(m, command=index(m['command'])) for m in trial.get('marks', ())]
    write(path, dict(journal, start=dict(source.get('start') or {}, sequence=0), commands=prefix+own,
                resumed=dict(from_trial=report['from_trial'], at_command=report['requested_command'],
                             checkpoint=report['resumed']['checkpoint'])))


async def resume(episode, prepared):
    """Resume the running trial from the source trial's checkpoint at the boundary (Episode.resume: the worker trial
    takes the source samples up to it, then the checkpoint is restored); the report, in replay()'s form, with
    `resumed`. ValueError when refused (another physics identity, a corrupt or missing save): nothing changed and the
    caller replays the prefix instead."""
    started = time.monotonic()
    saved = prepared['checkpoint']
    receipt = await episode.resume(saved['path'], prepared['samples_path'], saved['step'])
    held = prepared['held']
    return dict(from_trial=prepared['from_trial'], first_command=prepared['first'], requested_command=prepared['at_command'],
                kept_command=prepared['at_command'], kept_step=receipt['step'], skipped_queries=0, skipped_rejected=0,
                episode_ended=False, plan_steps=[dict(id=i, source=s, replay=s) for i, s in held.items()], not_held=[],
                diverged=None, mismatched=[], mismatched_count=0, max_object_position_m=None, max_object_rotation_rad=None,
                exceeded=None, object_drift={}, replay_s=round(time.monotonic()-started, 3),
                resumed=dict(checkpoint=saved['path'], label=saved['label'], bytes=saved['bytes'],
                             restore_s=round(receipt['restore_s'], 3)))


def _angle(a, b):
    """Rotation angle (rad) between unit quaternions a and b (x, y, z, w)."""
    dot = abs(sum(x*y for x, y in zip(a, b)))
    return 2*math.acos(min(1., dot))


def _relative(q0, q):
    """Quaternion q0^-1 q (x, y, z, w)."""
    x0, y0, z0, w0 = -q0[0], -q0[1], -q0[2], q0[3]
    x, y, z, w = q
    return (w0*x + x0*w + y0*z - z0*y, w0*y - x0*z + y0*w + z0*x, w0*z + x0*y - y0*x + z0*w, w0*w - x0*x - y0*y - z0*z)


def goal_leaves(goal):
    """{label: leaf} of a Goal dict's measured predicates, labelled as the evaluator labels them (goal.2, goal.3.0)."""
    out, todo = {}, [('goal', goal)]
    while todo:
        label, g = todo.pop()
        if 'of' in g:
            todo.extend((f'{label}.{i}', c) for i, c in enumerate(g['of']))
        else:
            out[label] = g
    return dict(sorted(out.items()))


def _band(leaf):
    if 'lower' in leaf and 'upper' not in leaf:return f">= {leaf['lower']}"
    if 'upper' in leaf and 'lower' not in leaf:return f"<= {leaf['upper']}"
    if 'lower' in leaf:
        return f"[{leaf['lower']}, {leaf['upper']}]"
    if 'position_tolerance' in leaf:
        return f"within {leaf['position_tolerance']} m, {leaf['angle_tolerance']} rad"
    return f"<= {leaf.get('threshold')}"


def _measured(verdict):
    return ', '.join(f"{k.split('.', 1)[-1]} {v:.4g}" for k, v in verdict.metrics.items()
                     if isinstance(v, float)) or 'no value'


def drift(robots, start, state, source_start, source):
    """{scene entity: (position m, rotation rad)}, the largest difference over its bodies between the motion since the
    start in `state` and in the `source` sample, for every entity but the `robots`: entities a revision moved compare
    by displacement, not by absolute pose."""
    names = [{n: i for i, n in enumerate(s['body_names'])} for s in (start, state, source_start, source)]
    out = {}
    for name in set(names[0]) & set(names[1]) & set(names[2]) & set(names[3]):
        entity = name.split('/', 1)[0]
        if entity in robots:
            continue
        a0, a, b0, b = (s['body_q'][n[name]] for s, n in zip((start, state, source_start, source), names))
        position = math.dist([p - p0 for p, p0 in zip(a[:3], a0[:3])], [p - p0 for p, p0 in zip(b[:3], b0[:3])])
        rotation = _angle(_relative(a0[3:], a[3:]), _relative(b0[3:], b[3:]))
        p, r = out.get(entity, (0., 0.))
        out[entity] = (max(p, position), max(r, rotation))
    return out


def motion(report):
    """The replay report's body motion, as the prefix prompt says it."""
    if not report['object_drift']:
        return 'body motion not compared (no non-robot body)'
    text = (f"non-robot body motion within {report['max_object_position_m']} m and {report['max_object_rotation_rad']} rad "
            'of the record')
    if found := report['exceeded']:
        text += (f", first beyond {POSITION_M} m or {ROTATION_RAD} rad at step {found['step']} (command {found['command']}, "
                 f"{found['entity']}: {found['position_m']} m, {found['rotation_rad']} rad)")
    return text


def deviation(robots, start, state, source_start, source):
    """Largest (position m, rotation rad) drift over the non-robot entities."""
    rows = drift(robots, start, state, source_start, source).values()
    return max((p for p, _ in rows), default=0.), max((r for _, r in rows), default=0.)


async def replay(bridge, prepared, *, robots, source_samples, step_goals, evaluator, command_class, check=lambda: None,
                 active=lambda: True, goal=None, judged=None, limit_command=None):
    """Replay every `prepared` command through `bridge` (the editor's worker bridge); the report.

    `robots`: the robot instances (every other body is compared); `source_samples`: the source trial's samples; `step_goals`: {plan step id:
    done_when} of the steps that held before the boundary; `evaluator(goal)` -> callable(sample) with `.success`;
    `command_class(name)`: the SimBus class of a command (query commands are not replayed); `active()`: False once
    the episode has ended (a replayed success ends it), which ends the replay; `goal`: the task Goal dict whose leaves
    are compared with the source. `judged()` reads the worker's ordered samples once the commands finish. Nothing about agreement with the record stops the replay: `not_held` lists the
    steps of `step_goals` whose done_when has not held again after any command (the prefix is good when it is empty),
    `diverged` the first difference from the record, `mismatched` the first MISMATCH_ROWS of the `mismatched_count`
    commands whose outcome differed, `object_drift` the largest drift per entity, `exceeded` the first step and entity
    beyond POSITION_M or ROTATION_RAD (None if none), `max_object_*` None when no body was compared."""
    started = time.monotonic()
    by_step = sorted(source_samples, key=lambda s: s['step'])
    source_start = by_step[0]

    first = await bridge.state()
    evaluators = {i: evaluator(g) for i, g in step_goals.items()}
    leaves = {label: (leaf, evaluator(leaf), evaluator(leaf)) for label, leaf in goal_leaves(goal).items()} if goal else {}
    source_index, source_verdicts = 0, {}
    unavailable = {}

    def measure(label, evaluate, sample):
        if label in unavailable:return None
        try:
            return evaluate(sample)
        except Exception as exc:
            unavailable[label] = f'{type(exc).__name__}: {exc}'
            return None

    apart = {}  # Goal leaf label -> first command step since which replay and source disagree
    replayed_held, kept, position, rotation, skipped, ended = {}, prepared['first']-1, 0., 0., 0, False
    rejected, diverged, mismatched, count, drifts, exceeded = 0, None, [], 0, {}, None

    def differs(found):
        nonlocal diverged, count
        diverged = diverged or found
        if found['rule'] == 'command outcome':
            count += 1
            if len(mismatched) < MISMATCH_ROWS:
                mismatched.append(found)
    receipts = []
    for index, row in enumerate(prepared['commands'], prepared['first']):
        check()
        if not active():
            ended = True
            break
        kept = index
        name = row['command']['name']
        if command_class(name) == 'query':
            skipped += 1
            continue
        if row['status'] == 'REJECTED' and row['after'] == row['before']:
            rejected += 1  # the worker refused it in the record before it changed anything
            continue
        state = await bridge.state()
        if 'replay_steps' in row:await limit_command(state['step']+row['replay_steps'])
        try:
            result = await bridge.write(dict(schema='ars.command.v1', request_id=REQUEST_PREFIX+uuid.uuid4().hex,
                                             generation=state['generation'], name=name, payload=row['command']['payload']))
        finally:
            if 'replay_steps' in row and active():await limit_command(None)
        recorded = (row['after']['step']-row['before']['step'], row['status'], row['after']['generation']-row['before']['generation'])
        if 'before' not in result or 'after' not in result:  # a worker refusal (BUSY, CLOSED...), not a receipt
            difference = dict(rule='command outcome', command=index, name=name, step=state['step'],
                         recorded=dict(steps=recorded[0], status=row['status'], reason=row.get('reason')),
                         replayed=dict(steps=None, status=result.get('status'),
                                       reason=result.get('error') or result.get('outcome')))
            receipts.append((index, name, None, difference))
            continue
        difference = None
        actual = (result['after']['step']-result['before']['step'], result['status'],
                  result['after']['generation']-result['before']['generation'])
        if actual != recorded:
            data = result.get('data') if isinstance(result.get('data'), dict) else {}
            difference = dict(rule='command outcome', command=index, name=name, step=result['before']['step'],
                         recorded=dict(steps=recorded[0], status=row['status'], reason=row.get('reason')),
                         replayed=dict(steps=actual[0], status=result['status'],
                                       reason=data.get('reason') or result.get('error')))
        endpoint = result['after'] if judged else await bridge.state()
        receipts.append((index, name, endpoint, difference))

    replay_samples = await judged() if judged else []
    replay_index = 0
    for index, name, state, difference in receipts:
        if difference:differs(difference)
        if state is None:continue
        if judged:
            start = replay_index
            while replay_index < len(replay_samples) and replay_samples[replay_index]['step'] <= state['step']:
                replay_index += 1
            samples = replay_samples[start:replay_index]
            state = replay_samples[max(0, replay_index-1)]
        else:
            samples = [state]
        endpoint = state
        for state in samples:
            new = []
            for i, evaluate in evaluators.items():
                if i not in replayed_held:
                    result = measure('plan.'+i, evaluate, state)
                    if result is not None and result.success:new.append(i)
            replayed_held.update(dict.fromkeys(new, state['step']))
            held = prepared['held']
            order = [(i, k) for i in new for k in held if held[k] < held[i] and k not in replayed_held]
            late = [i for i, s in held.items() if i in evaluators and i not in replayed_held and state['step'] > s + LATCH_SLACK_STEPS]
            while source_index < len(by_step) and by_step[source_index]['step'] <= state['step']:
                for label, (_, _, evaluate) in leaves.items():
                    source_verdicts[label] = measure(label, evaluate, by_step[source_index])
                source_index += 1
            band = None
            for label, (leaf, evaluate, _) in leaves.items():
                mine, theirs = measure(label, evaluate, state), source_verdicts.get(label)
                if mine is None or theirs is None:continue
                if mine.success == theirs.success:
                    apart.pop(label, None)
                    continue
                since = apart.setdefault(label, state['step'])
                if band is None and state['step'] - since > LATCH_SLACK_STEPS:
                    band = (f"Goal leaf {label} ({leaf['kind']} {leaf.get('subject') or leaf.get('surface')}, band {_band(leaf)}) "
                            f"{'holds' if theirs.success else 'fails'} in the source and not in the replay since step {since}: "
                            f'replay {_measured(mine)}; source {_measured(theirs)}')
            if late:
                differs(dict(rule='plan step', command=index, name=name, step=state['step'],
                             detail=f"plan step {', '.join(late)} had not held again {LATCH_SLACK_STEPS} steps after the source"))
            elif order:
                i, k = order[0]
                differs(dict(rule='plan step order', command=index, name=name, step=state['step'],
                             detail=f'plan step {i} held before {k}; the source held {k} at step {held[k]}, {i} at {held[i]}'))
            elif band:
                differs(dict(rule='goal band', command=index, name=name, step=state['step'], detail=band))
        state = endpoint
        source = by_step[max(0, source_index-1)]
        per = drift(robots, first, state, source_start, source)
        for entity, (p, r) in per.items():
            old = drifts.get(entity, (0., 0.))
            drifts[entity] = (max(old[0], p), max(old[1], r))
        p, r = max((p for p, _ in per.values()), default=0.), max((r for _, r in per.values()), default=0.)
        position, rotation = max(position, p), max(rotation, r)
        if exceeded is None and (p > POSITION_M or r > ROTATION_RAD):
            entity = max(per, key=lambda e: max(per[e][0]/POSITION_M, per[e][1]/ROTATION_RAD))
            exceeded = dict(step=state['step'], command=index, entity=entity, position_m=round(per[entity][0], 6),
                            rotation_rad=round(per[entity][1], 6))
        if diverged is not None:
            continue  # only the first difference is reported
        if p > POSITION_M or r > ROTATION_RAD:
            differs(dict(rule='object deviation', command=index, name=name, step=state['step'],
                         detail=(f"{exceeded['entity']} motion differs by {p:.4f} m, {r:.3f} rad (beyond {POSITION_M} m, "
                                 f'{ROTATION_RAD} rad)')))
    end = await bridge.state()
    return dict(from_trial=prepared['from_trial'], first_command=prepared['first'],
                requested_command=prepared['at_command'],
                kept_command=kept, kept_step=end['step'], skipped_queries=skipped, skipped_rejected=rejected,
                diagnostic_errors=unavailable, episode_ended=ended,
                plan_steps=[dict(id=i, source=s, replay=replayed_held.get(i)) for i, s in prepared['held'].items()],
                not_held=[i for i in prepared['held'] if i in evaluators and i not in replayed_held],
                diverged=diverged, mismatched=mismatched, mismatched_count=count,
                max_object_position_m=round(position, 6) if drifts else None,
                max_object_rotation_rad=round(rotation, 6) if drifts else None, exceeded=exceeded,
                object_drift={e: dict(position_m=round(p, 6), rotation_rad=round(r, 6)) for e, (p, r) in sorted(drifts.items())},
                replay_s=round(time.monotonic()-started, 3))
