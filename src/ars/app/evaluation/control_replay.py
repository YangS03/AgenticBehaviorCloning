"""Replay a recorded episode from its applied control stream (base.records.control_stream) on a fresh worker.

The episode's samples file carries the stream its trial recorded (app.runtime.session.trial_requests). replay() opens
the same task on a new TaskEnv, starts the episode from the same start state (reset, or the given start checkpoint),
re-issues the stream through the control stack (the lowest-tier action path every command takes) and steps until the
stream ends or the trial is judged, then compares the replayed samples with the recorded ones: the verdict, the step
of the first success and, per common step, every recorded state key (numeric: largest absolute difference; other
values: equal or not). The replay records its own stream, so the compare also checks it re-executed the same commands.
With a deterministic solver the replayed state is identical; otherwise it drifts only as the physics does."""
import time
from pathlib import Path

from ars.base.process.watched import emit_progress

# Publication bookkeeping, not world state: which worker and generation published, the editor's history and pacing.
SKIP = frozenset({'worker_session_id', 'generation', 'usage', 'time_wall_s', 'checkpoints', 'run_health',
                  'history_version', 'playback', 'paced_step'})
SCHEMA = 'ars.control-replay.v1'
BATCH = 500  # control steps between two progress events


def _flat(value):
    import numpy as np
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return array if array.dtype.kind == 'f' else None


def _max_diff(a, b):
    import numpy as np
    x, y = _flat(a), _flat(b)
    if x is None or y is None:
        return None
    if x.shape != y.shape:
        return float('inf')
    if not x.size:
        return 0.
    both = np.isnan(x) & np.isnan(y)
    return float(np.max(np.where(both, 0., np.abs(x - y)), initial=0.))


def compare_samples(recorded, replayed, skip=SKIP):
    """Per-key comparison of two sample lists at their common steps: {steps, keys: {key: {max_abs | mismatched}},
    identical, first_divergence (the first step whose state differs, with its keys)}."""
    by_step = {s['step']: s for s in replayed}
    keys, identical, first = {}, True, None
    steps = [s['step'] for s in recorded if s['step'] in by_step]
    for sample in recorded:
        other = by_step.get(sample['step'])
        if other is None:
            continue
        differing = []
        for key in sorted(set(sample) | set(other)):
            if key in skip:
                continue
            a, b = sample.get(key), other.get(key)
            row = keys.setdefault(key, dict(max_abs=0., mismatched=0))
            diff = _max_diff(a, b) if a is not None and b is not None else None
            if diff is not None:
                row['max_abs'] = max(row['max_abs'], diff)
                same = diff == 0.
            else:
                same = a == b
            if not same:
                row['mismatched'] += 1
                differing.append(key)
        if differing:
            identical = False
            if first is None:
                first = dict(step=sample['step'], keys=differing)
    return dict(steps=len(steps), first_step=steps[0] if steps else None, last_step=steps[-1] if steps else None,
                keys=keys, identical=identical and bool(steps), first_divergence=first)


def _first_success(samples, task):
    from ars.app.evaluation.online import OnlineEvaluator
    evaluator = OnlineEvaluator(task.goal, budgets=task.budgets)
    # One run: a resumed recording holds its source's prefix from another worker generation.
    same = {k: samples[0][k] for k in ('worker_session_id', 'generation') if samples and k in samples[0]}
    for sample in samples:
        if evaluator(dict(sample, **same))['success']:
            return sample['step']
    return None


def _streams_equal(a, b):
    import numpy as np
    if a is None or b is None:
        return False
    names = set(a['arrays']) - {'generation'}
    if names != set(b['arrays']) - {'generation'}:
        return False
    return all(a['arrays'][n].shape == b['arrays'][n].shape and np.array_equal(a['arrays'][n], b['arrays'][n], equal_nan=True)
               for n in names)


def stream_of(samples):
    """The contiguous applied control stream recorded in `samples`, or None when it was recorded without one."""
    from ars.base.records.control_stream import contiguous, read_control
    stream = read_control(samples)
    if stream is not None:
        gap = contiguous(stream)
        if gap:
            raise ValueError(f'{Path(samples).name}: {gap}')
    return stream


def run_stream(env, samples, stream=None, *, max_steps=None, on_status=None):
    """In a running TaskEnv episode at a step the stream covers (its first tick after a reset, or any later tick after
    restoring a checkpoint of the recorded episode): re-issue the control stream of `samples` from that tick and step
    until it ends, `max_steps` ran or the trial is judged. on_status(status) sees the status after every step batch.
    Returns the last EvalStatus."""
    stream = stream_of(samples) if stream is None else stream
    first, last = int(stream['arrays']['tick'][0]), int(stream['arrays']['tick'][-1])
    step = env.evaluate().step
    if not first <= step <= last:
        raise ValueError(f'the replay starts at step {step}, the stream covers ticks {first}..{last} '
                         '(start from its reset or a checkpoint of the recorded episode)')
    env.replay_controls(samples)
    limit = last + 1 if max_steps is None else min(last + 1, step + max_steps)
    status, started = env.evaluate(), time.monotonic()
    while not status.done and status.step < limit:
        env.step(dict(name='step', payload=dict(count=min(BATCH, limit - status.step))))
        status = env.evaluate()
        emit_progress('control replay', status.step - step, limit - step, started)
        if on_status is not None:
            on_status(status)
    return status


def replay(source, samples, *, config=None, start=None, max_steps=None, keys=None):
    """Replay the episode recorded in `samples` on a fresh TaskEnv of `source` (open_env's source). start: a
    checkpoint ref (TaskEnv.checkpoint()) of the recorded episode to continue from (a resumed run against the
    uninterrupted one); None: the task's reset (a rerun). Returns the comparison
    record (SCHEMA): recorded and replayed verdicts and first success steps, the stream check and compare_samples."""
    from ars.app.evaluation.env import EnvConfig, open_env
    from ars.base.records.control_stream import read_control, summary
    from ars.base.records.samples import read_samples
    samples = Path(samples)
    stream = stream_of(samples)
    if stream is None:
        raise ValueError(f'{samples.name}: recorded without an applied control stream (no control/ entries)')
    recorded = read_samples(samples, keys)
    env = open_env(source, config or EnvConfig())
    try:
        if start is None:
            env.reset()
        else:
            env.restore(start)
        run_stream(env, samples, stream, max_steps=max_steps)
        verdict = env._trial('evaluate')['verdict']
        env._trial('finish')
        env.active = False
        replayed_path = env.samples
        task = env.task
    finally:
        env.close()
    replayed = read_samples(replayed_path, keys)
    again = read_control(replayed_path)
    return dict(schema=SCHEMA, samples=str(samples), replayed_samples=str(replayed_path),
                stream=summary(stream), replayed_stream=summary(again), stream_identical=_streams_equal(stream, again),
                recorded=dict(steps=len(recorded), last_step=recorded[-1]['step'] if recorded else None,
                              first_success=_first_success(recorded, task)),
                replayed=dict(steps=len(replayed), last_step=replayed[-1]['step'] if replayed else None,
                              verdict=None if verdict is None else dict(state=verdict['state'], reason=verdict['reason']),
                              first_success=_first_success(replayed, task)),
                compare=compare_samples(recorded, replayed))

