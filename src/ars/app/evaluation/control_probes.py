"""Probe rollouts of a recorded episode's applied control stream (control_replay): reruns, a mid-episode restore, and
derived streams for the rubric's robustness probes. Everything here reads only what the samples file recorded: the
stream (base.records.control_stream) and the judged samples; no task- or scene-specific knowledge.

Runs (probe(): one record, ars.control-probe.v1):
- ``rerun``: the stream replayed from the task's reset on a fresh worker (control_replay.replay); its verdict and first
  success step against the recorded ones. Repeated ``reruns`` times.
- ``resume``: the stream replayed from the reset to a mid step, a checkpoint there and ``resume_steps`` more steps (the
  uninterrupted run); a fresh worker restores that checkpoint and runs the same steps; compare_samples of the two over
  the resumed steps.
- derived streams (DERIVED), each replayed from the reset on one worker (reset between them); the Goal per step and
  the replayed samples for the caller's checks. A derivation that the stream cannot express is ``n/a`` with a reason.

Derivations (pure NumPy over the stream's rows; the result again covers consecutive ticks from the recorded first tick,
so it replays from the reset; event rows follow their row, a dropped row's events move to the next kept row):
- incomplete executions (the Goal must stay false): ``truncate`` (the first half of the rows before the first success,
  then hold), ``no_release`` (every row before the last command change at or before the first success, then hold: the
  final command, typically the release, never comes), ``swapped`` (the second half of the pre-success rows, then the
  first half, then hold), ``timeout`` (every row twice, the copy issuing nothing: the motion at half rate, stopped at
  the recorded first success step). ``transient`` needs the Goal's hold duration, which the stream does not carry: n/a.
- rough executions (the state must stay sound): ``time_compression`` (every other row, each ramp halved),
  ``oscillation`` (every row issues the recorded target plus a sine of a tenth of each channel's recorded span, as
  fast as the limits allow), ``limit_pull`` (every issued waypoint pushed half a span beyond the recorded one in its
  direction of motion; the stack clips it to the joint range), ``max_force_press`` (every recorded effort cap
  released: the actuators press with their full force range; n/a without effort events). ``sweep`` and ``zero_force``
  need a path or a force mode the stream does not record: n/a.
A hold row repeats the last kept row's direct inputs and issues no waypoint (the stack keeps its goal)."""
import json
import zipfile
from pathlib import Path

SCHEMA = 'ars.control-probe.v1'
INCOMPLETE = ('truncate', 'no_release', 'swapped', 'timeout', 'transient')
ROUGH = ('time_compression', 'oscillation', 'limit_pull', 'max_force_press', 'sweep', 'zero_force')
DERIVED = INCOMPLETE + ROUGH
NOT_EXPRESSIBLE = {
    'transient': 'needs the Goal hold duration, which the recorded stream does not carry',
    'sweep': 'needs a sweep path the recorded stream does not define',
    'zero_force': 'needs a force-free actuator mode the control stream does not record',
}


class NotApplicable(ValueError):
    """The stream cannot express this derivation (the reason is the message)."""


def _robots(stream):
    return range(len(stream['header']['robots']))


def _select(stream, index, hold_from=None):
    """Rows `index` (old row per new row) re-ticked from the first tick; rows at or after `hold_from` issue nothing."""
    import numpy as np
    arrays = stream['arrays']
    index = np.asarray(index, np.int64)
    first = int(arrays['tick'][0])
    out = dict(tick=first + np.arange(len(index), dtype=np.int64),
               generation=np.zeros(len(index), np.int64) + (arrays['generation'][0] if len(arrays['generation']) else 0))
    for k in _robots(stream):
        for field in ('target', 'ramp', 'phase', 'issued', 'input'):
            out[f'r{k}.{field}'] = arrays[f'r{k}.{field}'][index].copy()
        if hold_from is not None and hold_from < len(index):
            out[f'r{k}.issued'][hold_from:] = 0
    # Events: each to the first new row that takes its row; a dropped row's to the next new row taking a later row.
    order = np.argsort(index, kind='stable')
    for kind in ('effort', 'speed'):
        rows = arrays[f'{kind}.row']
        keep, mapped = [], []
        for e, row in enumerate(rows):
            hits = np.flatnonzero(index == row)
            if not len(hits):
                later = order[index[order] > row]
                hits = later[:1] if len(later) else hits
            if len(hits):
                keep.append(e)
                mapped.append(int(hits[0]))
        keep = np.asarray(keep, np.int64)
        for name in [n for n in arrays if n.startswith(kind + '.') and n != f'{kind}.row']:
            out[name] = arrays[name][keep] if len(keep) else arrays[name][:0]
        out[f'{kind}.row'] = np.asarray(mapped, np.int64)
        out[f'{kind}.tick'] = out['tick'][out[f'{kind}.row']] if len(mapped) else arrays[f'{kind}.tick'][:0]
    header = dict(stream['header'], count=len(index), first_tick=first, last_tick=first + len(index) - 1)
    return dict(header=header, arrays=out)


def _success_rows(stream, first_success):
    """Rows the episode ran before its first success (the sample after tick t has step t + 1)."""
    if first_success is None:
        raise NotApplicable('the recorded episode never succeeded')
    rows = int(first_success) - int(stream['arrays']['tick'][0])
    if rows < 2:
        raise NotApplicable(f'the first success comes {rows} control ticks after the stream starts')
    return min(rows, len(stream['arrays']['tick']))


def _hold(rows, length):
    """Rows `rows`, then the last one repeated up to `length` rows; returns (index, hold_from)."""
    import numpy as np
    rows = list(rows)
    return np.asarray(rows + [rows[-1]] * max(0, length - len(rows)), np.int64), len(rows)


def _changes(stream):
    """Per row: True where a waypoint is issued or a direct input changes."""
    import numpy as np
    arrays = stream['arrays']
    changed = np.zeros(len(arrays['tick']), bool)
    for k in _robots(stream):
        issued = (arrays[f'r{k}.issued'] != 0) & (arrays[f'r{k}.phase'] <= 0)
        changed |= issued.any(axis=1) if issued.ndim == 2 and issued.shape[1] else False
        inputs = arrays[f'r{k}.input']
        if inputs.ndim == 2 and inputs.shape[1]:
            changed[1:] |= (inputs[1:] != inputs[:-1]).any(axis=1)
    return changed


def _spans(stream, k):
    import numpy as np
    target = stream['arrays'][f'r{k}.target'].astype(np.float64)
    if not target.size:
        return target[:0], np.zeros(target.shape[1:]), np.zeros(target.shape[1:])
    low, high = target.min(axis=0), target.max(axis=0)
    return target, low, high


def derive(stream, kind, first_success=None):
    """(derived stream, meta) of `kind` (DERIVED); NotApplicable when the stream cannot express it."""
    import numpy as np
    if kind in NOT_EXPRESSIBLE:
        raise NotApplicable(NOT_EXPRESSIBLE[kind])
    length = len(stream['arrays']['tick'])
    if kind == 'truncate':
        n = _success_rows(stream, first_success)
        index, hold = _hold(range(n // 2), length)
        return _select(stream, index, hold), dict(kept_rows=n // 2, hold_rows=len(index) - hold)
    if kind == 'no_release':
        n = _success_rows(stream, first_success)
        changed = np.flatnonzero(_changes(stream)[:n])
        if not len(changed) or changed[-1] == 0:
            raise NotApplicable('no command change before the first success after the first tick')
        last = int(changed[-1])
        index, hold = _hold(range(last), length)
        return _select(stream, index, hold), dict(dropped_from_row=last, hold_rows=len(index) - hold)
    if kind == 'swapped':
        n = _success_rows(stream, first_success)
        half = n // 2
        index, hold = _hold(list(range(half, n)) + list(range(half)), length)
        return _select(stream, index, hold), dict(split_row=half, hold_rows=len(index) - hold)
    if kind == 'timeout':
        n = _success_rows(stream, first_success)
        index = np.repeat(np.arange(length), 2)[:max(length, n)]
        derived = _select(stream, index)
        for k in _robots(stream):
            derived['arrays'][f'r{k}.issued'][1::2] = 0
        return derived, dict(max_steps=n, stretch=2)
    if kind == 'time_compression':
        if length < 4:
            raise NotApplicable('fewer than 4 control ticks')
        index = np.arange(0, length, 2)
        derived = _select(stream, index)
        for k in _robots(stream):
            a, src = derived['arrays'], stream['arrays']
            issued = src[f'r{k}.issued'][index].copy()
            later = np.minimum(index + 1, length - 1)
            both = (src[f'r{k}.issued'][later] != 0) & (src[f'r{k}.phase'][later] <= 0)
            a[f'r{k}.target'] = np.where(both, src[f'r{k}.target'][later], src[f'r{k}.target'][index])
            a[f'r{k}.issued'] = (issued | both).astype(issued.dtype)
            a[f'r{k}.phase'] = np.where(both, 0, a[f'r{k}.phase']).astype(a[f'r{k}.phase'].dtype)
            a[f'r{k}.ramp'] = np.ceil(a[f'r{k}.ramp'] / 2).astype(a[f'r{k}.ramp'].dtype)
            a[f'r{k}.input'] = src[f'r{k}.input'][later]
        return derived, dict(rows=len(index), factor=2)
    if kind == 'oscillation':
        derived = _select(stream, np.arange(length))
        channels = 0
        for k in _robots(stream):
            target, low, high = _spans(stream, k)
            if not target.size:
                continue
            channels += target.shape[1]
            span = np.maximum(high - low, 1e-3)
            wave = np.sin(2 * np.pi * np.arange(length) / 10.0)[:, None]
            a = derived['arrays']
            a[f'r{k}.target'] = (target + 0.1 * span * wave).astype(a[f'r{k}.target'].dtype)
            a[f'r{k}.issued'][:] = 1
            a[f'r{k}.phase'][:] = 0
            a[f'r{k}.ramp'][:] = 0
        if not channels:
            raise NotApplicable('the stream drives no joint_target channels')
        return derived, dict(amplitude_span_frac=0.1, period_ticks=10)
    if kind == 'limit_pull':
        derived = _select(stream, np.arange(length))
        channels = 0
        for k in _robots(stream):
            target, low, high = _spans(stream, k)
            if not target.size:
                continue
            channels += target.shape[1]
            span = np.maximum(high - low, 1e-3)
            direction = np.sign(target - target[0])
            direction[direction == 0] = np.sign(target - (low + high) / 2)[direction == 0]
            a = derived['arrays']
            a[f'r{k}.target'] = (target + 0.5 * span * direction).astype(a[f'r{k}.target'].dtype)
        if not channels:
            raise NotApplicable('the stream drives no joint_target channels')
        return derived, dict(beyond_span_frac=0.5)
    if kind == 'max_force_press':
        if not len(stream['arrays']['effort.tick']):
            raise NotApplicable('the recorded episode sets no effort caps')
        derived = _select(stream, np.arange(length))
        derived['arrays']['effort.limits'] = np.full_like(derived['arrays']['effort.limits'], np.nan)
        return derived, dict(released_caps=int(len(stream['arrays']['effort.tick'])))
    raise ValueError(f'unknown derivation {kind!r}')


def write_stream(path, stream):
    """A samples-shaped zip holding only `stream` (control_replay and TaskEnv.replay_controls read it)."""
    from ars.base.records.control_stream import write_entries
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        header = write_entries(archive, stream)
        archive.writestr('header.json', json.dumps(dict(schema='ars.samples.v1', control=header)))
    return Path(path)


def _finish(env):
    verdict = env._trial('evaluate')['verdict']
    env._trial('finish')
    env.active = False
    return None if verdict is None else dict(state=verdict['state'], reason=verdict['reason']), Path(env.samples)


def _rollout(env, path, task, max_steps=None, keys=None):
    from ars.app.evaluation.control_replay import _first_success, run_stream
    from ars.base.records.samples import read_samples
    env.reset()
    run_stream(env, path, max_steps=max_steps)
    verdict, samples = _finish(env)
    rows = read_samples(samples, keys)
    return dict(verdict=verdict, samples=str(samples), steps=len(rows), last_step=rows[-1]['step'] if rows else None,
                first_success=_first_success(rows, task))


def _after(rows, step):
    return [r for r in rows if r['step'] > step]


def probe(source, samples, kinds, *, config=None, work=None, reruns=2, resume_steps=100, keys=None):
    """One record (SCHEMA) of the `kinds` runs ('rerun', 'resume', DERIVED names) of the episode recorded in `samples`
    on the task `source` (open_env's source); derived streams are written under `work`."""
    from ars.app.evaluation.control_replay import (_first_success, compare_samples, replay, run_stream, stream_of)
    from ars.app.evaluation.env import EnvConfig, open_env
    from ars.base.records.control_stream import summary
    from ars.base.records.samples import read_samples
    samples, config = Path(samples), config or EnvConfig()
    work = Path(work or samples.parent)
    work.mkdir(parents=True, exist_ok=True)
    stream = stream_of(samples)
    if stream is None:
        raise ValueError(f'{samples.name}: recorded without an applied control stream (no control/ entries)')
    recorded = read_samples(samples, keys)
    record = dict(schema=SCHEMA, samples=str(samples), stream=summary(stream), runs={})
    env = open_env(source, config)
    try:
        task = env.task
        record['recorded'] = dict(steps=len(recorded), last_step=recorded[-1]['step'] if recorded else None,
                                  first_success=_first_success(recorded, task), device=env.fingerprint['device'])
        first = int(stream['arrays']['tick'][0])
        last = int(stream['arrays']['tick'][-1])
        if 'resume' in kinds:
            mid = first + max(1, (min(record['recorded']['first_success'] or last + 1, last + 1) - first) // 2)
            span = max(0, min(int(resume_steps), last + 1 - mid))
            if span < 1:
                record['runs']['resume'] = dict(error=f'no control steps after the mid step {mid}')
            else:
                env.reset()
                run_stream(env, samples, stream, max_steps=mid - env.evaluate().step)
                ref = env.checkpoint()
                run_stream(env, samples, stream, max_steps=span)
                _, through = _finish(env)
                restored = open_env(source, config)
                try:
                    restored.restore(ref)
                    run_stream(restored, samples, stream, max_steps=span)
                    _, resumed = _finish(restored)
                finally:
                    restored.close()
                a, b = read_samples(through, keys), read_samples(resumed, keys)
                end = ref['step'] + span
                record['runs']['resume'] = dict(mid_step=ref['step'], resume_steps=span,
                                                uninterrupted=str(through), resumed=str(resumed),
                                                compare=compare_samples([r for r in _after(a, ref['step']) if r['step'] <= end],
                                                                        [r for r in _after(b, ref['step']) if r['step'] <= end]))
        for kind in [k for k in kinds if k in DERIVED]:
            try:
                derived, meta = derive(stream, kind, record['recorded']['first_success'])
            except NotApplicable as exc:
                record['runs'][kind] = dict(applicable=False, reason=str(exc))
                continue
            path = write_stream(work / f'{kind}.npz', derived)
            try:
                run = _rollout(env, path, task, max_steps=meta.get('max_steps'), keys=keys)
            except Exception as exc:  # noqa: BLE001 - one probe's failure is its row, the others still run
                run = dict(error=f'{type(exc).__name__}: {exc}')
            record['runs'][kind] = dict(applicable=True, stream=str(path), **meta, **run)
    finally:
        env.close()
    if 'rerun' in kinds:
        rows = []
        for _ in range(int(reruns)):
            out = replay(source, samples, config=config, keys=keys)
            rows.append(dict(verdict=out['replayed']['verdict'], first_success=out['replayed']['first_success'],
                             steps=out['replayed']['steps'], stream_identical=out['stream_identical'],
                             identical=out['compare']['identical'], first_divergence=out['compare']['first_divergence'],
                             samples=out['replayed_samples']))
        record['runs']['rerun'] = rows
    return record
