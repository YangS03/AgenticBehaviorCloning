"""Reset-set journal (reset_sets.build): outcomes written to disk as quotas finish; the manifest is assembled from them.

    <out>/parts/build.json    the build's identity: scene and task sha256, seed, layout, validation, spec, spec_dir
    <out>/parts/NNNNN.npz     the accepted rows of part NNNNN (`rows`: the COLUMNS of the layout side by side, float32)
    <out>/parts/NNNNN.json    its records, written after the npz (a part without its json does not count):
                              {family, declared}: a family starts (its manifest entry without count and attempts)
                              {family, key, outcomes}: a finished quota, every outcome the build consumed, in order
                              {family, timing}: a family ended

A part is flushed every FLUSH_ROWS accepted rows or FLUSH_S seconds, at every new trajectory and at the end of a family,
so a stopped build keeps all rows up to its last flush. `assemble` writes reset_set.json, states.npz and report.json
from the parts alone (status COMPLETE at the end of a build, PARTIAL for a stopped one: every family's rows so far,
each still a validated row); `build(resume=True)` replays the journaled quotas and builds only the others.
"""
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np

from ars.base.contracts.learning.reset_set import COLUMNS, SCHEMA, StateLayout, reset_set_sha256, validate_reset_set

FLUSH_ROWS = 256
FLUSH_S = 30.


def write_npz(path, arrays):
    """np.savez with fixed member timestamps, so equal arrays give equal bytes (the content address)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, array in arrays.items():
            with archive.open(zipfile.ZipInfo(name + '.npy'), 'w') as member:
                np.lib.format.write_array(member, np.ascontiguousarray(array), allow_pickle=False)
    Path(path).write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def span(table, measure):
    """Fold measures into {name: [min, max]}."""
    for name, value in measure.items():
        low, high = table.get(name, (value, value))
        table[name] = [min(low, value), max(high, value)]


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'not JSON serialisable: {type(value).__name__}')


def _key(key):
    return None if key is None else tuple(key)


class Collector:
    """The bookkeeping of a build, fed outcome by outcome in consumption order: rows, index, family entries,
    rejections, measures and quota stats. The same code runs for a live build and for `assemble`."""
    def __init__(self):
        self.rows, self.index, self.declared, self.rejections, self.measures, self.quotas = [], [], {}, {}, {}, {}
        self.attempts, self.timing, self.held_states = {}, {}, []

    def family(self, family, declared):
        self.declared[family] = declared
        self.rejections[family], self.attempts[family] = {}, 0
        self.measures[family] = dict(accepted={}, rejected={})

    def outcome(self, family, stat, outcome):
        """Count one consumed outcome into the family and its quota `stat`; True when it is an accepted row."""
        self.attempts[family] += 1; stat['attempts'] += 1
        if 'reason' in outcome:
            reason = outcome['reason']
            self.rejections[family][reason] = self.rejections[family].get(reason, 0) + 1
            stat['rejected'][reason] = stat['rejected'].get(reason, 0) + 1
            span(self.measures[family]['rejected'].setdefault(reason, {}), outcome['measure'])
            return False
        record, rest = dict(outcome['record']), outcome['rest']
        span(self.measures[family]['accepted'], dict(rest, **({'slip_m': record['slip_m']} if 'slip_m' in record else {})))
        if 'sample' in outcome:
            record.update(sample=outcome['sample'], t_s=outcome['t_s'], **outcome.get('family_provenance', {}))
            record.update(outcome['provenance'])
        if family == 'grasp':
            self.held_states.append((outcome['row'], record, len(self.index)))
        self.index.append(dict(id=len(self.index), family=family, state=self.declared[family]['params'].get('state', 'rest'),
                               provenance=dict(seed=outcome['seed'], **record)))
        self.rows.append(np.asarray(outcome['row'], np.float32))
        stat['accepted'] += 1
        return True

    def quota(self, family, stat):
        if 'frame' in stat:
            self.quotas.setdefault(family, []).append(stat)

    def manifest_families(self):
        counts = {f: sum(1 for r in self.index if r['family'] == f) for f in self.declared}
        return {f: dict(count=counts[f], params=dict(d['params'], attempts=self.attempts[f])) for f, d in self.declared.items()}


def stat_of(key, target):
    return dict(**({} if key is None else dict(zip(('trajectory', 'frame', 'rung'), key))), requested=target,
                accepted=0, attempts=0, rejected={})


class Journal:
    """Writer of `<out>/parts` (see the module docstring); `done` holds the quotas of the parts already there."""
    def __init__(self, out, identity, resume=False):
        self.dir = Path(out) / 'parts'
        self.dir.mkdir(parents=True, exist_ok=True)
        head = self.dir / 'build.json'
        identity = json.loads(json.dumps(identity, default=_plain))
        self.done, self.number = {}, 0
        if head.exists():
            if not resume:
                raise ValueError(f'{self.dir} holds an earlier build: resume it or use a new output directory')
            if json.loads(head.read_text(encoding='utf-8')) != identity:
                raise ValueError(f'{self.dir}: resume needs the same task, scene, spec and seed')
            for part, records, rows in read_parts(self.dir):
                self.number = part + 1
                for record in records:
                    if 'outcomes' in record:
                        self.done[(record['family'], _key(record['key']))] = _rows_back(record['outcomes'], rows)
        else:
            head.write_text(json.dumps(identity, indent=1), encoding='utf-8')
        self.records, self.rows, self.flushed, self.trajectory = [], [], time.monotonic(), None

    def family(self, family, declared):
        self.records.append(dict(family=family, declared=declared))
        self.flushed = time.monotonic()

    def quota(self, family, key, stat, outcomes):
        """A finished quota (its stat) and the outcomes it consumed (replayed quotas are already on disk)."""
        if (family, _key(key)) in self.done:
            return
        if key is not None and self.trajectory is not None and key[0] != self.trajectory:
            self.flush()
        self.trajectory = None if key is None else key[0]
        stored = []
        for outcome in outcomes:
            outcome = dict(outcome)
            if 'row' in outcome:
                self.rows.append(np.asarray(outcome['row'], np.float32))
                outcome['row'] = len(self.rows) - 1
            stored.append(outcome)
        self.records.append(dict(family=family, key=None if key is None else list(key), target=stat['requested'],
                                 outcomes=stored, **({'abandoned': stat['abandoned']} if 'abandoned' in stat else {})))
        if len(self.rows) >= FLUSH_ROWS or time.monotonic() - self.flushed >= FLUSH_S:
            self.flush()

    def end(self, family, timing):
        self.records.append(dict(family=family, timing=timing))
        self.flush()

    def flush(self):
        if not self.records:
            return
        name = self.dir / f'{self.number:05d}'
        rows = np.stack(self.rows) if self.rows else np.zeros((0, 0), np.float32)
        write_npz(name.with_suffix('.npz'), dict(rows=rows))
        temporary = name.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(self.records, default=_plain), encoding='utf-8')
        temporary.replace(name.with_suffix('.json'))
        self.number += 1
        self.records, self.rows, self.flushed = [], [], time.monotonic()


def _rows_back(outcomes, rows):
    return [dict(o, row=rows[o['row']]) if 'row' in o else o for o in outcomes]


def read_parts(directory):
    """[(part number, records, rows)] of every complete part, in order."""
    parts = []
    for path in sorted(Path(directory).glob('[0-9][0-9][0-9][0-9][0-9].json')):
        with np.load(path.with_suffix('.npz')) as arrays:
            rows = arrays['rows']
        parts.append((int(path.stem), json.loads(path.read_text(encoding='utf-8')), rows))
    return parts


def assemble(out, status='PARTIAL', report=None):
    """reset_set.json, states.npz and report.json of `out` from its journal (`out`/parts) alone; returns the report.
    `report`: extra report fields (a live build's device, workers, batch timing)."""
    out = Path(out)
    identity = json.loads((out / 'parts' / 'build.json').read_text(encoding='utf-8'))
    collector, timing = Collector(), {}
    for _, records, rows in read_parts(out / 'parts'):
        for record in records:
            family = record['family']
            if 'declared' in record:
                if family not in collector.declared:
                    collector.family(family, record['declared'])
            elif 'outcomes' in record:
                key = _key(record['key'])
                stat = stat_of(key, record['target'])
                for outcome in _rows_back(record['outcomes'], rows):
                    collector.outcome(family, stat, outcome)
                if 'abandoned' in record:
                    stat['abandoned'] = record['abandoned']
                collector.quota(family, stat)
            else:
                timing[family] = record['timing']
    if not collector.rows:
        raise RuntimeError(f'no candidate passed validation: {collector.rejections}')
    stacked = np.stack(collector.rows)
    layout = StateLayout(**identity['layout'])
    arrays, start = {}, 0
    for column, _, _ in COLUMNS:
        width = layout.width(column)
        arrays[column] = stacked[:, start:start + width]; start += width
    from ars.app.learning.init_state import control_state
    arrays = control_state.add(arrays, collector.index, control_state.trajectory_paths(identity.get('spec'), identity.get('spec_dir')))
    digest = write_npz(out / 'states.npz', arrays)
    manifest = dict(schema=SCHEMA, scene_sha256=identity['scene_sha256'], task_sha256=identity['task_sha256'],
                    seed=identity['seed'], layout=identity['layout'], families=collector.manifest_families(),
                    validation=identity['validation'], states=dict(path='states.npz', sha256=digest, count=len(stacked)),
                    index=collector.index, rejections=collector.rejections)
    manifest = validate_reset_set(manifest)
    (out / 'reset_set.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    families = manifest['families']
    result = dict(status=status, reset_set_sha256=reset_set_sha256(manifest), path=str(out / 'reset_set.json'),
                  counts={f: d['count'] for f, d in families.items()},
                  requested={f: d['params']['requested'] for f, d in families.items()},
                  rejections=collector.rejections, measures=collector.measures, timing=timing,
                  **({'quotas': collector.quotas} if collector.quotas else {}), **(report or {}))
    (out / 'report.json').write_text(json.dumps(result, indent=1, default=_plain), encoding='utf-8')
    return result
