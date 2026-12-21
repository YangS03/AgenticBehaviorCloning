# SPDX-License-Identifier: Apache-2.0
"""Assemble verified cable-tie reset sources and identify physically recovered predecessor rows."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ars.app.learning.init_state.journal import write_npz
from ars.app.learning.tasks.goal.env import ResetSet
from ars.base.contracts.learning.reset_set import reset_set_sha256, validate_reset_set


def assemble(paths, recovery_path, out):
    recovery = json.loads(recovery_path.read_text())
    if recovery['holds']['hold_overflow'] or recovery['hold_force'] != 10 or recovery['hold_s'] != 1:
        raise ValueError('unexpected recovery hold conditions')
    pending = {}
    for row in recovery['rows']:
        if (row['initial_success'] or not row['success'] or row['slot'] < 0
                or not 0 < row['teeth'] < recovery['threshold']):
            raise ValueError(f'unverified recovery: {row}')
        key = (row['trajectory'], row['sample'])
        if key in pending:
            raise ValueError(f'duplicate predecessor: {key}')
        pending[key] = row
    if len(pending) != 6:
        raise ValueError('expected one recovered predecessor for each of six nominal trajectories')
    index, lineage = [], []
    arrays, reasons = defaultdict(list), defaultdict(Counter)
    counts = Counter()
    fields = None
    channels = None
    base = None
    for part, path in enumerate(paths):
        doc = ResetSet(path, 'cpu').manifest
        identity = ('scene_sha256', 'task_sha256', 'layout')
        if base is None:
            base = doc
        if any(doc[k] != base[k] for k in identity):
            raise ValueError(f'incompatible physical layout or scene: {path}')
        with np.load(path.parent / doc['states']['path']) as data:
            keys = set(data.files) - {'control_channels'}
            if fields is None:
                fields, channels = keys, data['control_channels'].copy()
            if fields != keys or not np.array_equal(channels, data['control_channels']):
                raise ValueError(f'incompatible state or action columns: {path}')
            for key in keys:
                arrays[key].append(data[key])
        lineage.append(dict(manifest=str(path), sha256=reset_set_sha256(doc), families=doc['families'],
                            validation=doc['validation']))
        for family, stats in doc['rejections'].items():
            reasons[family].update(stats)
        for record in doc['index']:
            p = record['provenance']
            family = record['family']
            key = (p.get('trajectory'), p.get('sample'))
            if part == 0 and key in pending:
                recovered = pending.pop(key)
                if p.get('teeth') != recovered['teeth'] or p.get('rung', 0):
                    raise ValueError(f'predecessor mismatch: {key}')
                p = dict(p, source='successful_trajectory_predecessor', recovery=recovered)
                family = 'goal_dislodge'
            counts[family] += 1
            index.append(dict(record, id=len(index), family=family, provenance=p))
    if pending:
        raise ValueError(f'missing recovered predecessors: {list(pending)}')
    expected = {'trajectory', 'held_carry', 'near_object', 'goal_dislodge', 'reach_anywhere', 'grasp_anywhere'}
    if set(counts) != expected:
        raise ValueError(f'missing required families: {expected-set(counts)}')
    if len({p['sha256'] for p in lineage}) != len(paths):
        raise ValueError('duplicate source manifest')
    rap = defaultdict(set)
    for row in index:
        prov = row['provenance']
        if prov.get('rung', 0) > 0:
            rap[prov['trajectory']].add(prov['rung'])
    nominal = {r['trajectory'] for r in recovery['rows']}
    if set(rap) != nominal or any(rungs != set(range(1, 6)) for rungs in rap.values()):
        raise ValueError(f'incomplete nominal RAP trajectories or ladder: {dict(rap)}')
    families = {k: dict(count=v, params=dict(sources=[s['sha256'] for s in lineage if k in s['families']]))
                for k, v in counts.items()}
    families['goal_dislodge']['params'] = dict(source='successful_trajectory_predecessor',
                                               threshold=recovery['threshold'], hold_force_n=recovery['hold_force'],
                                               hold_s=recovery['hold_s'], sources=[lineage[0]['sha256']])
    out.mkdir(parents=True, exist_ok=False)
    data = {key: np.concatenate(parts) for key, parts in arrays.items()}
    data['control_channels'] = channels
    sha = write_npz(out/'states.npz', data)
    merged = validate_reset_set(dict(base, states=dict(path='states.npz', count=len(index), sha256=sha),
                                     families=families, index=index, rejections=dict(reasons)))
    (out/'reset_set.json').write_text(json.dumps(merged, indent=1))
    ResetSet(out/'reset_set.json', 'cpu')
    (out/'sources.json').write_text(json.dumps(dict(sources=lineage, recovery=recovery), indent=2))
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--recovery', type=Path, required=True)
    parser.add_argument('sources', type=Path, nargs='+', help='original recordings first, then RAP and families')
    args = parser.parse_args()
    print(assemble(args.sources, args.recovery, args.out))
