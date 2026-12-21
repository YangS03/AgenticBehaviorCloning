"""Stratified subset of a built reset set (the builder spec's ``subsample: {seed}`` or ``{count, seed}``): the
other (OmniReset) families together are capped at the trajectory rows, then each family is balanced across strata.

SGS (arXiv 2610.12465) trains from N configurations balanced across its reset strategies and weights every row by its
own success ring (samplers.py). At T=2 the weights span only about 7x, so the row counts of the reset set set the prior
over start types. Far-start family rows are dead until the earliest trajectory bins are learned and cost full-timeout
episodes, so the rule caps them: family rows in total <= trajectory rows, split
equally across families; a family with fewer rows keeps all of them:

- trajectory rows: all of them, or ``count // 2`` when ``count`` is given and smaller;
- the other families together get at most that many rows, in equal shares; a family with fewer rows than its share
  keeps all of them and the rest is shared equally among the others (water filling); a remainder goes to randomly
  ordered families, one row each. Below the cap (e.g. screw stage 1, cable tie) every family row is kept;
- a set without a trajectory family shares ``count`` equally over its families; a set with only the trajectory family
  keeps it (``count`` caps it);
- inside a family, rows with a trajectory time (provenance ``tau``, or ``source_tau`` of rows derived from expert
  states) are split into strata by display group of tau (samplers.group) and recovery rung (provenance ``rung``),
  other rows form one stratum; the family's share is spread over its strata by the same water filling;
- rows of a stratum are drawn uniformly without replacement; the subset keeps the source order.

Everything is a function of (index, count, seed). The subset is a new reset set: the same manifest with the chosen
rows (ids renumbered, family counts updated, ``families.<f>.params.subsample`` recording the source sha and rule)
and their states.

    python -m ars.app.learning.init_state.subsample --spec resets-spec.json <reset_set.json> <out_dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ars.app.learning.init_state.samplers import group


TRAJECTORY = 'trajectory'


def allocate(sizes, count, rng):
    """{key: rows taken} of ``count`` rows shared equally over keys with ``sizes[key]`` rows each (water filling)."""
    if count > sum(sizes.values()):
        raise ValueError(f'subsample: {count} rows requested, the set has {sum(sizes.values())}')
    take, left = {key: 0 for key in sizes}, count
    while left:
        open_ = [key for key in sorted(sizes) if take[key] < sizes[key]]
        share, extra = divmod(left, len(open_))
        lucky = set(open_[i] for i in rng.permutation(len(open_))[:extra])
        for key in open_:
            add = min(sizes[key] - take[key], share + (key in lucky))
            take[key] += add
            left -= add
    return take


def stratum(record):
    """Stratum of an index record inside its family: (tau group, rung), or None for rows without a trajectory time."""
    provenance = record.get('provenance', {})
    tau = provenance.get('tau', provenance.get('source_tau'))
    return None if tau is None else (group(tau), int(provenance.get('rung', 0)))


def family_shares(sizes, count, rng):
    """{family: rows taken}: the other families together are capped at the trajectory rows (module rule)."""
    if TRAJECTORY not in sizes:
        if count is None:
            raise ValueError('subsample: a reset set without a trajectory family needs count')
        return allocate(sizes, count, rng)
    trajectory = sizes[TRAJECTORY] if count is None else min(sizes[TRAJECTORY], count // 2)
    others = {f: n for f, n in sizes.items() if f != TRAJECTORY}
    if count is not None and not others:
        trajectory = min(sizes[TRAJECTORY], count)
    return {TRAJECTORY: trajectory, **allocate(others, min(trajectory, sum(others.values())), rng)}


def stratified_rows(index, count, seed):
    """Sorted row ids of a subset of ``index`` (reset-set index records), stratified as the module says; ``count``
    (or None) as the module says."""
    rng = np.random.default_rng(seed)
    families = {}
    for i, record in enumerate(index):
        families.setdefault(record['family'], {}).setdefault(stratum(record), []).append(i)
    shares = family_shares({f: sum(map(len, s.values())) for f, s in families.items()}, count, rng)
    chosen = []
    for family in sorted(families):
        strata = families[family]
        keys = sorted(strata, key=lambda k: (k is not None, k or (0, 0)))
        sizes = allocate({n: len(strata[k]) for n, k in enumerate(keys)}, shares[family], rng)
        for n, key in enumerate(keys):
            chosen += rng.choice(strata[key], sizes[n], replace=False).tolist()
    return sorted(chosen)


def subset(manifest, states, count, seed):
    """(manifest, arrays) of the subset: the source manifest with the chosen rows, and the chosen rows of ``states``
    (column -> array). The manifest is still to be written with its states (``write``)."""
    from ars.base.contracts.learning.reset_set import reset_set_sha256
    rows = stratified_rows(manifest['index'], count, seed)
    index = [dict(manifest['index'][i], id=n) for n, i in enumerate(rows)]
    counts = {}
    for record in index:
        counts[record['family']] = counts.get(record['family'], 0) + 1
    rule = dict(source_reset_set=reset_set_sha256(manifest), count=count, seed=seed,
                rule='other families together <= trajectory rows (equal shares), equal tau-group x rung strata '
                     '(samplers.group), uniform within')
    families = {f: dict(d, count=counts[f], params=dict(d.get('params', {}), subsample=rule))
                for f, d in manifest['families'].items() if f in counts}
    # control_channels names the channel axis of control_state and is shared by every row.
    arrays = {key: np.asarray(value) if key == 'control_channels' else np.asarray(value)[rows]
              for key, value in states.items()}
    return dict(manifest, families=families, index=index), arrays


def write(manifest, arrays, out):
    """Write a subset into ``out`` (states.npz, reset_set.json, validated); returns its reset_set_sha256."""
    from ars.base.contracts.learning.reset_set import reset_set_sha256, validate_reset_set
    from ars.app.learning.init_state.journal import write_npz
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    digest = write_npz(out / 'states.npz', arrays)
    manifest = validate_reset_set(dict(manifest, states=dict(manifest['states'], path='states.npz', sha256=digest,
                                                             count=len(manifest['index']))))
    (out / 'reset_set.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    return reset_set_sha256(manifest)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--spec', type=Path, required=True, help='builder spec with subsample: {seed} or {count, seed}')
    ap.add_argument('reset_set', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args(argv)
    rule = json.loads(args.spec.read_text(encoding='utf-8')).get('subsample')
    if not isinstance(rule, dict) or not {'seed'} <= set(rule) <= {'count', 'seed'}:
        raise SystemExit(f'{args.spec}: subsample: {{seed}} or {{count, seed}} is required')
    manifest = json.loads(args.reset_set.read_text(encoding='utf-8'))
    with np.load(args.reset_set.parent / manifest['states']['path']) as states:
        chosen, arrays = subset(manifest, dict(states), rule.get('count'), rule['seed'])
    digest = write(chosen, arrays, args.out)
    print(json.dumps(dict(path=str(args.out / 'reset_set.json'), sha256=digest,
                          counts={f: d['count'] for f, d in chosen['families'].items()})))


if __name__ == '__main__':
    main()
