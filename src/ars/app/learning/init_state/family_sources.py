"""Where the attempts of one reset family start (reset_sets.build, reset_pool workers): the family's sources and the
builder's source state."""
from pathlib import Path

import numpy as np

from ars.base.contracts.learning.reset_set import COLUMNS, state_row
from ars.app.learning.init_state import omnireset

TRAJECTORY_FAMILIES = ('trajectory', 'trajectory_grasp')


def replay_states(path, labels):
    """Expert samples bound to this scene's body order (legacy replay or canonical trajectory)."""
    from ars.app.learning.init_state.trajectories import load
    return load(path, labels)


def family_sources(builder, family, params, count, attempts, report, spec_dir):
    """(sources, provenance) of one family: a list of (sample, source) by attempt number, or trajectory sources with
    quotas() and sample(key, attempt). Points the builder at the family's source state; the same in every worker."""
    sources, provenance = [None] * ((count or 0) * attempts), {}
    source_row = np.concatenate([builder.base[column] for column, _, _ in COLUMNS])
    if family == 'replay':
        samples, digest = replay_states(Path(spec_dir or '.') / report, builder.labels)
        source_row = np.asarray(state_row(samples[0]['state'], builder.layout), np.float32)
        picks = np.random.default_rng([builder.seed, 0]).permutation(len(samples))[:len(sources)]
        sources = [(int(i), samples[i]) for i in picks]
        provenance = dict(report_sha256=digest)
    builder.source(source_row)
    if family in TRAJECTORY_FAMILIES:
        from ars.app.learning.init_state.trajectories import GraspSources, ResetSources
        source_class = GraspSources if family == 'trajectory_grasp' else ResetSources
        sources = source_class(builder, params, count, attempts, spec_dir or '.')
    if family in omnireset.FAMILIES:
        sources = omnireset.FAMILIES[family].sources(builder, params, count, attempts, spec_dir) or sources
    return sources, provenance
