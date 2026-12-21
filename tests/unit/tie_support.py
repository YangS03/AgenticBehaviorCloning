"""Shared pieces of the cable-tie tests (test_tie_*, test_reset_build_tie): the data-store fixture paths and the
task's modules, loaded from examples/playground/cable-tie by path under its own name (other tasks have modules
named backend / scene / params)."""
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('ARS_EXPERIMENT_DATA', 'data'))
DATASET = DATA / 'cable-tie-expert-cs-v1'
FIXTURE = DATASET / 'derived/rl-unify-parity-v1'


def tie_module(name):
    """examples/playground/cable-tie/<name>.py as module cable_tie_<name> (backend: its tie(name) gives the task's
    other modules; recorded: the task's Recorded, light, no GPU imports)."""
    key = f'cable_tie_{name}'
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, REPO / f'examples/playground/cable-tie/{name}.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def cuda_device():
    """The first CUDA device, or None (GPU tests skip)."""
    try:
        import torch
        return 'cuda:0' if torch.cuda.is_available() else None
    except ImportError:
        return None


RESETS = FIXTURE / 'tie-resets-v4'          # the nominal tie's reset set from raw/nom0..5 (shared builder, task Recorded)
OLD_RESET = FIXTURE / 'tie-old-reset4'      # (a) lineage env state after a reset to 4 rows and after 1 zero-action step
OLD_REPLAY = FIXTURE / 'tie-old-replay8'    # (b) flex_bc.py replay of 8 rows: per-row success
OLD_HOLD = FIXTURE / 'tie-old-hold'         # (c) hold test of 2 released rows, as is and with the twin's pawl disabled


def row_index(reset_set, rows):
    """Rows of ``reset_set`` (ResetSet) for fixture rows (dicts with trajectory_id and t_s), by recording and time."""
    where = {(r['provenance']['trajectory_id'], round(r['provenance']['t_s'], 6)): i
             for i, r in enumerate(reset_set.manifest['index'])}
    return [where[(r['trajectory_id'], round(r['t_s'], 6))] for r in rows]


def forced_rows(rows):
    """Context in which ResetSampler draws world i -> rows[i] (sample(n): the first n; sample_where(mask): all) instead
    of sampling: fixed start rows, as flex_env's forced_rows."""
    from unittest import mock
    import torch
    from ars.app.learning.init_state.samplers import ResetSampler
    rows = torch.as_tensor(rows, dtype=torch.long)
    return mock.patch.multiple(ResetSampler, sample=lambda self, n: rows[:n].to(self.device),
                               sample_where=lambda self, mask: rows.to(self.device))


def tie_env(rows, worlds=None, **config):
    """RLEnv of the cable-tie profile on FlexTieBackend over RESETS on cuda:0, world i started from rows[i], the
    profile's backend block updated with ``config``. Use inside forced_rows(rows) (later resets draw the same rows)."""
    from ars.app.learning.ppo.runner import DEFAULT_PPO
    from ars.app.learning.tasks.goal.env import ResetSet
    return tie_module('backend').make_env(ResetSet(RESETS / 'reset_set.json', 'cuda:0'), worlds=worlds or len(rows),
                                          device='cuda:0', gamma=DEFAULT_PPO['algorithm']['gamma'], config=config)
