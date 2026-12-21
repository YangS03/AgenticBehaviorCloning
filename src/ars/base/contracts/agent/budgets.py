"""Pipeline limits come from budgets.json and task episode limits from episode.json. --budget-file overrides either.
Every `tokens` limit counts output tokens only (ars.base.contracts.agent.usage.charged_tokens).

Sections: `stages.<stage>` (pipeline stage tokens/turns/wall_s/max_resumes; `episodes` tokens are per episode, its
teacher and student together; tokens 0 = the stage runs no agent; wall_s null = no wall limit; `video_analysis` is
human2sim's first recon phase, which also counts in `recon`), `rollout` (wall_s of
one teacher episode), `episode` (the ars.task.v2 Budgets defaults), `session` (the agent terminal's per-episode
student accounting). `profiles.<profile>` holds a profile's own values in the same shape.
"""
import json
from pathlib import Path

from ars.base.contracts.episode import episode_defaults

PATH = Path(__file__).with_name('budgets.json')
DEFAULTS = json.loads(PATH.read_text(encoding='utf-8'))
DEFAULTS['episode'] = episode_defaults()
SOURCE = 'src/ars/base/contracts/agent/budgets.json'


def _rows(tree, prefix=''):
    for key, value in tree.items():
        if isinstance(value, dict):yield from _rows(value, prefix+key+'.')
        else:yield prefix+key, value


def resolve(budget_file=None, profile=None):
    """{'stages.recon.tokens': (value, source), ...}: budgets.json, then its `profiles.<profile>` entry, then the
    budget file. A key the defaults do not have is an error; values are nonnegative numbers (null = no limit, only where
    the default is null)."""
    defaults = dict(_rows({k: v for k, v in DEFAULTS.items() if k not in ('schema', 'profiles')}))
    limits = {path: (value, 'src/ars/base/contracts/episode.json' if path.startswith('episode.') else SOURCE)
              for path, value in defaults.items()}
    layers = [(DEFAULTS['profiles'].get(profile, {}), f'{SOURCE} profiles.{profile}')]
    if budget_file is not None:layers.append((json.loads(Path(budget_file).read_text(encoding='utf-8')), str(budget_file)))
    for layer, source in layers:
        for path, value in _rows(layer):
            if path not in limits:raise ValueError(f'{source}: unknown budget {path}; the limits are the keys of {SOURCE}')
            if not (value is None and defaults[path] is None or type(value) in (int, float) and value >= 0):
                raise ValueError(f'{source}: budget {path}={value!r} must be a nonnegative number'
                                 + (' or null' if defaults[path] is None else ''))
            limits[path] = value, source
    return limits


def section(limits, name):
    """The values under `name` (e.g. 'stages.recon', 'episode') as {key: value}."""
    return {path[len(name)+1:]: value for path, (value, _) in limits.items() if path.startswith(name+'.')}


def where(limits, path):
    """'stages.recon.tokens=1000000 (set in <source>)': the limit, its value and where it is configured."""
    value, source = limits[path]
    return f'{path}={value} (set in {source})'


def table(limits):
    """One line per section for the run log: each value, with its source when that is not budgets.json."""
    groups = {}
    for path, (value, source) in limits.items():
        name, key = path.rsplit('.', 1)
        groups.setdefault(name, []).append(f'{key}={value}'+('' if source == SOURCE else f' [{source}]'))
    return f'budget limits (from {SOURCE} unless marked [source]):\n'+'\n'.join(
        f'  {name}: '+' '.join(rows) for name, rows in groups.items())


def summary(limits):
    """The limits for summary.json: {path: {value, source}}."""
    return {path: dict(value=value, source=source) for path, (value, source) in limits.items()}
