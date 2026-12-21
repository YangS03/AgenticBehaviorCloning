"""Build records: files the agent writes with its shell under <scene root>/.agent/records/ (`<D>` in the flow text, agent_workflows_verified/flows/*/FLOW.md).

No scene tool writes them yet (docs/dev/README.md, "Needs from shared code" 3): every `ars_scene_*` write refuses a dirty repository
and an editor whose HEAD moved, and a committed record would change the physical identity that binds trials and the
seal. `.agent/` is ignored by the scene repository (SceneRepo.prepare_agent_dir), so records never enter a commit.
The human2sim checkers read them here.

log.md is not a build record: it is the scene's committed process log (rubric GEN-07, checks/final.py). The
driver commits its trial lines there; the agent drafts it as <D>/log.md and commits it with ars_scene_write_records.
"""
from pathlib import Path

DIR = Path('.agent') / 'records'
NAMES = ('evidence/bt.json', 'evidence/bt-history.jsonl', 'evidence/inventory.json', 'evidence/params.json',
         'evidence/params-validation.json', 'evidence/task-card.json', 'evidence/text-review.json',
         'video-analysis.md')
LOG = 'log.md'  # scene root, committed


def root(scene_root):
    return Path(scene_root) / DIR


def path(scene_root, name):
    if name not in NAMES:
        raise ValueError(f'unknown build record {name!r}; known: {", ".join(NAMES)}')
    return root(scene_root) / name


def label(name):
    """The record as messages name it: `.agent/records/<name>`."""
    return (DIR / name).as_posix()


def log(scene_root):
    """The scene's committed process log, which the human2sim checkers read (log lines, gap tags, fixed-base reasons)."""
    return Path(scene_root) / LOG
