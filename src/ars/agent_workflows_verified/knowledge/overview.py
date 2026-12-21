"""The mandatory first stage of reading any ars.ktree.v2 tree (README "Reading in sections"): its top level, titles and one-line
summaries, no deeper nodes. Rendered from the shard files when a prompt is built, so it never drifts from the tree;
agent start prompts carry it (agent_workflows_verified/driver/stage.py tree_overview). Stdlib only."""
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store


def top_level(root):
    """The level-1 nodes of `root` in tree order (they live in the single-number shards); [] without a tree."""
    folder = Path(root) / store.TREE_DIR
    shards = sorted((p for p in folder.glob('*.jsonl') if '.' not in p.stem), key=lambda p: store.key(p.stem))
    return [n for p in shards for n in store.read_shard(p) if not n['parent']]


def block(trees):
    """Prompt text for [(heading, root)]: per tree one heading line, then `id title: summary` per top branch, in
    English (agents read the trees in English only); its
    heading line is text in sessions/build.md."""
    lines = []
    for heading, root in trees:
        rows = top_level(root)
        if rows:
            lines.append(heading)
            lines += [f'- {n["id"]} {n["title"]["en"]}: {n["summary"]["en"]}' for n in rows]
    return '\n'.join(lines)
