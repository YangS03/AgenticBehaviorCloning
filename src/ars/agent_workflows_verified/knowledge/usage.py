"""Usage counters of any ars.ktree.v2 tree (README "Use counts").

Queries never write the tree: each counted read appends one line {t, op, counter, ids, cwd} to a log next to the
derived index (`<index>.usage.jsonl`, never committed). `retrieved`: a node read in full (get, or browse of that
node); `chosen`: a node drawn by sample, or marked by a driver or author; `succeeded`: marked after the run that used
the node passed. `ars knowledge usage` sums the log; `usage --fold` adds the unfolded counts into the shards' usage
fields (an author step on the tree's own root) and records how far it folded; the log is never truncated."""
import json
import os
import time
from collections import Counter
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store


def log_path(index_path):
    return Path(str(index_path) + '.usage.jsonl')


def _folded_path(index_path):
    return Path(str(index_path) + '.usage.folded')


def record(index_path, op, counter, ids):
    """Append one usage line; a read-only or full disk never fails the query."""
    ids = [i for i in ids if i]
    if not ids:
        return
    if counter not in store.USAGE:
        raise ValueError(f'counter {counter!r} not in {store.USAGE}')
    line = json.dumps({'t': round(time.time(), 3), 'op': op, 'counter': counter, 'ids': ids,
                       'cwd': os.getcwd()}, ensure_ascii=False)
    try:
        with open(log_path(index_path), 'a', encoding='utf-8', newline='\n') as f:
            f.write(line + '\n')
    except OSError:
        pass


def _offset(index_path):
    try:
        return int(_folded_path(index_path).read_text(encoding='utf-8').strip() or 0)
    except (OSError, ValueError):
        return 0


def counts(index_path, unfolded_only=True, redirects=None):
    """(Counter {(node id, counter): n}, end offset) of the log, from the last fold on (or from the start). Retired
    ids follow the supplied redirects."""
    path, out = log_path(index_path), Counter()
    if not path.exists():
        return out, 0
    with open(path, 'rb') as f:
        if unfolded_only:
            f.seek(_offset(index_path))
        for raw in f:
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            for i in row.get('ids', ()):
                out[(redirects.get(i, i) if redirects else i, row.get('counter'))] += 1
        return out, f.tell()


def fold(root, index_path):
    """Add the unfolded log counts into the shards of `root` ({shard: nodes changed}); nodes that no longer exist
    are skipped; retired ids fold into their current nodes."""
    found, end = counts(index_path, redirects=store.redirects(root))
    by_shard = {}
    for (node_id, counter), n in found.items():
        if counter in store.USAGE:
            by_shard.setdefault(store.shard_of(node_id), {}).setdefault(node_id, Counter())[counter] += n
    changed = {}
    for shard, adds in by_shard.items():
        path = Path(root) / store.TREE_DIR / f'{shard}.jsonl'
        if not path.exists():
            continue
        nodes = store.read_shard(path)
        hit = 0
        for node in nodes:
            for counter, n in adds.get(node['id'], {}).items():
                usage = node.setdefault('usage', {k: 0 for k in store.USAGE})
                usage[counter] = usage.get(counter, 0) + n
                hit += 1
        if hit:
            store.write_shard(path, nodes)
            changed[shard] = hit
    _folded_path(index_path).write_text(str(end), encoding='utf-8')
    return changed
