"""`ars knowledge release`: copy the validated live tree (the data store, where growth writes) into a repository
snapshot (content/knowledge/, what run-time readers use) with one compact release note. The live changes log stays
in the store; the snapshot holds the shards, source cards, moves (old-id redirects), unplaced and release.json."""
import json
import shutil
from collections import Counter
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx

NOTE = 'release.json'
NOTE_SCHEMA = 'ars.ktree-release.v1'
FILES = ('schema.json', store.SOURCES, 'unplaced.json')
GROWTH_ONLY = (store.CHANGES,)  # never in a snapshot: an older snapshot that still has one drops it


def _jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()]


def audit_summary(rows):
    """{label: {nodes, judgements, mean coherence (category audits), defects (node audits)}} of audit rows
    ({label, node, coherence?, defects?: [kind]})."""
    out = {}
    for label in sorted({r.get('label') or '' for r in rows}):
        mine = [r for r in rows if (r.get('label') or '') == label]
        scores = [r['coherence'] for r in mine if r.get('coherence') is not None]
        out[label] = {'nodes': sorted({r['node'] for r in mine}, key=store.key), 'judgements': len(mine),
                      'mean_coherence': round(sum(scores) / len(scores), 2) if scores else None,
                      'defects': dict(sorted(Counter(d for r in mine for d in r.get('defects') or ()).items()))}
    return out


def _texts(node):
    """The title, summary, statement and example texts of a node and of its prior_text entries, each as the set of
    its languages ({zh, en} -> both strings, a plain string -> itself)."""
    out = []
    for entry in [node] + list(node.get('prior_text') or ()):
        for field in ('title', 'summary', 'statement', 'example'):
            value = entry.get(field)
            langs = frozenset(v for v in (value.values() if isinstance(value, dict) else [value]) if v)
            if langs:
                out.append(langs)
    return out


def lost(old, tree, moves, changes, old_moves=()):
    """Nodes of the snapshot `old` whose text the live tree no longer holds (not in a node, its prior_text or a logged
    state), and old ids that no move leads to a live node: a snapshot only follows a live tree that grew from it.
    A text is kept when one of its languages is: an older snapshot's plain Chinese statement matches the Chinese of
    the migrated {zh, en} one, and a snapshot whose English was translated in the repository matches the live Chinese.
    An old id that already led nowhere in the old snapshot (`old_moves`) is not a loss of this release."""
    known = set().union(*(langs for n in tree.nodes.values() for langs in _texts(n)),
                        *(langs for c in changes for side in ('before', 'after')
                          for n in (c.get(side) or {}).values() if n for langs in _texts(n)))
    gone = {i for i, n in old.nodes.items() if any(not langs & known for langs in _texts(n))}
    gone |= {i for i in old.moved if store.resolve(i, old_moves, old.nodes.__contains__) is not None
             and store.resolve(i, moves, tree.__contains__) is None}
    return sorted(gone, key=store.key)


def release(live, to, audits=()):
    """Write the snapshot of `live` into `to` and return the release note. Refuses (ValueError) a live tree that
    does not validate, or one that lost a node of the previous snapshot (see lost()). Holds the live tree's kx lock,
    so a growth write never lands between the reads and the copies."""
    live, to = Path(live), Path(to)
    with kx._Lock(live / kx.LOCK_FILE):
        return _release(live, to, audits)


def _release(live, to, audits):
    tree = store.load(live)
    problems = store.validate(tree)
    if problems:
        raise ValueError(f'{live}: {len(problems)} validation problems, first: {problems[0]}')
    old = store.load(to) if (to / store.TREE_DIR).is_dir() else store.Tree([])
    changes = store.read_changes(live)
    gone = lost(old, tree, store.read_moves(live), changes, store.read_moves(to))
    if gone:
        raise ValueError(f'{len(gone)} nodes of {to} are not in {live}: {", ".join(gone[:20])}')
    prev = json.loads((to / NOTE).read_text(encoding='utf-8')) if (to / NOTE).exists() else {}
    ids = [c['id'] for c in changes]
    start = ids.index(prev['last_change']) + 1 if prev.get('last_change') in ids else 0
    nodes = tree.nodes.values()
    note = {
        'schema': NOTE_SCHEMA,
        'last_change': ids[-1] if ids else None, 'as_of': changes[-1]['t'] if changes else None,
        'previous': prev.get('last_change'),
        'nodes': len(tree.nodes), 'added': sum(i not in old.nodes for i in tree.nodes), 'sources': len(tree.sources),
        'by_branch': dict(sorted(Counter(i.split('.')[0] for i in tree.nodes).items(), key=lambda kv: int(kv[0]))),
        'by_depth': dict(sorted(Counter(store.depth(i) for i in tree.nodes).items())),
        'by_kind': dict(sorted(Counter(n['kind'] for n in nodes).items())),
        'changes_since': dict(sorted(Counter(c['kind'] for c in changes[start:]).items())),
        'invariants': dict(sorted(Counter(k[0] for k in checks.invariants(tree)).items())),
        'audit': audit_summary([r for path in audits for r in _jsonl(path)]),
    }
    folder = to / store.TREE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    keep = {p.name for p in (live / store.TREE_DIR).glob('*.jsonl')}
    for path in folder.glob('*.jsonl'):
        if path.name not in keep:
            path.unlink()
    for name in sorted(keep):
        shutil.copyfile(live / store.TREE_DIR / name, folder / name)
    for name in FILES:
        if (live / name).exists():
            shutil.copyfile(live / name, to / name)
    if (live / store.MOVES).exists():
        with (to / store.MOVES).open('w', encoding='utf-8', newline='\n') as ledger:
            for row in store.read_moves(live):
                fields = {k: v for k, v in row.items() if k not in ('t', 'session', 'undo_of')}
                ledger.write(json.dumps(fields, ensure_ascii=False) + '\n')
    else:
        (to / store.MOVES).unlink(missing_ok=True)
    manifest = to / 'schema.json'
    description = json.loads(manifest.read_text(encoding='utf-8'))
    description.setdefault('optional_leaf_fields', {})['example'] = '{en} or {zh, en}, like the statement'
    manifest.write_text(json.dumps(description, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    for name in GROWTH_ONLY:
        (to / name).unlink(missing_ok=True)
    (to / NOTE).write_text(json.dumps(note, ensure_ascii=False, indent=1) + '\n', encoding='utf-8', newline='\n')
    return note
