"""Apply a review of flagged nodes: one decision per node, written under the tree's lock as one undoable
changes.jsonl line each (`approved_by` names who decided).

A decisions file has one JSON line per node: {"id", "decision", "reason", "target"?, "text"?}.
  accept       the node stays where it is, its flag dropped.
  accept_edit  the same, with `text` (title, summary, split, statement, note, aliases of the node) written first.
  move         the node and its subtree go under `target` as its next child, flag dropped, `text` applied to it.
  merge_into   the node duplicates `target`: its children (if any) move under `target`, `text` (if any) is written to
               `target`, and the node is removed.
No node leaves the tree otherwise. A decision is refused when its node is gone or no longer flagged (already applied,
so a rerun skips it), when `target` is missing or cannot hold it (a leaf, no split, more than max_children, depth), or
when the result fails the tree checks (format, numbers, lengths); the rest still apply. `kx undo --change ID` reverses any one line; removed
nodes come back from its `before`. Warnings (not refusals) name a parent left with one child or none, and nodes whose
text cites a removed id.

usage: kx review-apply --root R --decisions FILE --approved-by WHO [--session S] [--dry-run]"""
import argparse
import json
from pathlib import Path

from ....knowledge import store
from . import checks, kx

DECISIONS = ('accept', 'accept_edit', 'move', 'merge_into')
TEXT = ('title', 'summary', 'split', 'statement', 'example', 'note', 'aliases')
KIND = {'accept': 'review_accept', 'accept_edit': 'review_accept', 'move': 'review_move',
        'merge_into': 'review_merge'}


def read_decisions(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]
    for r in rows:
        if r.get('decision') not in DECISIONS or not r.get('id'):
            raise ValueError(f'bad decision line: {json.dumps(r, ensure_ascii=False)[:200]}')
        if r['decision'] in ('move', 'merge_into') and not r.get('target'):
            raise ValueError(f'{r["id"]}: {r["decision"]} needs a target')
        bad = set(r.get('text') or {}) - set(TEXT)
        if bad:
            raise ValueError(f'{r["id"]}: text fields {sorted(bad)} are not editable')
    return rows


def _with_text(n, text):
    n = dict(n)
    for k, v in (text or {}).items():
        n[k] = dict(n[k], **v) if isinstance(v, dict) and isinstance(n.get(k), dict) else v
    return n


def _cites(n, node_id):
    text = json.dumps([n.get(k) for k in store.TEXT_FIELDS], ensure_ascii=False)
    return any(m.group(0) == node_id for m in store._DOTTED.finditer(text))


def _cleared(n):
    return {k: v for k, v in n.items() if k != 'flag'}


class _Plan:
    """The tree as the decisions so far have left it (in memory), and where each original id is now."""

    def __init__(self, root, config):
        self.root, self.config = Path(root), config
        self.tree = store.load(root)
        self.nodes = dict(self.tree.nodes)
        self.moves = store.read_moves(root)
        self.cap = checks.limits(config)['max_children']
        lines = store.read_changes(root)
        undone = {c.get('undo_of') for c in lines}
        self.removed = {i for c in lines if c.get('kind') in ('review_reject', 'review_merge', 'exclude')
                        and c['id'] not in undone for i, n in c['after'].items() if n is None and c['before'].get(i)}

    def view(self):
        return store.Tree(list(self.nodes.values()), self.tree.sources)

    def current(self, i):
        if i in self.nodes:
            return i
        return store.resolve(i, self.moves, self.nodes.__contains__) or i

    def relocate(self, t, members, to, problems):
        """{old id: new id} for `members` and their subtrees going under `to` (in `nodes` only after commit)."""
        target = t.get(to)
        if target['kind'] == 'leaf':
            problems.append(f'target: {to} is a leaf')
        elif not target.get('split') and not checks.role(to, self.config):
            problems.append(f'target: {to} has no split')
        if len(t.children(to)) + len(members) > self.cap:
            problems.append(f'fanout: {to} would hold {len(t.children(to)) + len(members)} children; at most '
                            f'{self.cap}')
        number, moves = kx._next_number(t, to, self.moves), {}
        for j, m in enumerate(members):
            if m == to or to.startswith(m + '.'):
                problems.append(f'target: {to} lies inside {m}')
                continue
            top = f'{to}.{number + j}'
            for i in [m] + sorted((x for x in self.nodes if x.startswith(m + '.')), key=store.key):
                moves[i] = top + i[len(m):]
                n = t.get(i)
                if store.depth(moves[i]) > store.MAX_DEPTH or n['kind'] == 'leaf' and \
                        store.depth(moves[i]) < store.LEAF_DEPTH:
                    problems.append(f'format: {i} would sit at level {store.depth(moves[i])}; leaves sit at '
                                    f'{store.LEAF_DEPTH}..{store.MAX_DEPTH}')
        return moves

    def apply_moves(self, nodes, moves):
        for old, new in moves.items():
            n = nodes.pop(old) if old in nodes else self.nodes[old]
            nodes[new] = dict(n, id=new, parent=new.rpartition('.')[0], owner=store.owner_for(new),
                              _shard=store.shard_of(new))


def _one(plan, row):
    """(outcome, details, change) for one decision on the plan's current tree; change is None unless it applies."""
    t, d = plan.view(), row['decision']
    x = plan.current(row['id'])
    if x not in plan.nodes and x in plan.removed:
        return 'skipped', {'why': f'{x} was removed by an earlier review'}, None
    if x not in plan.nodes:
        return 'refused', {'problems': [f'node: {row["id"]} does not exist']}, None
    if 'flag' not in plan.nodes[x]:
        return 'skipped', {'why': f'{x} is not flagged (already applied?)'}, None
    nodes, problems, warnings, moves = dict(plan.nodes), [], [], {}
    edited, removed = set(), set()
    if d in ('accept', 'accept_edit'):
        nodes[x] = dict(_cleared(_with_text(nodes[x], row.get('text'))), _shard=nodes[x].get('_shard'))
        edited.add(x)
    else:
        to = plan.current(row['target'])
        if to not in plan.nodes:
            return 'refused', {'problems': [f'target: {row["target"]} does not exist']}, None
        if d == 'move':
            if t.get(x)['parent'] == to:
                problems.append(f'target: {x} is already under {to}')
            moves = plan.relocate(t, [x], to, problems)
            plan.apply_moves(nodes, moves)
            if moves:
                y = moves[x]
                nodes[y] = dict(_cleared(_with_text(nodes[y], row.get('text'))), _shard=nodes[y]['_shard'])
                edited.add(y)
        else:
            kids = t.children(x)
            if kids:
                moves = plan.relocate(t, kids, to, problems)
                plan.apply_moves(nodes, moves)
            if row.get('text'):
                nodes[to] = dict(_with_text(nodes[to], row['text']), _shard=nodes[to].get('_shard'))
                edited.add(to)
            nodes[to] = dict(nodes[to])
            nodes[to]['refs'] = list(nodes[to]['refs']) + [r for r in nodes[x]['refs'] if r not in nodes[to]['refs']]
            kx.retain_text(nodes[x], nodes[to])
            moves[x] = to
            edited.add(to)
            del nodes[x]
            removed.add(x)
    if problems:
        return 'refused', {'problems': problems}, None
    cited = kx._rewrite_citations(nodes, moves, kx._reviewed_texts(t, moves, plan.config)) if moves else []
    for i, old in t.nodes.items():
        dest = moves.get(i, i)
        if dest in edited or dest in cited:
            kx.retain_text(old, nodes[dest])
    kx.check_preserved(t, nodes, moves)
    for i in edited:
        problems += [f'{i}: {p}' for p in checks.length_problems(nodes[i], plan.config)]
    touched = edited | set(moves.values()) | set(cited)
    problems += kx._validate_touched(nodes, t.sources, touched, t.moved | set(moves))
    if problems:
        return 'refused', {'problems': problems}, None
    for p in sorted({t.get(g)['parent'] for g in removed | ({x} if d == 'move' else set())} - removed, key=store.key):
        left = sum(1 for n in nodes.values() if n['parent'] == p)
        if left <= 1 and not checks.role(p, plan.config):
            warnings.append(f'{p} is left with {left} child' + ('' if left == 1 else 'ren'))
    for g in removed:
        citing = sorted((i for i, n in nodes.items() if _cites(n, g)), key=store.key)
        if citing:
            warnings.append(f'{g} is cited by {", ".join(citing[:5])}')
    target = moves.get(x) or (plan.current(row['target']) if d == 'merge_into' else x)
    stale = touched | removed | set(moves)
    change = {'kind': KIND[d], 'target': target, 'nodes': nodes, 'moves': moves,
              'before': {i: plan.nodes.get(i) for i in stale}, 'after': {i: nodes.get(i) for i in stale}}
    details = {'node': x, 'warnings': warnings}
    if moves:
        details['moves'] = moves
    return 'applied', details, change


def review_apply(root, rows, *, approved_by, session='review-apply', dry_run=False, config=None):
    """One result per decision ({id, decision, outcome, ...}); with dry_run nothing is written, but later decisions
    still see what earlier ones would have done."""
    config = config or kx.load_config()
    out = []
    with kx._Lock(Path(root) / kx.LOCK_FILE):
        plan = _Plan(root, config)
        for row in rows:
            outcome, details, change = _one(plan, row)
            res = {'id': row['id'], 'decision': row['decision'], 'outcome': outcome, **details}
            if change:
                if dry_run:
                    res['outcome'] = 'would_apply'
                else:
                    stems = {store.shard_of(i) for i in change['before']}
                    kx._write_shards(root, change['nodes'], stems)
                    if change['moves']:
                        kx._append_move(root, {'session': session, 'parent': change['target'],
                                               'move': True, 'moves': change['moves']})
                    res['change'] = kx._log_change(root, session, change['kind'], change['target'], change['before'],
                                                   change['after'], moves=change['moves'] or None,
                                                   approved_by=approved_by, decision=row['decision'],
                                                   reason=row.get('reason', ''))
                plan.nodes = change['nodes']
                if change['moves']:
                    plan.moves = plan.moves + [{'parent': change['target'], 'move': True, 'moves': change['moves']}]
            out.append(res)
    return out


def main(argv):
    p = argparse.ArgumentParser(prog='kx review-apply', description=__doc__.splitlines()[0])
    p.add_argument('--root', required=True)
    p.add_argument('--decisions', required=True)
    p.add_argument('--approved-by', required=True, help='reviewer identifier')
    p.add_argument('--session', default='review-apply', help='recorded on each change line')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--config')
    a = p.parse_args(argv)
    res = review_apply(a.root, read_decisions(a.decisions), approved_by=a.approved_by, session=a.session,
                       dry_run=a.dry_run, config=kx.load_config(a.config) if a.config else None)
    counts = {}
    for r in res:
        counts[r['outcome']] = counts.get(r['outcome'], 0) + 1
        print(json.dumps(r, ensure_ascii=False))
    print(json.dumps({'dry_run': a.dry_run, 'counts': counts}))
    return 0 if 'refused' not in counts else 1
