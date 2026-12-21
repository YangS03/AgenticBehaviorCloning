"""Tree operations of the video pipeline that need no model, run on the tree's host next to the kx servers.

Every read goes through expand.kx.Server's read tools and every write through its kx_refine (under the kx OS file
lock), except the registration of source cards, which appends to <root>/sources.jsonl under the same lock.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.video.treeops CMD --root R --index I [options] < request.json
  outline [--depth N]            ids and titles of the upper levels (the analysis agent's choice of proposed_parent)
  context  (stdin: [{id} | {search}])  kx_path + kx_browse of each id, kx_search hits of each text (the judge's view)
  register (stdin: [cards])      add or extend source cards {id, title, url, read_depth, sections: [{locator, gist}]}
  cite     (stdin: [{node | among + title + statement, source, locator, gist}]) --log L --session S --prompt-sha SHA
                                 cite a source section on existing nodes (kx_refine without text fields); `among`
                                 (the nodes one attach wrote) is cited on its leaf closest to the cluster text
  stats  [--prefix P]            node counts by depth and branch, nodes citing sources whose id starts with P
Output: JSON on stdout."""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx


def _server(a, **kw):
    return kx.Server(a.root, a.index, a.log or os.devnull, a.session or 'treeops', a.prompt_sha or 'none', **kw)


def outline(root, depth):
    tree = store.load(root)
    rows = []
    for i in sorted(tree.nodes, key=store.key):
        if store.depth(i) <= depth:
            n = tree.get(i)
            line = f"{'  ' * (store.depth(i) - 1)}{i} {n['title']['en']}"
            if store.depth(i) <= 2 and isinstance(n.get('summary'), dict):
                line += f": {n['summary']['en'][:140]}"
            rows.append(line)
    return '\n'.join(rows)


def context(a, items):
    """{id: path + children} for items {id}, {'search:' + text: hits} for items {search}."""
    s = _server(a)
    out = {}
    for it in items:
        try:
            if it.get('id'):
                out[it['id']] = s.read('kx_path', {'id': it['id']}) + s.read('kx_browse', {'id': it['id'], 'limit': 60})
            elif it.get('search', '').strip():
                out['search:' + it['search']] = s.read('kx_search', {'text': it['search'], 'limit': 12})
        except (ValueError, OSError) as e:
            out[it.get('id') or 'search:' + it.get('search', '')] = f'error: {e}'
    return out


def register(root, cards):
    path = Path(root) / store.SOURCES
    with kx._Lock(Path(root) / kx.LOCK_FILE):
        have = []
        if path.exists():
            have = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        by = {c['id']: c for c in have}
        added, extended, problems = [], [], []
        for c in cards:
            old = by.get(c['id'])
            if old is None:
                p = store.card_problems(c)
                if p:
                    problems.append(p)
                    continue
                have.append(c)
                by[c['id']] = c
                added.append(c['id'])
            else:
                locs = {s['locator'] for s in old['sections']}
                new = [s for s in c['sections'] if s['locator'] not in locs and s.get('gist')]
                if new:
                    old['sections'] += new
                    extended.append(c['id'])
        tmp = path.with_name(path.name + '.video-tmp')
        tmp.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in have), encoding='utf-8')
        os.replace(tmp, path)
    return dict(added=added, extended=extended, problems=problems)


def cite_targets(tree, text, nodes):
    """The nodes one attach wrote that a cluster's evidence is cited on. A first split keeps the old leaf as one child
    and a new category brings sibling leaves, so of several written nodes only the leaf closest to the cluster's
    title and statement (`text`) is cited; the old leaf and siblings the evidence does not show get no reference."""
    leaves = [n for n in nodes if n in tree and tree.get(n)['kind'] == 'leaf']
    if len(nodes) < 2 or not leaves:
        return list(nodes)
    want = {k: {'en': text.get(k) or ''} for k in ('title', 'statement')}
    return [max(leaves, key=lambda n: checks.similarity(tree.get(n), want))]


def cite(a, items):
    tree = store.load(a.root) if any(it.get('among') for it in items) else None
    items = [dict({k: v for k, v in it.items() if k not in ('among', 'title', 'statement')}, node=n)
             for it in items for n in (cite_targets(tree, it, it['among']) if it.get('among') else [it['node']])]
    groups = collections.defaultdict(list)
    for it in items:
        groups[(it['source'], it['locator'])].append(it)
    out = []
    for (src, loc), its in groups.items():
        s = _server(a, source=src, locator=loc)
        for it in its:
            r = s.refine({'node': it['node'], 'gist': it.get('gist') or ''})
            if r['problems'] == [f"nothing_new: {r['node']} already cites {src} {loc}"]:
                r.update(ok=True, problems=[])
            s._log({'tool': 'kx_refine', 'args': {'node': it['node'], 'gist': it.get('gist')}, 'result': r,
                    'by': 'video-pipeline cite'})
            out.append(dict(node=it['node'], source=src, locator=loc, ok=r['ok'], cited=r['cited'],
                            problems=r['problems']))
    return out


def stats(root, prefix):
    tree = store.load(root)
    by_depth, by_branch, cited = collections.Counter(), collections.Counter(), {}
    for i, n in tree.nodes.items():
        by_depth[store.depth(i)] += 1
        by_branch[i.split('.')[0]] += 1
        srcs = sorted({r.get('source') for r in n.get('refs', []) if r.get('kind') in ('paper', 'video')
                       and str(r.get('source', '')).startswith(prefix)}) if prefix else []
        if srcs:
            cited[i] = srcs
    return dict(nodes=len(tree.nodes), by_depth=dict(sorted(by_depth.items())), by_branch=dict(sorted(by_branch.items())),
                cited=cited)


def label_ledger(root, request):
    """Reserve video/window keys on the tree host before any non-idempotent attach call."""
    import sqlite3
    owner, action = request['owner'], request['action']
    accepted = []
    db = sqlite3.connect(Path(root) / 'video-labels.sqlite')
    try:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS labels (key TEXT PRIMARY KEY, owner TEXT, state TEXT)')
            db.execute('BEGIN IMMEDIATE')
            for key in request['keys']:
                row = db.execute('SELECT owner,state FROM labels WHERE key=?', (key,)).fetchone()
                if action == 'claim':
                    if row is None:
                        db.execute('INSERT INTO labels VALUES (?,?,?)', (key, owner, 'claimed'))
                    elif row[1] == 'done':
                        continue
                    elif row != (owner, 'claimed'):
                        raise ValueError(f'{key} {row[1]} in {row[0]}; inspect its round and kx logs, then release the key after reconciliation or ask the operator')
                    accepted.append(key)
                elif row and row[0] == owner:
                    db.execute('UPDATE labels SET state=? WHERE key=?', (action, key))
                else:
                    raise ValueError(f'{key} has no claim for {owner}')
    finally:
        db.close()
    return accepted


def main(argv=None):
    p = argparse.ArgumentParser(prog='treeops', description=__doc__.splitlines()[0])
    p.add_argument('cmd', choices=('outline', 'context', 'register', 'cite', 'stats', 'label-ledger'))
    p.add_argument('--root', required=True)
    p.add_argument('--index', required=True)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--prefix', default='')
    p.add_argument('--log')
    p.add_argument('--session')
    p.add_argument('--prompt-sha')
    a = p.parse_args(argv)
    req = json.loads(sys.stdin.read() or 'null') if a.cmd in ('context', 'register', 'cite', 'label-ledger') else None
    if a.cmd == 'outline':
        res = outline(a.root, a.depth)
    elif a.cmd == 'label-ledger':
        res = label_ledger(a.root, req)
    elif a.cmd == 'context':
        res = context(a, req)
    elif a.cmd == 'register':
        res = register(a.root, req)
    elif a.cmd == 'cite':
        res = cite(a, req)
    else:
        res = stats(a.root, a.prefix)
    sys.stdout.write(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
