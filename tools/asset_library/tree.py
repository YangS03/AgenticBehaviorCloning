"""Manage a dedicated asset tree using ARS knowledge expansion and its change log."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from ars.agent_workflows_verified.knowledge import store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx

MARKER = 'asset-records'


def seed(root, taxonomy):
    root.mkdir(parents=True, exist_ok=False)
    (root / MARKER).mkdir()
    (root / 'schema.json').write_text(json.dumps(dict(schema=store.SCHEMA)))
    (root / store.POLICY).write_text(json.dumps(dict(schema=store.POLICY_SCHEMA, ladder='default')))
    nodes = []

    def visit(items, parent=''):
        for i, item in enumerate(items, 1):
            ident = f'{parent}.{i}' if parent else str(i)
            node = dict(id=ident, parent=parent, kind='category', title=item['title'], summary=item['summary'],
                        owner=store.owner_for(ident), refs=[], tags={}, usage=dict.fromkeys(store.USAGE, 0))
            if item.get('split'):
                node['split'] = item['split']
            nodes.append(node)
            visit(item.get('children', []), ident)
    visit(taxonomy)
    store.write_tree(root, nodes)


def place(root, node, record, *, reclassify=False):
    with kx._Lock(root / kx.LOCK_FILE):
        tree = store.load(root)
        changed = {i: n for i, n in tree.nodes.items() if 'status' in n}
        if changed:
            updated = {i: {k: v for k, v in n.items() if k != 'status'} for i, n in changed.items()}
            tree.nodes.update(updated)
            kx._write_shards(root, tree.nodes, {store.shard_of(i) for i in changed})
            kx._log_change(root, 'asset-placement', 'retire_node_status', node, changed, updated)
    if tree.children(node):
        raise ValueError('Select a terminal object category')
    source = record['source']
    locator = record['asset_id']
    dataset = hashlib.sha256(source.encode()).hexdigest()
    card = dict(id=dataset, title=source, url=record['url'], read_depth='sections',
                sections=[dict(locator=locator, gist=record['name'])])
    server = kx.Server(root, root / 'index.sqlite', root / 'kx.jsonl', 'asset-placement', 'asset-tree',
                       source=dataset, locator=locator)
    for i,n in tree.nodes.items():
        if i != node and any((r.get('source'),r.get('locator')) == (dataset,locator) for r in n['refs']):
            if not reclassify and not node.startswith(i+'.'):
                raise ValueError(f'Already placed at {i}')
            with kx._Lock(root / kx.LOCK_FILE):
                current=store.load(root)
                before={k:current.get(k) for k in (i,node)}
                ref=next(r for r in before[i]['refs'] if (r.get('source'),r.get('locator'))==(dataset,locator))
                after={i:dict(before[i],refs=[r for r in before[i]['refs'] if r!=ref]),
                       node:dict(before[node],refs=[*before[node]['refs'],ref])}
                current.nodes.update(after)
                kx._write_shards(root,current.nodes,{store.shard_of(k) for k in after})
                change=kx._log_change(root,'asset-placement','relocate_record',node,before,after)
            if not reclassify:
                return dict(ok=True,node=node,change=change)
            tree=current
            break
    from ars.agent_workflows_verified.flows.knowledge_growth.video.treeops import register
    result = register(root, [card])
    if result['problems']:
        raise ValueError(result['problems'])
    path = root / MARKER / dataset / (hashlib.sha256(locator.encode()).hexdigest()+'.json')
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(path)
    if any((r.get('source'),r.get('locator'))==(dataset,locator) for r in tree.get(node)['refs']):
        return dict(ok=True,node=node)
    return server.refine(dict(node=node, gist=record['name']))


def records(root):
    tree = store.load(root)
    for node in tree.nodes.values():
        for ref in node['refs']:
            path = root / MARKER / ref['source'] / (hashlib.sha256(ref['locator'].encode()).hexdigest()+'.json')
            if path.is_file():
                yield dict(json.loads(path.read_text()), category=node['id'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['init','place','query','dedup','audit','outline'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--category')
    p.add_argument('--tag', action='append', default=[])
    p.add_argument('--license')
    p.add_argument('--format')
    p.add_argument('--open-only', action='store_true')
    p.add_argument('--articulated', choices=['yes','no'])
    for axis in ('width','depth','height'):
        p.add_argument('--' + axis, type=float, nargs=2)
    a = p.parse_args()
    root = a.root
    if a.action == 'init':
        seed(root, json.load(sys.stdin))
        out = kx.report_rot(root)
    elif not (root / MARKER).is_dir():
        p.error('select a dedicated asset tree')
    elif a.action == 'place':
        import fcntl
        with (root / 'placement.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            out = place(root, a.category, json.load(sys.stdin))
    elif a.action == 'audit':
        out = kx.report_rot(root)
    elif a.action == 'outline':
        from ars.agent_workflows_verified.flows.knowledge_growth.video.treeops import outline
        out = outline(root, 3).splitlines()
    elif a.action == 'dedup':
        from difflib import SequenceMatcher
        from itertools import product
        from math import floor
        groups={}
        out=[]
        for r in records(root):
            if not r.get('mesh_hash') or not r.get('dimensions_m'): continue
            cell=tuple(floor(x/.005) for x in r['dimensions_m'])
            for delta in product((-1,0,1),repeat=3):
                nearby=tuple(a+b for a,b in zip(cell,delta))
                for prev in groups.get(nearby,[]):
                    if max(abs(x-y) for x,y in zip(prev['dimensions_m'],r['dimensions_m']))>.005: continue
                    exact=prev['mesh_hash']==r['mesh_hash']
                    similarity=SequenceMatcher(None,prev['name'].split('/')[-1].lower(),r['name'].split('/')[-1].lower()).ratio()
                    bits=[int(row.get('surface_signature') or '0',16) for row in (prev,r)]
                    union=(bits[0]|bits[1]).bit_count()
                    overlap=(bits[0]&bits[1]).bit_count()/union if union else None
                    if exact or (overlap is not None and overlap>=.85 and similarity>=.5):
                        out.append(dict(pair=[prev['url'],r['url']],same_hash=exact,surface_overlap=overlap,name_similarity=similarity))
            groups.setdefault(cell,[]).append(r)
    else:
        out = []
        for r in records(root):
            if a.category and r['category'] != a.category and not r['category'].startswith(a.category+'.'): continue
            if not set(a.tag).issubset(r['tags']): continue
            if a.license and r['license'] != a.license: continue
            if a.format and not r['outputs'].get(a.format): continue
            if a.open_only and r['gated'] is not False: continue
            if a.articulated and r['articulated'] is not (a.articulated=='yes'): continue
            if any(bound and (not r.get('dimensions_m') or not bound[0] <= r['dimensions_m'][i] <= bound[1])
                   for i,bound in enumerate((a.width,a.depth,a.height))): continue
            out.append(r)
    print(json.dumps(out, ensure_ascii=False))
    if isinstance(out,dict) and out.get('ok') is False: sys.exit(1)


if __name__ == '__main__':
    main()
