"""`ars knowledge ...` / `ars tree ...`: bounded queries on any ars.ktree.v2 tree (the knowledge tree by default,
--root for another, e.g. content/capabilities) through its derived index, one process per call. `links`, `impact`
and `check` without --root cover every tree under content/ (README "Code links")."""
import argparse
import json
import sys
from pathlib import Path


def _facts(pairs, profile=None):
    """{tag: value or [values]}: a key given twice holds both; --profile (human, or a robot pack id) gives the body's
    capability facts first, --tag pairs replace them per key."""
    out = {}
    if profile:
        from ars.agent_workflows_verified.knowledge import capability
        out = {k: sorted(v) for k, v in capability.body_facts(profile).items()}
    given = {}
    for pair in pairs or ():
        k, sep, v = pair.partition('=')
        if not sep or not k:
            raise SystemExit(f'--tag needs key=value, got {pair!r}')
        given.setdefault(k, []).append(v)
    out.update(given)
    return {k: v[0] if len(v) == 1 else v for k, v in out.items()}


ENGLISH = False  # --english: the agent view, English text only (agent tools pass it; README "File format")
CARDS = False  # a capability tree: get prints the node card, browse/search rows carry markers (card.py)


def _title(t):
    return t['en'] if ENGLISH else f'{t["zh"]} | {t["en"]}'


def _path(path, lang):
    return ' > '.join(p['title']['en' if ENGLISH else lang] for p in path)


def _fields(out, n, indent):
    e = n.get('entry')
    if e:  # how one instance is built first (card.py, entry); `missing` is maintainer data, not shown here
        e = e if isinstance(e, dict) else {'kind': e}
        out.write(f'{indent}entry: {e.get("kind")}' + ''.join(f' | {k}: {e[k]}' for k in ('ref', 'run', 'goal')
                                                             if e.get(k) and e.get('kind') != 'none') + '\n')
    for k in ('summary', 'how_to_use', 'tests', 'statement', 'example', 'split', 'note'):
        if k in n:
            v = n[k]
            if not isinstance(v, dict):
                text = v
            elif ENGLISH or 'zh' not in v:
                text = v['en']
            else:
                text = f'{v["zh"]} / {v["en"]}'
            out.write(f'{indent}{k}: {text}\n')
    if n.get('errors'):
        out.write(f'{indent}errors:\n')
        for e in n['errors']:
            out.write(f"{indent}  - {e['signature']} -> {e['cause']} | fix: {e['fix']}\n")


def _json(value):
    """JSON of a reply; in the agent view every node text is its English string and review history is left out."""
    from ars.agent_workflows_verified.knowledge import store
    if ENGLISH:
        value = [store.english_view(v) for v in value] if isinstance(value, list) else store.english_view(value)
    return json.dumps(value, ensure_ascii=False)


def _marks(idx, node_id):
    """'  (3 testpoints; errors: 2; example)' on a capability-tree row (card.marks), '' elsewhere."""
    if not CARDS or idx is None:
        return ''
    from ars.agent_workflows_verified.knowledge import card
    m = card.marks(idx, node_id)
    return f'  ({m})' if m else ''


def _rows(out, view, idx=None):
    for r in view['rows']:
        out.write(f'  {r["id"]}  {_title(r["title"])}  [{r["kind"]}, {r["children"]}]  {r.get("brief", "")}'
                  f'{_marks(idx, r["id"])}\n')
    if view['next']:
        out.write(f'(more: --after {view["next"]})\n')


def _redirect(args, moves, idx):
    """Old ids in the arguments (the node id, --under) follow kx_regroup's moves (<root>/moves.jsonl) to their
    current ids; yields (old, new) for each one rewritten."""
    from ars.agent_workflows_verified.knowledge import store
    if not moves:
        return

    def exists(node_id):
        try:
            idx.node(node_id)
            return True
        except KeyError:
            return False
    for name in ('id', 'under'):
        old = getattr(args, name, None)
        new = old and store.resolve(old, moves, exists)
        if new and new != old:
            setattr(args, name, new)
            yield old, new


def _all_roots():
    """Every ars.ktree.v2 tree under content/ of the checkout (the knowledge and capability trees, and any later one)."""
    from ars.agent_workflows_verified.knowledge import links, store
    out = []
    for schema in sorted((links.repo_root() / 'content').glob('*/schema.json')):
        try:
            ok = json.loads(schema.read_text(encoding='utf-8')).get('schema') == store.SCHEMA
        except ValueError:
            ok = False
        if ok and (schema.parent / store.TREE_DIR).is_dir():
            out.append(schema.parent)
    return out


def _is_capability_tree(root):
    """A capability tree (schema.json `tree` is ars.captree.*): `check` also checks its node roles."""
    try:
        return json.loads((Path(root) / 'schema.json').read_text(encoding='utf-8')).get('tree', '').startswith('ars.captree')
    except (OSError, ValueError):
        return False


def _link_query(text):
    """(file, target) for `ars tree links`: a path (a directory gets a trailing /), or a symbol, module or tool."""
    from ars.agent_workflows_verified.knowledge import links
    repo = links.repo_root()
    if ':' in text or (text.startswith('ars_') and '/' not in text and '.' not in text):
        return '', text
    if '/' not in text and '.' in text and not (repo / text).exists():
        return links.module_file(text, repo) or text.replace('.', '/') + '.py', ''
    rel = Path(text).resolve().relative_to(repo.resolve()).as_posix() if Path(text).is_absolute() else text.strip('/')
    return rel + '/' if (repo / rel).is_dir() else rel, ''


def parser():
    p = argparse.ArgumentParser(prog='ars knowledge', description='Query an ars.ktree.v2 tree (default: content/knowledge/).')
    p.add_argument('--root', help='tree root (default: ARS_KNOWLEDGE_ROOT, else ARS_CATALOGUE_ROOT/content/knowledge, '
                   'else content/knowledge of this checkout)')
    p.add_argument('--index', help='index file (default: ARS_KNOWLEDGE_INDEX, ARS_CACHE_ROOT/knowledge, build/)')
    p.add_argument('--json', action='store_true', help='print JSON instead of one line per row')
    p.add_argument('--english', action='store_true', help='English text only also in the JSON output, no review history '
                   '(without it only the JSON output holds both languages)')
    ops = p.add_subparsers(dest='op', required=True)
    v = ops.add_parser('video').add_subparsers(dest='video_op', required=True).add_parser('labels')
    query = v.add_mutually_exclusive_group(required=True)
    query.add_argument('--video')
    query.add_argument('--source')
    v.add_argument('--episode', type=int)
    v.add_argument('--labels', type=Path, help='video label directory on the data host')
    s = ops.add_parser('search', help='ranked search (CJK substring, typo-tolerant English, AND of terms), then '
                       'loose hits when the exact ones do not fill the page')
    s.add_argument('text', nargs='+')
    s.add_argument('--under', default='', help='only this subtree')
    s.add_argument('--kind', action='append', help='category, decompose, choice or leaf (repeatable)')
    s.add_argument('--level', type=int, action='append', help='tree level 1-10 (repeatable)')
    s.add_argument('--tag', action='append', help='key=value: drop hits whose tag filters reject it')
    s.add_argument('--limit', type=int, default=20)
    s.add_argument('--offset', type=int, default=0)
    s.add_argument('--fuzzy', action='store_true', help='also run the loose pass when the exact hits fill the page')
    s.add_argument('--path-lang', choices=('zh', 'en'), default='zh')
    b = ops.add_parser('browse', help='a node with a page of its children ("" = the top branches)')
    b.add_argument('id', nargs='?', default='')
    b.add_argument('--limit', type=int, default=50)
    b.add_argument('--after', default='', help='continue after this child id')
    g = ops.add_parser('get', help='one stored node with its ancestors; on a capability tree its card (card.py)')
    g.add_argument('id')
    g.add_argument('--details', action='store_true', help='capability card: also the maintainers links')
    g.add_argument('--raw', action='store_true', help='capability tree: the stored node instead of its card')
    pa = ops.add_parser('path', help='the ancestors of a node, top down, with their summaries and splits')
    pa.add_argument('id')
    sb = ops.add_parser('siblings', help="a page of the other children of a node's parent")
    sb.add_argument('id')
    sb.add_argument('--limit', type=int, default=50)
    sb.add_argument('--after', default='', help='continue after this sibling id')
    a = ops.add_parser('applicable', help='leaves whose own and ancestor tag filters admit the facts')
    a.add_argument('--tag', action='append', help='key=value fact (repeatable; a key given twice holds both)')
    a.add_argument('--profile', help="a body's capability facts: human (capability.json) or a robot pack id")
    a.add_argument('--under', default='')
    a.add_argument('--limit', type=int, default=50)
    a.add_argument('--after', default='')
    sm = ops.add_parser('sample', help='draw nodes at random (seeded; uniform, balanced over subtrees, or fresh)')
    sm.add_argument('--under', default='', help='only this subtree')
    sm.add_argument('--kind', action='append', help='category, decompose, choice, leaf or testpoint (repeatable)')
    sm.add_argument('--level', type=int, action='append', help='tree level 1-10 (repeatable)')
    sm.add_argument('--tag', action='append', help='key=value: skip nodes whose tag filters reject it')
    sm.add_argument('--count', type=int, default=1)
    sm.add_argument('--seed', type=int, help='same seed, same tree: same draw (default: a new seed, printed)')
    sm.add_argument('--weight', choices=('uniform', 'balanced', 'fresh'), default='uniform')
    ln = ops.add_parser('links', help='reverse links: the nodes whose binds point at a path, module, symbol or tool')
    ln.add_argument('target', help='repository path (file or directory), module, module:symbol, or agent tool name')
    im = ops.add_parser('impact', help='the nodes whose bound code, files or doc sections changed (what to update)')
    im.add_argument('changes', nargs='*', help='git revisions or a range for git diff (default: merge base with '
                    'origin/main, i.e. this branch incl. uncommitted edits), or repository paths taken whole')
    im.add_argument('--strict', action='store_true', help='exit 1 when a node is NOT updated and not acknowledged '
                    '(--ack, or a "Tree-ack: <id>, ..." line in a commit message of the range): strict mode')
    im.add_argument('--ack', action='append', default=[], help='node id whose text stays right (repeatable)')
    ops.add_parser('check', help='every binding resolves (files, symbols, fields, tools, doc anchors); on the '
                   'capability tree also node roles (capability binds code, test points sit under capabilities)')
    us = ops.add_parser('usage', help='usage counts from the query log; --fold adds them into the shards')
    us.add_argument('--fold', action='store_true', help='add the unfolded counts into the shards of --root')
    us.add_argument('--mark', choices=('chosen', 'succeeded'), help='record this counter for the given ids')
    us.add_argument('ids', nargs='*')
    i = ops.add_parser('index', help='refresh (or --rebuild) the index and print its stats')
    i.add_argument('--rebuild', action='store_true')
    ops.add_parser('validate', help='load the whole tree and check it (not a query: for authors and tests)')
    w = ops.add_parser('rewrite', help='rewrite existing leaves through kx_refine')
    selection = w.add_mutually_exclusive_group(required=True)
    selection.add_argument('--ids', type=Path, help='whitespace-separated leaf ids')
    selection.add_argument('--under', help='rewrite leaves in this subtree')
    w.add_argument('--budget', type=float, required=True, help='session credit ceiling for this invocation')
    w.add_argument('--dry-run', action='store_true', help='preview the rewrites as a Markdown table')
    r = ops.add_parser('release', help='copy the validated live tree into a repository snapshot with a release note')
    r.add_argument('--from', dest='live', required=True, help='the live tree root (the data store)')
    r.add_argument('--to', help='the snapshot root (default: the tree root of this checkout)')
    r.add_argument('--audit', action='append', default=[], help='audit rows (JSON Lines) to summarise (repeatable)')
    v = ops.add_parser('view', help='read-only live web page of the tree (polls shard changes)')
    v.add_argument('--tree', choices=('capabilities', 'knowledge'), help='preview this tree under content/')
    v.add_argument('--root', default=argparse.SUPPRESS, help='tree root (same as the global --root)')
    v.add_argument('--host', default='127.0.0.1')
    v.add_argument('--port', type=int, default=18741, help='first port to try; the next 8 are tried when taken')
    return p


def _cross_tree(args, out):
    """links / impact / check over --root, or over every tree under content/ when --root is not given."""
    from ars.agent_workflows_verified.knowledge import index as ix, links, store
    roots = [Path(args.root)] if args.root else _all_roots()
    repo, rows, problems, warnings = links.repo_root(), [], [], []
    changes = None
    if args.op == 'impact':
        given = [c for c in args.changes if (repo / c).exists()]
        changes = links.changed_lines(repo, [c for c in args.changes if c not in given], given)
        acked = set(args.ack) | (links.acks(repo, args.changes) if args.strict else set())
    for root in roots:
        name = root.name
        if args.op == 'check':
            nodes = [n for shard in sorted((root / store.TREE_DIR).glob('*.jsonl')) for n in store.read_shard(shard)]
            problems += [f'{name} {p}' for p in links.problems(nodes, repo)]
            if _is_capability_tree(root):
                from ars.agent_workflows_verified.knowledge import relations
                from ars.agent_workflows_verified.knowledge import card
                problems += [f'{name} {p}' for p in store.kind_problems(nodes) + card.format_problems(nodes, repo)]
                if Path(root).resolve() == (repo / 'content' / 'capabilities').resolve():  # the checkout's own tree
                    from ars.agent_workflows_verified.knowledge import citations
                    ids = {n.get('id') for n in nodes}
                    shards = {p.stem for p in (root / store.TREE_DIR).glob('*.jsonl')}
                    problems += [f'{name} {p}' for p in citations.problems(repo, ids, store.read_moves(root), shards)]
                failed, warned = relations.lint(nodes, repo, relations.read_allow(root))
                problems += [f'{name} {p}' for p in failed]
                warnings += [f'{name} {w}' for w in warned]
            continue
        with ix.open_index(root, args.index if args.root else None) as idx:
            if args.op == 'links':
                file, target = _link_query(args.target)
                found = ix.linked(idx, file=file, target=target, below=file.endswith('/'))
                if file and not file.endswith('/'):  # a file inside a bound directory
                    parts = file.split('/')
                    for k in range(len(parts) - 1, 0, -1):
                        found += ix.linked(idx, file='/'.join(parts[:k]) + '/')
                rows += [dict(h, tree=name) for h in found]
            else:
                bound = idx.conn.execute('SELECT n.id, l.kind, l.target, l.file FROM links l JOIN nodes n '
                                         'ON n.rowid=l.node ORDER BY n.skey').fetchall()
                hits = links.impact(repo, bound, changes)
                touched = {Path(f).stem for f in changes if Path(f).parent.as_posix().endswith(f'{name}/tree')}
                names = idx.titles(hits)
                rows += [{'tree': name, 'id': i, 'title': names.get(i), 'why': why,
                          'tree_updated': store.shard_of(i) in touched, 'acked': i in acked or f'{name}:{i}' in acked}
                         for i, why in hits.items()]
    if args.json:
        out.write(json.dumps(problems if args.op == 'check' else rows, ensure_ascii=False) + '\n')
    elif args.op == 'check':
        out.write(''.join(p + '\n' for p in problems) or 'ok\n')
        out.write(''.join(f'warning: {w}\n' for w in warnings))
    elif args.op == 'links':
        for r in rows:
            out.write(f'{r["tree"]} {r["id"]}  {_title(r["title"])}  [{r["kind"]}]  {r["bind"]}: {r["target"]}\n')
        out.write('' if rows else 'no nodes bind it\n')
    else:
        for r in rows:
            state = 'shard edited' if r['tree_updated'] else 'acknowledged' if r['acked'] else 'NOT updated'
            out.write(f'{r["tree"]} {r["id"]}  {_title(r["title"])}  ({state})\n')
            out.writelines(f'    {k} {t}: {why}\n' for k, t, why in r['why'])
        out.write(f'{len(rows)} node(s) bind changed code; update their text or binds if the change alters them\n'
                  if rows else 'no tree node binds the changed code\n')
    if args.op == 'impact' and args.strict:
        left = [r for r in rows if not r['tree_updated'] and not r['acked']]
        if left:
            sys.stderr.write(f'{len(left)} node(s) NOT updated: edit them, or acknowledge each with a commit message '
                             'line "Tree-ack: <id>, ..." (or --ack <id>) when their text still holds\n')
            return 1
    return 1 if problems else 0


def main(argv=None):
    global ENGLISH, CARDS
    p = parser()
    args = p.parse_args(argv)
    ENGLISH = args.english or not args.json
    from ars.agent_workflows_verified.knowledge import store
    if args.op in ('links', 'impact', 'check'):
        if not sys.stdout.isatty() and hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8')
        return _cross_tree(args, sys.stdout)
    root = Path(args.root) if args.root else store.default_root()
    if args.op == 'view' and args.tree:
        from ars.agent_workflows_verified.knowledge import links
        if args.root:
            p.error('--tree and --root cannot be used together')
        root = links.repo_root() / 'content' / args.tree
    if args.op == 'release':
        from ars.agent_workflows_verified.knowledge import release
        try:
            note = release.release(args.live, args.to or root, args.audit)
        except ValueError as e:
            sys.stderr.write(f'release refused: {e}\n')
            return 1
        sys.stdout.write(json.dumps(note, ensure_ascii=False) + '\n')
        return 0
    if not (root / store.TREE_DIR).is_dir():
        sys.stderr.write(f'knowledge tree not found: {root / store.TREE_DIR} '
                         '(pass --root, or set ARS_CATALOGUE_ROOT to the ARS checkout)\n')
        return 2
    CARDS = _is_capability_tree(root)
    out = sys.stdout
    if not out.isatty() and hasattr(out, 'reconfigure'):
        out.reconfigure(encoding='utf-8')  # tools read the CJK titles from a pipe as UTF-8 on every host
    if args.op == 'rewrite':
        from ars.agent_workflows_verified.knowledge import rewrite
        return rewrite.run(root, args, out)
    if args.op == 'video':
        from ars.agent_workflows_verified.flows.knowledge_growth.video import labels
        if args.source and args.episode is not None:
            raise SystemExit('--episode requires --video')
        rows = labels.lookup(root, args.labels or labels.DEFAULT, video=args.video, episode=args.episode,
                             source=args.source)
        out.write(json.dumps(rows, ensure_ascii=False) + '\n')
        return 0
    if args.op == 'validate':
        problems = store.validate(store.load(root))
        out.write(json.dumps({'problems': problems}, ensure_ascii=False, indent=1) + '\n' if args.json
                  else ''.join(p + '\n' for p in problems) or 'ok\n')
        return 1 if problems else 0
    if args.op == 'view':
        from ars.agent_workflows_verified.knowledge import view
        return view.serve(root, args.index, args.host, args.port)
    from ars.agent_workflows_verified.knowledge import index as ix, usage
    with ix.open_index(root, args.index, rebuild=getattr(args, 'rebuild', False)) as idx:
        if args.op == 'usage':
            if args.mark:
                unknown = [i for i in args.ids if not idx.conn.execute('SELECT 1 FROM nodes WHERE id=?', (i,)).fetchone()]
                if unknown:
                    sys.stderr.write(f'unknown node {unknown[0]}\n')
                    return 2
                usage.record(idx.path, 'mark', args.mark, args.ids)
            if args.fold:
                out.write(json.dumps({'folded': usage.fold(root, idx.path)}) + '\n')
                return 0
            found, _ = usage.counts(idx.path, unfolded_only=False, redirects=store.redirects(root))
            rows = {}
            for (i, counter), n in sorted(found.items()):
                rows.setdefault(i, {})[counter] = n
            out.write(json.dumps({'log': str(usage.log_path(idx.path)), 'counts': rows}, ensure_ascii=False) + '\n'
                      if args.json else f'log: {usage.log_path(idx.path)}\n' + ''.join(
                          f'{i}  {c}\n' for i, c in rows.items()))
            return 0
        if args.op == 'index':
            out.write(json.dumps(ix.stats(idx), ensure_ascii=False) + '\n')
            return 0
        for old, new in _redirect(args, store.read_moves(root), idx):
            if not args.json:
                out.write(f'({old} has moved to {new})\n')
        try:
            if args.op == 'search':
                hits, info = ix.search(idx, ' '.join(args.text), limit=args.limit, offset=args.offset,
                                       under=args.under, kinds=args.kind, levels=args.level,
                                       facts=_facts(args.tag), fuzzy=args.fuzzy)
                if CARDS and hits and hits[0].get('match', 1) <= 0.80:
                    info['confidence'] = 'low'
                    if not args.json:
                        out.write('(low confidence: partial keyword matches only)\n')
                if args.json:
                    out.write(_json({'hits': hits, **info}) + '\n')
                    return 0
                for h in hits:
                    loose = f'~{h["match"]:.2f}  ' if h.get('fuzzy') else ''
                    out.write(f'{h["id"]}  {_title(h["title"])}  [{h["kind"]}]  {loose}< '
                              f'{_path(h["path"], args.path_lang)}{_marks(idx, h["id"])}\n')
                    if h.get('related'):  # neighbours to read with get: its related block says when each applies
                        out.write('    related: ' + ', '.join(f'{e["type"]} {e["id"]}' for e in h['related']) + '\n')
                if not hits:
                    out.write('no hits\n')
                for word, alts in info['typos'].items():
                    out.write(f'(typo: {word} -> {", ".join(alts)})\n')
                if info['fuzzy']:
                    out.write('(fuzzy: loose pass ran; ~share marks hits that match only part of the query)\n')
                if info['broad']:
                    out.write(f'(broad: over {ix.RANK_CAP} matches, ordered by field then tree order; '
                              'add terms or --under to rank by relevance)\n')
                if info['more']:
                    out.write(f'(more: --offset {args.offset + len(hits)})\n')
            elif args.op == 'browse':
                view = ix.browse(idx, args.id, limit=args.limit, after=args.after, lang='en' if ENGLISH else 'zh')
                if CARDS and view.get('kind') == 'testpoint':  # the entry it inherits shows as well as its own
                    from ars.agent_workflows_verified.knowledge import card
                    view['entry'] = card.entry_view(idx, idx.node(args.id))
                usage.record(idx.path, 'browse', 'retrieved', [args.id])
                if args.json:
                    out.write(_json(view) + '\n')
                    return 0
                if args.id:
                    out.write(f'{args.id}  {_title(view["title"])}  [{view["kind"]}, {view["children"]} children]'
                              f'{_marks(idx, args.id)}\n')
                    if view['path']:
                        out.write(f'path: {_path(view["path"], "zh")}\n')
                    _fields(out, view, '')
                    if view.get('aliases'):
                        out.write('aliases: ' + ', '.join(view['aliases']) + '\n')
                _rows(out, view, idx)
            elif args.op == 'siblings':
                view = ix.siblings(idx, args.id, limit=args.limit, after=args.after, lang='en' if ENGLISH else 'zh')
                if args.json:
                    out.write(_json(view) + '\n')
                    return 0
                out.write(f'siblings of {args.id} under {view["parent"] or "(top)"}:\n')
                _rows(out, view)
            elif args.op == 'path':
                path = ix.ancestors(idx, args.id)
                if args.json:
                    out.write(_json(path) + '\n')
                    return 0
                for n in path:
                    out.write(f'{n["id"]}  {_title(n["title"])}  [{n["kind"]}]\n')
                    _fields(out, n, '  ')
            elif args.op == 'get':
                if CARDS and not args.raw:
                    from ars.agent_workflows_verified.knowledge import card
                    node = card.card(idx, args.id, details=args.details, english=ENGLISH)
                else:
                    node = ix.get(idx, args.id)
                    node = store.english_view(node) if ENGLISH else node
                out.write(json.dumps(node, ensure_ascii=False, indent=None if args.json else 1) + '\n')
                usage.record(idx.path, 'get', 'retrieved', [args.id])
            elif args.op == 'sample':
                hits, info = ix.sample(idx, count=args.count, under=args.under, kinds=args.kind, levels=args.level,
                                       facts=_facts(args.tag), seed=args.seed, weight=args.weight)
                usage.record(idx.path, 'sample', 'chosen', [h['id'] for h in hits])
                if args.json:
                    out.write(_json({'hits': hits, **info}) + '\n')
                    return 0
                for h in hits:
                    out.write(f'{h["id"]}  {_title(h["title"])}  [{h["kind"]}]  < {_path(h["path"], "zh")}\n')
                out.write(f'(seed {info["seed"]}; {info["candidates"]} candidates; weight {info["weight"]})\n')
            elif args.op == 'applicable':
                hits, nxt = ix.applicable(idx, _facts(args.tag, args.profile), under=args.under,
                                          limit=args.limit, after=args.after)
                if args.json:
                    out.write(_json({'hits': hits, 'next': nxt}) + '\n')
                    return 0
                for h in hits:
                    out.write(f'{h["id"]}  {_title(h["title"])}\n')
                if nxt:
                    out.write(f'(more: --after {nxt})\n')
        except KeyError as e:
            sys.stderr.write(f'unknown node {e.args[0]}\n')
            return 2
        except ValueError as e:
            sys.stderr.write(f'{e}\n')
            return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
