"""Text pipeline commands that run on the tree host (where the tree, the units of docs.py and the kx logs live).

  outline --root R                          levels 1-3 of the tree with the size of each subtree (rank prompt)
  items --units U --stage doc|unit [--sources a,b | --from-stdin]   one tab-separated line per document or unit
                                            for the rank pass (doc stage: all, or only the listed sources)
  prepare --root R --units U --unit ID --work W --session S [--gist G]
                                            add the unit's source card and section (under the kx lock), make the
                                            session dir, print the unit as JSON
  counts --units U                          {source: number of units}
  logs --work W                             every log line of a run: attach sessions and passes (for metrics)
  reports --work W --kind K [--sub S]       the kx_report calls of one kind (default: attach sessions)
  cards --root R --ids a,b                  the source cards: id, title, url
  redirects --root R                        retired ids and their current ids
  written --root R --work W [--since S]     nodes the run's attach sessions (from S on) wrote or rewrote, by current
                                            id, with kind, level and whether the text is over the length limits
  wide --root R                             parents below the reviewed levels with more children than the cap
  show --root R --ids a,b                   nodes with their ancestor path and text (wave spot checks)
  excerpt --units U --unit ID --at p4-p6    the numbered paragraphs a paper ref's `at` names (checking support)
  census --root R                           text-sourced nodes now in the tree: by status, depth and branch
  sparse --root R --n N [--since T]          pull-growth targets picked by structure, with why (see sparse())
  corpus --root R --units U --ids a,b [--k K]   the units of the corpus that best match each target's terms
  size --root R --ids a,b                   nodes below each id and the paper refs on its subtree
  subtrees --root R --n N [--work W] [--seed S] [--min-level L] [--nodes ID,...]
                                            audit samples: categories with two or more children, half uniform, half
                                            weighted by growth, with their children"""
import argparse
import heapq
import json
import math
import os
import re
import random
from itertools import zip_longest
import sys
from collections import Counter
from pathlib import Path

from ars.agent_workflows_verified.knowledge import capability, store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx
from ars.agent_workflows_verified.flows.knowledge_growth.expand.session import load_config
from ars.agent_workflows_verified.flows.knowledge_growth.text import docs


def outline(root):
    tree = store.load(root)
    size = {}
    for i in tree.nodes:
        parts = i.split('.')
        for d in range(1, min(len(parts), 3) + 1):
            k = '.'.join(parts[:d])
            size[k] = size.get(k, 0) + 1
    lines = []
    for i in sorted((i for i in tree.nodes if store.depth(i) <= 3), key=store.key):
        n = tree.get(i)
        lines.append(f'{"  " * (store.depth(i) - 1)}{i} {n["title"]["zh"]} | {n["title"]["en"]} '
                     f'({size.get(i, 1) - 1} below)')
    return '\n'.join(lines) + '\n'


def _clean(text, n):
    return ' '.join(str(text).split())[:n].replace('\t', ' ')


def items(units, stage, sources=None):
    """Rank items: every document (doc stage; only `sources` when given), or the units of `sources` (unit stage)."""
    out = []
    if stage == 'doc':
        keep = set(sources or ())
        for line in (Path(units) / 'docs.jsonl').read_text(encoding='utf-8').splitlines():
            d = json.loads(line)
            if keep and d['source'] not in keep:
                continue
            out.append('\t'.join([d['source'], d['site'] or d['kind'], _clean(d['title'], 120), str(d['chars']),
                                  _clean(' | '.join(d['headings'][:12]), 300), _clean(d['lead'], 160)]))
    else:
        keep = set(sources or ())
        for line in (Path(units) / 'units.jsonl').read_text(encoding='utf-8').splitlines():
            u = json.loads(line)
            if u['source'] in keep:
                out.append('\t'.join([u['unit'], _clean(u['title'], 80), _clean(u['locator'], 80), str(u['chars']),
                                      _clean(u['heading'], 200), _clean(u['lead'], 200)]))
    return '\n'.join(out) + '\n'


def add_section(root, card_id, title, url, locator, gist):
    """Add a source card or one section of it to <root>/sources.jsonl, under the same lock as kx writes."""
    path = Path(root) / store.SOURCES
    with kx._Lock(Path(root) / kx.LOCK_FILE):
        cards = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()] \
            if path.exists() else []
        card = next((c for c in cards if c['id'] == card_id), None)
        if card is None:
            card = {'id': card_id, 'title': title or card_id, 'url': url or card_id, 'read_depth': 'sections',
                    'sections': []}
            cards.append(card)
        if locator not in {s['locator'] for s in card['sections']}:
            card['sections'].append({'locator': locator, 'gist': gist})
            problem = store.card_problems(card)
            if problem:
                raise ValueError(problem)
            tmp = path.with_name(path.name + '.kx-tmp')
            tmp.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cards), encoding='utf-8')
            os.replace(tmp, path)


def prepare(root, units, unit_id, work, session, gist=None):
    u = docs.load_unit(units, unit_id)
    add_section(root, u['source'], u['title'], u['url'], u['locator'], gist or f'Section {u["heading"]}.')
    (Path(work) / 'sessions' / session).mkdir(parents=True, exist_ok=True)
    return {k: u[k] for k in ('unit', 'source', 'title', 'url', 'kind', 'site', 'locator', 'heading', 'chars',
                              'text', 'licence')}


def logs(work):
    out = []
    for sub in ('sessions', 'passes'):
        for path in sorted((Path(work) / sub).glob('*/log.jsonl')):
            out += [l for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    return '\n'.join(out) + '\n'


def reports(work, kind, sub='sessions'):
    """[{session, t, node, target, note}] of the kx_report calls of `kind` in the logs under <work>/<sub>."""
    out = []
    for path in sorted((Path(work) / sub).glob('*/log.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            e = json.loads(line) if line.strip() else {}
            a = e.get('args') or {}
            if e.get('tool') == 'kx_report' and a.get('kind') == kind:
                out.append({'session': e.get('session'), 't': e.get('t'), 'node': a.get('node'),
                            'target': a.get('target'), 'note': a.get('note')})
    return out


TEXT_CONFIG = Path(__file__).resolve().parent / 'config.json'


def written(root, work, since=None):
    """[{id, kind, level, long, l3}] for nodes the attach sessions wrote (kx_submit) or rewrote (kx_refine with text),
    by current id; nodes since removed are left out. `since`: only sessions from that name on (e.g. s0085)."""
    tree, moves, config = store.load(root), store.read_moves(root), load_config(TEXT_CONFIG)
    seen = []
    for line in logs(work).splitlines():
        e = json.loads(line)
        r = e.get('result') or {}
        if not str(e.get('session', '')).startswith('s') or not r.get('ok') or (since and e['session'] < since):
            continue
        ids = r.get('ids', []) if e.get('tool') == 'kx_submit' and not r.get('review') else \
            [r['node']] if e.get('tool') == 'kx_refine' and r.get('fields') else []
        for i in ids:
            i = store.resolve(i, moves, tree.__contains__)
            if i in tree and i not in seen:
                seen.append(i)
    out = []
    for i in sorted(seen, key=store.key):
        n = tree.get(i)
        out.append({'id': i, 'kind': n['kind'], 'level': store.depth(i), 'flagged': 'flag' in n,
                    'long': bool(checks.length_problems(n, config)), 'l3': '.'.join(i.split('.')[:3])})
    return out


def wide(root):
    tree, config = store.load(root), load_config(TEXT_CONFIG)
    cap = checks.limits(config)['max_children']
    out = []
    for i in sorted(tree.nodes, key=store.key):
        k = len(tree.children(i))
        if k > cap:
            out.append({'parent': i, 'count': k, 'cap': cap, 'split': (tree.get(i).get('split') or {}).get('en', '')})
    return out


def show(root, ids):
    tree = store.load(root)
    out = []
    for i in ids:
        if i not in tree:
            out.append({'id': i, 'missing': True})
            continue
        n = tree.get(i)
        out.append({'id': i, 'kind': n['kind'], 'flagged': 'flag' in n,
                    'path': ' > '.join(tree.get(a)['title']['zh'] for a in tree.path(i)),
                    'title': n['title'], 'text': n.get('statement') or n.get('summary'),
                    'sources': [r.get('source') for r in n.get('refs', []) if r.get('kind') == 'paper']})
    return out


def census(root):
    """Nodes citing a text source (wiki page or K-id document): counts by depth and branch."""
    tree = store.load(root)
    rows = {'nodes': len(tree.nodes), 'text_nodes': 0, 'depth': {}, 'branch': {}}
    for i, n in tree.nodes.items():
        if any(r.get('kind') == 'paper' and str(r.get('source', '')).startswith(('wiki:', 'K'))
               for r in n.get('refs', [])):
            rows['text_nodes'] += 1
            for k, v in (('depth', store.depth(i)), ('branch', i.split('.')[0])):
                rows[k][str(v)] = rows[k].get(str(v), 0) + 1
    rows['wide_parents'] = len(wide(root))
    return rows


def _line_text(n):
    text = n.get('statement') or n.get('summary') or {}
    text = text if isinstance(text, str) else text.get('zh') or text.get('en') or ''
    split = n.get('split') or {}
    return text, (split.get('zh') or '') + (' / ' + split['en'] if split.get('en') else '')


def subtrees(root, n, work=None, seed=0, min_level=3, nodes=()):
    """Audit samples: categories at min_level or deeper with two or more children, not flagged. Half (rounded
    up) are drawn uniformly; the rest by growth, each category weighted by the grown nodes directly under it (written
    by the run's attach sessions when `work` is given, or in an after of the change log), without repeats; the two
    halves alternate, so a run cut short by its budget keeps both. `nodes` (e.g. an earlier audit's, for a paired
    re-audit) replaces the draw: those still in the tree, weighting 'paired'. Each sample: the category's path,
    title, text and split, and its children with their text, split and children's titles."""
    tree = store.load(root)
    grown = Counter()
    ids = [r['id'] for r in written(root, work)] if work else []
    for c in store.read_changes(root):
        ids += [i for i, v in (c.get('after') or {}).items() if v is not None]
    for i in set(ids):
        if i in tree:
            grown[tree.get(i)['parent']] += 1
    pool = [i for i in sorted(tree.nodes, key=store.key) if store.depth(i) >= min_level and
            tree.get(i)['kind'] == 'category' and 'flag' not in tree.get(i) and len(tree.children(i)) >= 2]
    rng = random.Random(seed)
    uniform = rng.sample(pool, min(n - n // 2, len(pool)))
    rest, weighted = [i for i in pool if i not in uniform and grown[i]], []
    while rest and len(weighted) < n // 2:
        weighted.append(rest.pop(rng.choices(range(len(rest)), weights=[grown[i] for i in rest])[0]))
    if nodes:
        picked = [('paired', i) for i in nodes if i in tree]
    else:
        picked = [p for pair in zip_longest([('uniform', i) for i in uniform], [('growth', i) for i in weighted])
                  for p in pair if p]
    return audit_snapshots(tree, picked, grown)


def audit_snapshots(tree, picked, grown):
    out = []
    for how, i in picked:
        c = tree.get(i)
        text, split = _line_text(c)
        kids = []
        for k in tree.children(i):
            kn = tree.get(k)
            ktext, ksplit = _line_text(kn)
            kids.append({'id': k, 'kind': kn['kind'], 'title': kn['title'], 'text': ktext, 'split': ksplit,
                         'flagged': 'flag' in kn,
                         'children': [tree.get(g)['title'].get('zh', '') for g in tree.children(k)]})
        out.append({'id': i, 'level': store.depth(i), 'weighting': how, 'weight': grown[i],
                    'path': ' > '.join(tree.get(a)['title'].get('zh', '') for a in tree.path(i)),
                    'title': c['title'], 'text': text, 'split': split, 'children': kids})
    return out


def sparse(root, n, since=None, levels=(3, 4), max_below=3, skip=('6',)):
    """Pull-growth targets: categories at `levels` with at most `max_below` nodes below them, none of them
    flagged, none touched by a change line from `since` on (ISO time), outside the `skip` branches; the level-2
    branches take turns, the sparsest first. Each: {id, level, children, below, split, why}."""
    tree = store.load(root)
    touched = {i for c in store.read_changes(root) if since and c.get('t', '') >= since
               for i in list(c.get('before') or {}) + list(c.get('after') or {})}
    below, held = Counter(), set()
    for i, nd in tree.nodes.items():
        parts = i.split('.')
        for k in range(1, len(parts)):
            below['.'.join(parts[:k])] += 1
            if 'flag' in nd:
                held.add('.'.join(parts[:k]))
    hot = {'.'.join(i.split('.')[:k]) for i in touched for k in range(1, i.count('.') + 2)}
    by = {}
    for i, nd in tree.nodes.items():
        if nd['kind'] != 'category' or store.depth(i) not in levels or below[i] > max_below or i.split('.')[0] in skip \
                or 'flag' in nd or i in held or i in hot:
            continue
        kids = len(tree.children(i))
        why = (f'level {store.depth(i)} category with {kids} children and {below[i]} nodes below'
               + ('' if nd.get('split') else ', no split'))
        by.setdefault('.'.join(i.split('.')[:2]), []).append(
            {'id': i, 'level': store.depth(i), 'children': kids, 'below': below[i], 'split': bool(nd.get('split')),
             'why': why})
    turns = [sorted(v, key=lambda r: (r['below'], store.key(r['id']))) for _, v in
             sorted(by.items(), key=lambda kv: store.key(kv[0]))]
    return [r for turn in zip_longest(*turns) for r in turn if r][:n]


def _terms(nd):
    """(phrases, words) a target is looked up by: its titles and aliases, and the longer words of its English title."""
    al = nd.get('aliases') or []
    al = [x for v in al.values() for x in v] if isinstance(al, dict) else al
    phrases = [nd['title'].get('zh', ''), nd['title'].get('en', '').lower()] + [str(x).lower() for x in al]
    words = re.findall(r'[a-z]{5,}', nd['title'].get('en', '').lower())
    return [p for p in dict.fromkeys(phrases) if len(p) >= 2], list(dict.fromkeys(words))


def corpus(root, units, ids, k=2, min_score=4.0, rare=2.0):
    """[{id, terms, units: [{unit, score, hits}]}]: the k units of the corpus whose text best matches each target's
    terms: a phrase (title or alias) counts 3 per hit, a title word its idf (log of units over units holding it), at
    most five hits each, over the square root of the unit's length in thousands of characters; a unit needs a
    phrase, or two words with an idf of at least `rare` (common words alone never retrieve a unit)."""
    tree = store.load(root)
    terms = {i: _terms(tree.get(i)) for i in ids if i in tree}
    best = {i: [] for i in terms}
    texts = []
    for path in sorted((Path(units) / 'units').glob('*.jsonl')):
        with open(path, encoding='utf-8') as f:
            texts += [(u['unit'], u['text'].lower()) for u in map(json.loads, f)]
    vocab = {w for _, ws in terms.values() for w in ws}
    df = Counter(w for _, text in texts for w in vocab if w in text)
    idf = {w: math.log(max(len(texts), 1) / max(df[w], 1)) for w in vocab}
    for unit, text in texts:
        norm = math.sqrt(max(len(text), 1000) / 1000)
        for i, (phrases, words) in terms.items():
            hp = {t: min(text.count(t), 5) for t in phrases}
            hw = {w: min(text.count(w), 5) for w in words}
            if not any(hp.values()) and sum(1 for w, c in hw.items() if c and idf[w] >= rare) < 2:
                continue
            score = (3 * sum(hp.values()) + sum(c * idf[w] for w, c in hw.items())) / norm
            if score >= min_score:
                heapq.heappush(best[i], (score, unit, [t for t, c in {**hp, **hw}.items() if c]))
                if len(best[i]) > k:
                    heapq.heappop(best[i])
    return [{'id': i, 'terms': terms[i][0] + terms[i][1],
             'units': [{'unit': u, 'score': round(s, 2), 'hits': h} for s, u, h in sorted(best[i], reverse=True)]}
            for i in terms]


def leaves(root, patterns, tagged=False, sample=0, seed=0):
    """[{id, parent, title, statement, tags, refs}] for the leaves below the dotted patterns (`*` is any one level,
    e.g. 2.*.*.2), in tree order; tagged: only leaves with capability tags; sample: a seeded draw of that many. A ref
    shows its evidence type, its source's title, the gist of the cited section and its own gist."""
    tree, cards = store.load(root), store.load_sources(root)
    pats = [p.split('.') for p in patterns]

    def below(i):
        parts = i.split('.')
        return any(len(parts) > len(p) and all(a in ('*', b) for a, b in zip(p, parts)) for p in pats)
    ids = sorted((i for i, n in tree.nodes.items() if n['kind'] == 'leaf' and below(i)), key=store.key)
    if tagged:
        ids = [i for i in ids if set(tree.get(i)['tags']) & set(capability.TAGS)]
    if sample:
        ids = sorted(random.Random(seed).sample(ids, min(sample, len(ids))), key=store.key)
    out = []
    for i in ids:
        n, refs = tree.get(i), []
        for r in n.get('refs') or []:
            card = cards.get(r.get('source')) or {}
            sec = next((s.get('gist') for s in card.get('sections') or [] if s.get('locator') == r.get('locator')),
                       None)
            refs.append({'evidence': r.get('evidence'), 'source': str(card.get('title') or r.get('source') or '')[:120],
                         'section': sec, 'gist': r.get('gist')})
        out.append({'id': i, 'parent': tree.get(n['parent'])['title']['zh'], 'title': n['title']['zh'],
                    'statement': store.text(n.get('statement'), 'zh') or store.text(n.get('statement')), 'refs': refs,
                    'tags': {k: v for k, v in n['tags'].items() if k in capability.TAGS}})
    return out


def size(root, ids):
    """[{id, below, refs}]: nodes below each id and the paper refs on it and below it (growth of a pull target)."""
    tree = store.load(root)
    out = []
    for i in ids:
        sub = [n for j, n in tree.nodes.items() if j == i or j.startswith(i + '.')]
        out.append({'id': i, 'below': max(len(sub) - 1, 0), 'missing': not sub,
                    'refs': sum(1 for n in sub for r in n.get('refs') or [] if r.get('kind') == 'paper')})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(prog='text.host')
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('outline')
    s.add_argument('--root', required=True)
    s = sub.add_parser('items')
    s.add_argument('--units', required=True)
    s.add_argument('--stage', choices=('doc', 'unit'), required=True)
    s.add_argument('--sources', default='')
    s.add_argument('--from-stdin', action='store_true', help='doc stage: only the source ids on stdin')
    s = sub.add_parser('prepare')
    for k in ('root', 'units', 'unit', 'work', 'session'):
        s.add_argument('--' + k, required=True)
    s.add_argument('--gist')
    s = sub.add_parser('logs')
    s.add_argument('--work', required=True)
    s = sub.add_parser('reports')
    s.add_argument('--work', required=True)
    s.add_argument('--kind', required=True)
    s.add_argument('--sub', default='sessions')
    s = sub.add_parser('cards')
    s.add_argument('--root', required=True)
    s.add_argument('--ids', required=True)
    for name in ('redirects', 'wide', 'census'):
        sub.add_parser(name).add_argument('--root', required=True)
    s = sub.add_parser('written')
    s.add_argument('--root', required=True)
    s.add_argument('--work', required=True)
    s.add_argument('--since', help='only attach sessions from this name on')
    s = sub.add_parser('show')
    s.add_argument('--root', required=True)
    s.add_argument('--ids', required=True)
    s = sub.add_parser('counts')
    s.add_argument('--units', required=True)
    s = sub.add_parser('excerpt')
    for k in ('units', 'unit', 'at'):
        s.add_argument('--' + k, required=True)
    s = sub.add_parser('sparse')
    s.add_argument('--root', required=True)
    s.add_argument('--n', type=int, required=True)
    s.add_argument('--since')
    s = sub.add_parser('corpus')
    for k in ('root', 'units', 'ids'):
        s.add_argument('--' + k, required=True)
    s.add_argument('--k', type=int, default=2)
    s = sub.add_parser('leaves')
    s.add_argument('--root', required=True)
    s.add_argument('--patterns', required=True, help='comma-separated dotted patterns, * = any one level')
    s.add_argument('--tagged', action='store_true')
    s.add_argument('--sample', type=int, default=0)
    s.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('size')
    s.add_argument('--root', required=True)
    s.add_argument('--ids', required=True)
    s = sub.add_parser('subtrees')
    s.add_argument('--root', required=True)
    s.add_argument('--n', type=int, required=True)
    s.add_argument('--work')
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--min-level', type=int, default=3)
    s.add_argument('--nodes', default='', help='these categories (comma-separated) instead of a draw')
    a = p.parse_args(argv)
    if a.cmd == 'outline':
        text = outline(a.root)
    elif a.cmd == 'items':
        keep = None
        if a.stage == 'unit' or a.from_stdin:  # source ids from --sources, else one per line on stdin
            keep = [x for x in a.sources.split(',') if x] or sys.stdin.read().split()
        text = items(a.units, a.stage, keep)
    elif a.cmd == 'prepare':
        text = json.dumps(prepare(a.root, a.units, a.unit, a.work, a.session, a.gist), ensure_ascii=False) + '\n'
    elif a.cmd == 'counts':
        with open(Path(a.units) / 'docs.jsonl', encoding='utf-8') as f:
            text = json.dumps({d['source']: d['units'] for d in map(json.loads, f)}) + '\n'
    elif a.cmd == 'logs':
        text = logs(a.work)
    elif a.cmd == 'excerpt':
        text = docs.excerpt(docs.load_unit(a.units, a.unit)['text'], a.at) + '\n'
    else:
        rows = {'redirects': lambda: store.redirects(a.root).items(), 'wide': lambda: wide(a.root),
                'census': lambda: [census(a.root)],
                'written': lambda: written(a.root, a.work, a.since),
                'reports': lambda: reports(a.work, a.kind, a.sub),
                'cards': lambda: [{k: c.get(k) for k in ('id', 'title', 'url')} for i, c in
                                  store.load_sources(a.root).items() if i in a.ids.split(',')],
                'show': lambda: show(a.root, [i for i in a.ids.split(',') if i]),
                'sparse': lambda: sparse(a.root, a.n, a.since),
                'corpus': lambda: corpus(a.root, a.units, [i for i in a.ids.split(',') if i], a.k),
                'size': lambda: size(a.root, [i for i in a.ids.split(',') if i]),
                'leaves': lambda: leaves(a.root, [i for i in a.patterns.split(',') if i], a.tagged, a.sample, a.seed),
                'subtrees': lambda: subtrees(a.root, a.n, a.work, a.seed, a.min_level,
                                             [i for i in a.nodes.split(',') if i])}[a.cmd]()
        text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    sys.stdout.write(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
