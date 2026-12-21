"""Synthetic knowledge trees and index benchmarks (measured numbers only; see README "Index and query").

  python -m ars.agent_workflows_verified.knowledge.bench synth <out_root> --nodes 1000000 [--seed 1]
  python -m ars.agent_workflows_verified.knowledge.bench run <root> <index> [--queries 300] [--out result.json]

`synth` keeps the real levels 1-4 and grows level-4 nodes and leaves under them with heavy-tailed fan-out, text
recombined from the real tree plus generated words (so the vocabulary grows with the tree) and a few tag filters.
`run` rebuilds the index and times build, size, warm and cold (fresh process + connection; the OS page cache is
not dropped) p50/p95 for search, browse, get and applicable, and the end-to-end `python -m ars knowledge` call.
Loose-pass queries are timed apart (`search_loose_by_kind`): one wrong character, one extra character, a reversed
word, one dead term among good ones, and a broad loose query of two frequent characters that never stand together
(`fuzzy=True`; its candidates hit RANK_CAP)."""
import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ars.agent_workflows_verified.knowledge import index, store

ROBOTS = ('single-arm', 'dual-arm', 'mobile')
GRIPPERS = ('parallel', 'dexterous', 'suction')


def _pools(tree):
    clauses, zh_titles, en_words, chars = [], [], set(), set()
    for n in tree.nodes.values():
        texts = [store.text(n.get('statement'), 'zh')] + list((n.get('summary') or {}).values())[:1]
        for t in texts:
            clauses += [c for c in re.split(r'[，；：。、]', t) if len(c) >= 4]
        zh_titles.append(n['title']['zh'])
        en_words.update(w.lower() for w in re.findall(r'[A-Za-z]{3,}', n['title']['en'] + ' ' +
                                                     (n.get('summary') or {}).get('en', '')))
        chars.update(re.findall(r'[一-鿿]', n['title']['zh']))
    return clauses, zh_titles, sorted(en_words), sorted(chars)


def synth(out_root, nodes=1_000_000, seed=1, source=None):
    """Write a sharded tree of about `nodes` nodes under out_root (schema.json + tree/); returns counts."""
    source = source or store.default_root()
    rng = random.Random(seed)
    real = store.load(source)
    clauses, zh_titles, en_words, chars = _pools(real)
    syll = ['ka', 'ro', 'mi', 'ten', 'sul', 'bra', 'qui', 'dor', 'pel', 'vax', 'lin', 'ost', 'gre', 'tum', 'zor']
    zh_nouns = [''.join(rng.choice(chars) for _ in range(rng.choice((2, 2, 3)))) for _ in range(20000)]
    en_nouns = [''.join(rng.choice(syll) for _ in range(rng.choice((2, 3, 3, 4)))) for _ in range(20000)]
    upper = [dict(n) for n in real.nodes.values() if n['kind'] != 'leaf' and store.depth(n['id']) <= 4]
    kept, todo = {n['id'] for n in upper}, list(upper)
    while todo:  # copied texts cite nodes by id: copy those nodes and their ancestors so the citations stay ids
        node = todo.pop()
        texts = [t for f in store.TEXT_FIELDS for v in [node.get(f)] if v
                 for t in (v.values() if isinstance(v, dict) else v if isinstance(v, list) else [v]) if isinstance(t, str)]
        for cited in sorted({m.group(0) for t in texts for m in store._DOTTED.finditer(t)} & real.nodes.keys()):
            for i in real.path(cited):
                if i not in kept:
                    kept.add(i)
                    upper.append(dict(real.nodes[i]))
                    todo.append(upper[-1])
    for n in upper:
        n.pop('_shard', None)
    out = list(upper)
    l3 = [n['id'] for n in upper if store.depth(n['id']) == 3]
    l4 = [n['id'] for n in upper if store.depth(n['id']) == 4]
    leaves_target = nodes - len(out)
    n_l4 = max(len(l4), leaves_target // 200)
    weights = [1.0 / (r + 1) ** 0.8 for r in range(len(l3))]
    rng.shuffle(weights)
    next_child = {}

    def child_id(parent):
        next_child[parent] = next_child.get(parent, len(real.children(parent))) + 1
        return f'{parent}.{next_child[parent]}'

    usage = {'retrieved': 0, 'chosen': 0, 'succeeded': 0}
    for parent in rng.choices(l3, weights, k=n_l4 - len(l4)):
        i = child_id(parent)
        noun = rng.randrange(len(zh_nouns))
        n = {'id': i, 'parent': parent, 'kind': rng.choice(('category', 'category', 'choice')),
             'title': {'zh': rng.choice(zh_titles) + zh_nouns[noun], 'en': ' '.join(rng.sample(en_words, 2)) + ' ' +
                       en_nouns[noun]},
             'summary': {'zh': '，'.join(rng.sample(clauses, 2)) + '。',
                         'en': ' '.join(rng.sample(en_words, 9)) + '.'},
             'tags': {}, 'refs': [], 'owner': 'people', 'usage': dict(usage)}
        if rng.random() < 0.02:
            n['tags'] = {'robot': rng.sample(ROBOTS, rng.choice((1, 2)))}
        out.append(n)
        l4.append(i)
    mean = leaves_target / len(l4)
    sizes = [rng.lognormvariate(0, 1.0) for _ in l4]
    scale = leaves_target / sum(sizes)
    for parent, size in zip(l4, sizes):
        seen = set()
        for _ in range(max(1, round(size * scale))):
            zh = None
            while zh is None or store._norm(zh) in seen:  # siblings never share a title
                noun = rng.randrange(len(zh_nouns))
                zh = rng.choice(zh_titles)[:6] + zh_nouns[noun]
            seen.add(store._norm(zh))
            n = {'id': child_id(parent), 'parent': parent, 'kind': 'leaf',
                 'title': {'zh': zh, 'en': ' '.join(rng.sample(en_words, 3)) + ' ' + en_nouns[noun]},
                 'statement': {'zh': '，'.join(rng.sample(clauses, rng.choice((2, 3, 4)))) + '。',
                               'en': ' '.join(rng.sample(en_words, 6)) + '.'},
                 'tags': {}, 'refs': [], 'owner': 'agent', 'usage': dict(usage)}
            if rng.random() < 0.01:
                n['tags'] = {'gripper': rng.sample(GRIPPERS, 1)}
            out.append(n)
    root = Path(out_root)
    shards = store.write_tree(root, out)
    (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
    if (Path(source) / store.SOURCES).exists():
        shutil.copyfile(Path(source) / store.SOURCES, root / store.SOURCES)
    kids = {}
    for n in out:
        kids[n['parent']] = kids.get(n['parent'], 0) + 1
    return {'nodes': len(out), 'shards': len(shards), 'largest_shard': max(shards.values()),
            'level4': len(l4), 'leaves_per_level4_mean': round(mean, 1), 'max_children': max(kids.values())}


def _queries(ix, rng, count):
    """Search texts in a realistic mix, plus ids for browse/get and facts for applicable."""
    conn = ix.conn
    rows = conn.execute('SELECT id, title_zh, title_en, depth, kind FROM nodes WHERE rowid IN '
                        f'(SELECT abs(random()) % (SELECT max(rowid) FROM nodes) + 1 FROM nodes LIMIT {count * 3})'
                        ).fetchall()
    texts = []
    for _, zh, en, _, _ in rows[:count]:
        cjk = re.findall(r'[一-鿿]{2,}', zh)
        words = [w for w in re.findall(r'[a-z]{4,}', en.lower())]
        kind = rng.random()
        if kind < 0.35 and cjk:
            w = rng.choice(cjk)
            s = rng.randrange(max(1, len(w) - 1))
            texts.append(('zh2', w[s:s + 2]))
        elif kind < 0.55 and cjk and len(max(cjk, key=len)) >= 4:
            w = max(cjk, key=len)
            texts.append(('zh-and', w[:2] + ' ' + w[-2:]))
        elif kind < 0.65 and cjk:
            texts.append(('zh1', rng.choice(rng.choice(cjk))))
        elif kind < 0.80 and words:
            texts.append(('en', rng.choice(words)))
        elif kind < 0.92 and words:
            w = list(rng.choice(words))
            j = rng.randrange(len(w))
            w[j] = rng.choice('aeiourstln')
            texts.append(('en-typo', ''.join(w)))
        elif cjk:
            texts.append(('filtered', rng.choice(cjk)[:2]))
    words = [w for _, zh, _, _, _ in rows for w in re.findall(r'[一-鿿]{3,}', zh)]
    freq = {}
    for w in words:
        for c in w:
            freq[c] = freq.get(c, 0) + 1
    common = sorted(freq, key=freq.get, reverse=True)[:20] or ['的', '是']
    loose = []
    for w in words[:count // 2]:
        j = rng.randrange(len(w))
        kind = rng.choice(('wrong', 'extra', 'reversed', 'dead'))
        if kind == 'wrong':
            loose.append((kind, w[:j] + rng.choice(common) + w[j + 1:]))
        elif kind == 'extra':
            loose.append((kind, w[:j] + rng.choice(common) + w[j:]))
        elif kind == 'reversed':
            loose.append((kind, w[::-1]))
        else:
            loose.append((kind, w + ' qzxvkw'))
    pairs = [(a, b) for a in common for b in common if a != b and a + b not in ''.join(words)]
    loose += [('broad', a + b) for a, b in pairs[:max(1, count // 10)]]
    non_leaf = [r[0] for r in rows if r[4] != 'leaf'] or ['2']
    big = conn.execute('SELECT id FROM nodes ORDER BY nchild DESC LIMIT 1').fetchone()[0]
    return texts, [r[0] for r in rows[count:count * 2]], non_leaf, big, loose


def _pct(values):
    v = sorted(values)
    return {'n': len(v), 'p50_ms': round(v[len(v) // 2] * 1e3, 2), 'p95_ms': round(v[int(len(v) * 0.95)] * 1e3, 2),
            'max_ms': round(v[-1] * 1e3, 2)}


def _timed(fn, *a, **kw):
    t = time.perf_counter()
    fn(*a, **kw)
    return time.perf_counter() - t


def warm(root, path, count, seed):
    rng = random.Random(seed)
    with index.open_index(root, path) as ix:
        texts, ids, non_leaf, big, loose = _queries(ix, rng, count)
        l2 = [r[0] for r in ix.conn.execute('SELECT id FROM nodes WHERE depth=2')]
        out = {}
        by_kind, broad = {}, 0
        for kind, text in texts:
            kw = {'under': rng.choice(l2), 'kinds': ['leaf']} if kind == 'filtered' else {}
            t = time.perf_counter()
            broad += index.search(ix, text, **kw)[1]['broad']
            by_kind.setdefault(kind, []).append(time.perf_counter() - t)
        out['search'] = _pct([t for v in by_kind.values() for t in v])
        out['search_by_kind'] = {k: _pct(v) for k, v in by_kind.items()}
        out['search_broad_share'] = round(broad / max(1, len(texts)), 2)
        by_kind, ran = {}, 0
        for kind, text in loose:
            t = time.perf_counter()
            ran += index.search(ix, text, fuzzy=kind == 'broad')[1]['fuzzy']
            by_kind.setdefault(kind, []).append(time.perf_counter() - t)
        out['search_loose_by_kind'] = {k: _pct(v) for k, v in by_kind.items()}
        out['search_loose_ran_share'] = round(ran / max(1, len(loose)), 2)
        out['get'] = _pct([_timed(index.get, ix, i) for i in ids])
        out['browse'] = _pct([_timed(index.browse, ix, rng.choice(non_leaf)) for _ in range(count)])
        cursor, deep = '', []
        for _ in range(min(count, 100)):
            t = time.perf_counter()
            view = index.browse(ix, big, after=cursor)
            deep.append(time.perf_counter() - t)
            cursor = view['next'] or ''
        out['browse_paged_largest'] = dict(_pct(deep), node=big)
        facts = [{'robot': rng.choice(ROBOTS), 'gripper': rng.choice(GRIPPERS)} for _ in range(count)]
        out['applicable'] = _pct([_timed(index.applicable, ix, f, under=rng.choice(l2 + [''])) for f in facts])
        return out


def cold(root, path, repeats, python):
    """Fresh process and connection per sample; times open + one query inside the process."""
    code = ('import json,sys,time;t=time.perf_counter();from ars.agent_workflows_verified.knowledge import index as I;'
            'ix=I.open_index(sys.argv[1],sys.argv[2]);op=sys.argv[3];'
            "r=I.search(ix,'倒出') if op=='search' else I.browse(ix,'2.1.3') if op=='browse' else "
            "I.get(ix,'2.1.3.1') if op=='get' else I.applicable(ix,{'robot':'mobile'},under='2.2');"
            'print(time.perf_counter()-t)')
    out = {}
    for op in ('search', 'browse', 'get', 'applicable'):
        vals = [float(subprocess.run([python, '-c', code, str(root), str(path), op], check=True,
                                     capture_output=True, text=True).stdout) for _ in range(repeats)]
        out[op] = _pct(vals)
    return out


def cli(root, path, repeats, python):
    def wall(args):
        t = time.perf_counter()
        subprocess.run([python, *args], check=True, capture_output=True)
        return time.perf_counter() - t
    out = {'python_startup': _pct([wall(['-c', 'pass']) for _ in range(repeats)]),
           'import_ars_cli': _pct([wall(['-c', 'import ars.front.cli.main']) for _ in range(repeats)])}
    base = ['-m', 'ars', 'knowledge', '--root', str(root), '--index', str(path)]
    for name, args in (('search', ['search', '倒出', '--limit', '20']), ('browse', ['browse', '2.1.3']),
                       ('get', ['get', '2.1.3.1']), ('applicable', ['applicable', '--tag', 'robot=mobile'])):
        out[name] = _pct([wall(base + args) for _ in range(repeats)])
    return out


def run(root, path, *, count=300, seed=2, repeats=20, python=sys.executable):
    path = Path(path)
    t = time.perf_counter()
    with index.open_index(root, path, rebuild=True) as ix:
        build = time.perf_counter() - t
        st = index.stats(ix)
    t = time.perf_counter()
    with index.open_index(root, path) as ix:
        check = time.perf_counter() - t
    shard = max(store.shard_paths(root), key=lambda p: p.stat().st_size)
    shard.touch()
    t = time.perf_counter()
    with index.open_index(root, path) as ix:
        one = (time.perf_counter() - t, ix.refreshed)
    return {'nodes': st['nodes'], 'shards': st['shards'], 'build_s': round(build, 1),
            'index_mb': round(st['bytes'] / 2 ** 20, 1),
            'tree_mb': round(sum(p.stat().st_size for p in store.shard_paths(root)) / 2 ** 20, 1),
            'open_unchanged_ms': round(check * 1e3, 2),
            'refresh_largest_shard_s': round(one[0], 2), 'refreshed': one[1],
            'warm': warm(root, path, count, seed), 'cold': cold(root, path, repeats, python),
            'cli': cli(root, path, repeats, python), 'sqlite': index.sqlite3.sqlite_version,
            'python': sys.version.split()[0]}


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ars.agent_workflows_verified.knowledge.bench')
    ops = p.add_subparsers(dest='op', required=True)
    s = ops.add_parser('synth')
    s.add_argument('out')
    s.add_argument('--nodes', type=int, default=1_000_000)
    s.add_argument('--seed', type=int, default=1)
    r = ops.add_parser('run')
    r.add_argument('root')
    r.add_argument('index')
    r.add_argument('--queries', type=int, default=300)
    r.add_argument('--repeats', type=int, default=20)
    r.add_argument('--out')
    args = p.parse_args(argv)
    if args.op == 'synth':
        print(json.dumps(synth(args.out, args.nodes, args.seed)))
        return 0
    result = run(args.root, args.index, count=args.queries, repeats=args.repeats)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        Path(args.out).write_text(text + '\n', encoding='utf-8')
    print(text)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
