"""Knowledge tree store, index, CLI and the expansion skeleton (src/ars/agent_workflows_verified/knowledge)."""
import contextlib
import hashlib
import io
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from ars.front.cli import main as cli
from ars.agent_workflows_verified.knowledge import bench, index, store
from ars.agent_workflows_verified.flows.knowledge_growth.expand import apply, checks, session

CARD = {'id': 'src1', 'title': 'A paper', 'url': 'https://example.org/p', 'read_depth': 'sections',
        'sections': [{'locator': 'sec. 3', 'gist': 'what section 3 says'}]}


def node(id_, kind='category', **extra):
    n = {'id': id_, 'parent': id_.rpartition('.')[0], 'kind': kind,
         'title': {'zh': '标题 ' + id_, 'en': 'title ' + id_}, 'tags': {}, 'refs': [],
         'owner': store.owner_for(id_), 'usage': {'retrieved': 0, 'chosen': 0, 'succeeded': 0}}
    if kind == 'leaf':
        n['statement'] = T('陈述 statement ' + id_)
    else:
        n['summary'] = {'zh': '概要 ' + id_, 'en': 'summary ' + id_}
    n.update(extra)
    return n


def small_nodes():
    return [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1', tags={'robot': ['arm']}),
            node('1.1.1.1.1', 'leaf'),
            node('1.1.1.1.2', 'leaf', title={'zh': '铰链门规则', 'en': 'hinged door rule'}),
            node('1.1.1.2'), node('1.1.1.2.1', 'leaf', statement=T('拉开抽屉前先看前方 drawer clearance')),
            node('1.1.2'), node('1.1.2.1', flag='unclear'),
            node('1.1.2.1.1', 'leaf', statement=T('放入容器时留余量 margin'), flag='unclear')]


def small_tree(*more):
    return store.Tree(small_nodes() + list(more), {'src1': CARD})


def write_root(folder, nodes):
    root = Path(folder) / 'knowledge'
    store.write_tree(root, nodes)
    (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
    return root


def tmpdir():
    return tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))


def en_twin(zh):
    """A number-free English stand-in for a Chinese test text (distinct per text)."""
    return 'rule ' + ''.join(chr(97 + int(c, 16)) for c in hashlib.sha1(zh.encode('utf-8')).hexdigest()[:8])


def T(zh):
    """Leaf prose {zh, en} of a Chinese test text (None and objects stay as they are)."""
    return {'zh': zh, 'en': en_twin(zh)} if isinstance(zh, str) else zh


class StoreTest(unittest.TestCase):
    def test_repository_tree_is_valid(self):
        tree = store.load()
        self.assertTrue(tree.nodes)
        self.assertEqual(store.validate(tree), [])
        for item in store.load_unplaced():
            self.assertTrue(item['draft_id'] and item['reason'])

    def test_validator_reports_each_rule(self):
        self.assertEqual(store.validate(small_tree()), [])
        paper = {'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3'}
        self.assertEqual(store.validate(small_tree(node('1.1.1.1.3', 'leaf', refs=[paper, {
            'kind': 'video', 'dataset': 'd', 'segment': 's'}, {'kind': 'trial', 'run': 'r', 'record': 'log.md'}]))), [])
        cases = {
            'leaf at depth 3': node('1.1.3', 'leaf'),
            'leaf without a statement': node('1.1.1.1.3', 'leaf', statement=T(' ')),
            'summary must be': node('1.1.3', summary={'zh': '只有中文'}),
            'title must be': node('1.1.4', title='plain'),
            'owner': node('1.1.5', owner='agent'),
            'parent 1.2 does not exist': node('1.2.1'),
            'kind': node('1.1.6', kind='group'),
            'usage': node('1.1.8', usage={'retrieved': -1, 'chosen': 0, 'succeeded': 0}),
            'fields missing': {k: v for k, v in node('1.1.9').items() if k != 'refs'},
            'kind must be one of': node('1.1.1.1.4', 'leaf', refs=['seg-1']),
            'unknown source': node('1.1.1.1.5', 'leaf', refs=[dict(paper, source='nope')]),
            'is not a section': node('1.1.1.1.6', 'leaf', refs=[dict(paper, locator='p. 99')]),
            'extra': node('1.1.10', support='unsupported'),
            'note, when present': node('1.1.11', note=T('')),
            'belongs in': dict(node('1.1.12'), _shard='1'),
            'aliases belong on': node('1.1.1.1.7', 'leaf', aliases=['drawer rule']),
        }
        capability = node('1.1.1.1.7', 'leaf', aliases=['drawer joint'], binds={'tools': ['ars_fk']})
        self.assertEqual(store.validate(small_tree(capability)), [])  # a capability (binds code) may carry aliases
        for expected, bad in cases.items():
            with self.subTest(expected):
                problems = store.validate(small_tree(bad))
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(expected, problems[0])

    def test_shards_round_trip_and_load_errors(self):
        with tmpdir() as folder:
            root = write_root(folder, small_nodes())
            self.assertEqual(sorted(p.stem for p in store.shard_paths(root)), ['1', '1.1.1', '1.1.2'])
            self.assertEqual(store.validate(store.load(root)), [])
            shard = root / store.TREE_DIR / '1.1.1.jsonl'
            shard.write_text(shard.read_text(encoding='utf-8') + store.dump_line(node('1.1.1')) + '\n',
                             encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate id 1.1.1'):
                store.load(root)
            (root / 'schema.json').write_text(json.dumps({'schema': 'ars.ktree.v1'}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'schema'):
                store.load(root)



class DeepLevelTest(unittest.TestCase):
    """Levels below 5: inner nodes with a split, leaves down to MAX_DEPTH, text without concrete values."""

    def nodes(self, **leaf_extra):
        leaf = node('1.1.1.1.1.1', 'leaf', statement=T('可放宽度是柜口宽减去两侧滑轨和侧板占去的部分，与柜口本身无关。'))
        leaf.update(leaf_extra)
        inner = node('1.1.1.1.1', split={'zh': '容器结构类别', 'en': 'container structure class'})
        return [n for n in small_nodes() if n['id'] != '1.1.1.1.1'] + [inner, leaf]

    def problems(self, nodes):
        return store.validate(store.Tree(nodes, {'src1': CARD}))

    def test_valid_deep_leaf(self):
        self.assertEqual(self.problems(self.nodes()), [])
        formula = '拉点偏离中线的距离 e 满足 `e >= L/(2*mu)` 时自锁。'
        self.assertEqual(self.problems(self.nodes(statement=T(formula))), [])
        cited = '斜壁容器归入 1.1.1.1.2；第 2 支写做法；branch-3 orders steps.'
        self.assertEqual(self.problems(self.nodes(statement=T(cited))), [])
        self.assertEqual(self.problems(self.nodes(statement=T('关到一半就被外壳顶住。'))), [])  # partway, not a value
        self.assertEqual(self.problems(self.nodes(statement=T('滑脱后重新对准再试一次，逐个检查。'))), [])

    def test_no_concrete_values(self):
        for text in ('每侧约扣 1 到 2 厘米。', '面积至少是投影的约 1.5 倍。', '等一两秒再松手。', '摩擦系数取 0.4。',
                     '偏心超过 3 cm 就卡。', '约 68° 时拉不动。', '`e >= 0.5 * L`', '节点 9.9.9 之外的数字 7。',
                     '再转约四分之一圈。', '倒到八分满。', '相距约物体长度的一半。', '通常对折两到三次。',
                     '倒转后抖两三下。', '沿内壁转一两圈。'):
            with self.subTest(text):
                problems = self.problems(self.nodes(statement=T(text)))
                self.assertEqual(len(problems), 1, problems)
                self.assertTrue(problems[0].startswith('1.1.1.1.1.1: '), problems)
        titled = self.nodes()
        titled[-2] = dict(titled[-2], summary={'zh': '内宽约 40 厘米', 'en': 'inner width'})
        self.assertTrue(any('concrete value' in p for p in self.problems(titled)))
        for field in ('values', 'examples', 'support'):
            self.assertTrue(any('extra' in p for p in self.problems(self.nodes(**{field: []}))), field)

    def test_depth_and_siblings(self):
        chain = ['1.1.1.1.1.1'] + ['1.1.1.1.1.1' + '.1' * k for k in range(1, 6)]
        deep = [n for n in self.nodes() if n['id'] != '1.1.1.1.1.1']
        deep += [node(i) for i in chain[:-1]] + [node(chain[-1], 'leaf')]
        self.assertTrue(any('depth 11 is over 10' in p for p in self.problems(deep)))
        twins = self.nodes() + [node('1.1.1.1.3', 'leaf', title={'zh': '铰链门规则', 'en': 'twin'})]
        self.assertTrue(any(p.startswith('1.1.1.1.3: same title as sibling 1.1.1.1.2') for p in self.problems(twins)))

class IndexTest(unittest.TestCase):
    def test_search_matching_ranking_filters_and_paging(self):
        with tmpdir() as folder:
            root = write_root(folder, small_nodes())
            with index.open_index(root, Path(folder) / 'i.sqlite') as ix:
                def ids(text, **kw):  # exact hits only; the loose pass has its own test
                    return [h['id'] for h in index.search(ix, text, **kw)[0] if not h.get('fuzzy')]
                self.assertEqual(ids('铰链'), ['1.1.1.1.2'])            # two-character CJK
                self.assertEqual(ids('链门'), ['1.1.1.1.2'])            # CJK substring across words
                self.assertEqual(ids('门'), ['1.1.1.1.2'])              # one character
                self.assertEqual(ids('抽屉 drawer'), ['1.1.1.2.1'])     # AND of mixed terms
                self.assertEqual(ids('抽屉 铰链'), [])
                hits, info = index.search(ix, 'drawr')                 # typo tolerance
                self.assertEqual(([h['id'] for h in hits if not h.get('fuzzy')], info['typos']),
                                 (['1.1.1.2.1'], {'drawr': ['drawer']}))
                self.assertEqual(ids('HINGED door'), ['1.1.1.1.2'])
                # title beats summary beats statement
                ranked = write_root(Path(folder) / 'r', [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1'),
                                                         node('1.1.1.1.1', 'leaf', statement=T('关于托盘')),
                                                         node('1.1.1.1.2', 'leaf', title={'zh': '托盘', 'en': 'tray'}),
                                                         node('1.1.1.2', summary={'zh': '托盘的概要', 'en': 's'})])
                with index.open_index(ranked, Path(folder) / 'r.sqlite') as rx:
                    self.assertEqual([h['id'] for h in index.search(rx, '托盘')[0]],
                                     ['1.1.1.1.2', '1.1.1.2', '1.1.1.1.1'])
                    with mock.patch.object(index, 'RANK_CAP', 0):  # broad query: field tiers, then tree order
                        hits, info = index.search(rx, '托盘')
                        self.assertEqual(([h['id'] for h in hits if not h.get('fuzzy')], info['broad']),
                                         (['1.1.1.1.2', '1.1.1.2', '1.1.1.1.1'], True))
                        self.assertEqual([h['id'] for h in index.search(rx, '托盘', under='1.1.1.1')[0]],
                                         ['1.1.1.1.2', '1.1.1.1.1'])
                        self.assertEqual([h['id'] for h in index.search(rx, '托盘', offset=1, limit=1)[0]],
                                         ['1.1.1.2'])
                    self.assertFalse(index.search(rx, '托盘')[1]['broad'])
                self.assertEqual(sorted(ids('标题', under='1.1.2')), ['1.1.2', '1.1.2.1', '1.1.2.1.1'])
                self.assertEqual(ids('标题', kinds=['leaf'], under='1.1.1.1'), ['1.1.1.1.1'])
                self.assertEqual(ids('标题', levels=[2]), ['1.1'])
                self.assertNotIn('1.1.1.1.1', ids('标题', facts={'robot': 'hand'}))
                self.assertIn('1.1.1.1.1', ids('标题', facts={'robot': 'arm'}))
                every = ids('标题', limit=200)
                page, info = index.search(ix, '标题', limit=4, offset=4)
                self.assertEqual([h['id'] for h in page], every[4:8])
                self.assertTrue(info['more'])
                first = page[0]['id']
                self.assertEqual([p['id'] for p in page[0]['path']],
                                 [first.rsplit('.', k)[0] for k in range(first.count('.'), 0, -1)])

    def test_loose_pass(self):
        nodes = [node('1'), node('1.1'), node('1.1.1'), node('1.1.1.1'),
                 node('1.1.1.1.1', 'leaf', title={'zh': '抽屉滑轨', 'en': 'drawer slide'}),
                 node('1.1.1.1.2', 'leaf', statement=T('铰链门的转轴在一侧')),
                 node('1.1.1.1.3', 'leaf', title={'zh': '转动轴', 'en': 'turning shaft'})]
        with tmpdir() as folder:
            root = write_root(folder, nodes)
            with index.open_index(root, Path(folder) / 'i.sqlite') as ix:
                def top(text, **kw):
                    hits, info = index.search(ix, text, **kw)
                    return (hits[0]['id'], hits[0].get('fuzzy'), hits[0].get('match')), info['fuzzy']
                leaf = '1.1.1.1.1'
                self.assertEqual(top('抽屉滑规'), ((leaf, True, 0.67), True))         # one wrong character
                self.assertEqual(top('抽屉的滑轨'), ((leaf, True, 0.5), True))        # one extra character
                self.assertEqual(top('滑轨抽屉'), ((leaf, True, 0.67), True))         # other word order
                self.assertEqual(top('滑轨 抽屉'), ((leaf, None, None), True))        # reordered terms: exact
                self.assertEqual(top('抽屉 滑轨 qzxvkw'), ((leaf, True, 0.67), True))  # one dead term
                self.assertEqual(top('drawr slide'), ((leaf, None, None), True))     # English typo: exact
                # exact hits first, even when a loose hit sits in a higher field tier
                hits, info = index.search(ix, '转轴')
                self.assertEqual([(h['id'], h.get('fuzzy', False)) for h in hits],
                                 [('1.1.1.1.2', False), ('1.1.1.1.3', True)])
                self.assertEqual(hits[1]['match'], 0.0)                              # characters only
                self.assertTrue(info['fuzzy'])
                # a full page of exact hits: no loose pass unless asked for
                self.assertFalse(index.search(ix, '标题', limit=2)[1]['fuzzy'])
                hits, info = index.search(ix, '标题', limit=200, fuzzy=True)
                self.assertTrue(info['fuzzy'])
                self.assertFalse(any(h.get('fuzzy') for h in hits))                  # every node is an exact hit
                self.assertEqual([h['id'] for h in index.search(ix, '抽屉滑规', under='1.1.1.1.2')[0]], [])
                with mock.patch.object(index, 'RANK_CAP', 0), mock.patch.object(index, 'PAGE', 1):
                    hits, info = index.search(ix, '标陈')                             # broad loose: capped
                    self.assertEqual((len(hits), info['fuzzy'], info['broad']), (1, True, True))

    def test_browse_get_applicable_and_incremental_refresh(self):
        with tmpdir() as folder:
            nodes = small_nodes()
            root = write_root(folder, nodes)
            path = Path(folder) / 'i.sqlite'
            with index.open_index(root, path) as ix:
                self.assertEqual(len(ix.refreshed), 3)
                top = index.browse(ix)
                self.assertEqual([r['id'] for r in top['rows']], ['1'])
                view = index.browse(ix, '1.1.1', limit=1)
                self.assertEqual(([r['id'] for r in view['rows']], view['next']), (['1.1.1.1'], '1.1.1.1'))
                self.assertEqual([r['id'] for r in index.browse(ix, '1.1.1', after='1.1.1.1')['rows']], ['1.1.1.2'])
                self.assertEqual(index.browse(ix, '1.1')['rows'][0]['children'], 2)
                self.assertEqual([p['id'] for p in index.get(ix, '1.1.1.1.2')['path']], ['1', '1.1', '1.1.1', '1.1.1.1'])
                with self.assertRaises(KeyError):
                    index.get(ix, '9')
                leaves = ['1.1.1.1.1', '1.1.1.1.2', '1.1.1.2.1', '1.1.2.1.1']
                self.assertEqual([h['id'] for h in index.applicable(ix, {})[0]], leaves)
                self.assertEqual([h['id'] for h in index.applicable(ix, {'robot': 'hand'})[0]],
                                 ['1.1.1.2.1', '1.1.2.1.1'])
                hits, nxt = index.applicable(ix, {'robot': 'arm'}, under='1.1.1', limit=2)
                self.assertEqual(([h['id'] for h in hits], nxt), (leaves[:2], '1.1.1.1.2'))
                self.assertEqual([h['id'] for h in index.applicable(ix, {'robot': 'arm'}, after=nxt)[0]], leaves[2:])
                self.assertEqual([h['id'] for h in index.applicable(ix, {'robot': ['hand', 'arm']})[0]], leaves)
            # one shard is added: only it is re-indexed, child counts in other shards follow
            store.write_shard(root / store.TREE_DIR / '1.1.3.jsonl', [node('1.1.3'), node('1.1.3.1'),
                                                                     node('1.1.3.1.1', 'leaf')])
            with index.open_index(root, path) as ix:
                self.assertEqual(ix.refreshed, ['1.1.3'])
                self.assertEqual(index.browse(ix, '1.1')['rows'][-1]['children'], 1)
                self.assertEqual(index.browse(ix, '1')['rows'][0]['children'], 3)
            for stem in ('1.1.2', '1.1.3'):
                (root / store.TREE_DIR / f'{stem}.jsonl').unlink()
            with index.open_index(root, path) as ix:
                self.assertEqual(sorted(ix.refreshed), ['1.1.2', '1.1.3'])
                self.assertEqual(index.browse(ix, '1')['rows'][0]['children'], 1)
                self.assertEqual([h for h in index.search(ix, '余量')[0] if not h.get('fuzzy')], [])
            with index.open_index(root, path) as ix:
                self.assertEqual(ix.refreshed, [])

    def test_concurrent_first_opens_build_the_index_once(self):
        """bug-audit-h2s-1128 #2: parallel queries on a missing index raced on its rebuild (WinError 32). Writers now
        take the lock and the build moves a finished file into place, so exactly one opener builds it."""
        with tmpdir() as folder:
            root, path = write_root(folder, small_nodes()), Path(folder) / 'i.sqlite'
            script = ('import sys; from ars.agent_workflows_verified.knowledge import index as I\n'
                      'with I.open_index(sys.argv[1], sys.argv[2]) as ix: print(len(ix.refreshed), len(I.get(ix, "1.1")["path"]))')
            procs = [subprocess.Popen([sys.executable, '-B', '-c', script, str(root), str(path)], stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True) for _ in range(8)]
            outs = [(p.communicate(timeout=300), p.returncode) for p in procs]
            self.assertEqual([code for _, code in outs], [0] * 8, [err for (_, err), _ in outs])
            self.assertEqual(sorted(out.split()[0] for (out, _), _ in outs), ['0'] * 7 + ['3'])
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()), ['i.sqlite', 'i.sqlite.lock', 'knowledge'])

    @unittest.skipIf(os.name == 'nt' or os.geteuid() == 0, 'needs a POSIX folder this user cannot write')
    def test_index_in_a_read_only_folder(self):
        """bug-audit-h2s-1128 #1: an agent's sandbox may read a shared index but not write its folder. A current index
        opens read-only (an index an older ARS left in WAL mode is converted by the next writer first); a stale one is
        refreshed in memory and the file stays as it was."""
        with tmpdir() as folder:
            root, shared = write_root(folder, small_nodes()), Path(folder) / 'shared'
            shared.mkdir()
            path = shared / 'i.sqlite'
            index.open_index(root, path).close()
            with contextlib.closing(sqlite3.connect(path)) as conn:
                conn.execute('PRAGMA journal_mode=WAL')
            index.open_index(root, path).close()
            with contextlib.closing(sqlite3.connect(path)) as conn:
                self.assertEqual(conn.execute('PRAGMA journal_mode').fetchone(), ('delete',))
            os.chmod(shared, 0o555)
            try:
                self.read_only_folder(root, path)
            finally:
                os.chmod(shared, 0o755)

    def read_only_folder(self, root, path):
        with index.open_index(root, path) as ix:
            self.assertEqual((ix.refreshed, index.get(ix, '1.1.1.1.2')['title']['en']), ([], 'hinged door rule'))
        store.write_shard(root / store.TREE_DIR / '1.1.3.jsonl', [node('1.1.3'), node('1.1.3.1'), node('1.1.3.1.1', 'leaf')])
        before = path.read_bytes()
        for _ in range(2):
            with index.open_index(root, path) as ix:
                self.assertEqual(ix.refreshed, ['1.1.3'])
                self.assertEqual(index.browse(ix, '1')['rows'][0]['children'], 3)
        self.assertEqual((path.read_bytes(), sorted(p.name for p in path.parent.iterdir())), (before, ['i.sqlite', 'i.sqlite.lock']))
        with self.assertRaises(OSError):
            index.open_index(root, path, rebuild=True)

    def test_repository_index_and_cli(self):
        with tmpdir() as folder:
            path = str(Path(folder) / 'repo.sqlite')

            def run(*args):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                    code = cli.main(['knowledge', '--index', path, *args])
                return code, buf.getvalue()
            code, text = run('search', '滑动部件', '--limit', '3')
            self.assertEqual(code, 0)
            self.assertTrue(text.startswith('2.2.1  Sliding parts  [category]  < State changes > '), text)
            self.assertIn('(more: --offset 3)', text)
            code, text = run('search', '滑动部仵', '--limit', '3')
            self.assertTrue(text.startswith('2.2.1  Sliding parts  [category]  ~0.67  < '), text)
            self.assertIn('(fuzzy: loose pass ran', text)
            self.assertIn('summary: ', run('browse', '2.2.1')[1])
            self.assertEqual(json.loads(run('--json', 'get', '2.2.1')[1])['children'], 5)
            self.assertEqual(run('get', '9.9')[0], 2)
            self.assertEqual(run('validate')[1], 'ok\n')

    def test_synthetic_tree_for_the_benchmark(self):
        with tmpdir() as folder:
            counts = bench.synth(folder, nodes=3000, seed=3)
            tree = store.load(folder)
            self.assertEqual(len(tree.nodes), counts['nodes'])
            self.assertGreater(counts['nodes'], 2500)
            self.assertEqual(store.validate(tree), [])
            leaf = next(n for n in tree.nodes.values() if n['kind'] == 'leaf' and n['owner'] == 'agent'
                        and n['id'].count('.') == 4)
            with index.open_index(folder, Path(folder) / 'i.sqlite') as ix:
                self.assertEqual(index.stats(ix)['nodes'], counts['nodes'])
                hits = index.search(ix, leaf['title']['en'], limit=200)[0]
                self.assertIn(leaf['id'], [h['id'] for h in hits])


class ExpandSkeletonTest(unittest.TestCase):
    def test_model_per_level(self):
        config = session.load_config()
        self.assertEqual([session.model_for_level(level, config) for level in (2, 3, 4, 5)],
                         [config['models']['upper']] * 2 + [config['models']['lower']] * 2)

    def test_all_levels_enter_ladder(self):
        proposals = [{'node': {'id': i}} for i in ('2', '2.1.1', '2.1.1.2', '2.1.1.2.3')]
        review, batch = apply.split(proposals)
        self.assertEqual((review, batch), ([], proposals))

    def test_leaf_checks(self):
        tree = small_tree()
        segments = {f's{i}': {'video': f'v{i}'} for i in range(3)}
        videos = [{'kind': 'video', 'dataset': 'd', 'segment': s} for s in segments]
        leaf = node('1.1.1.1.3', 'leaf', title={'zh': '别的规则', 'en': 'other rule'}, statement=T('一个不同的事实'),
                    refs=videos, example=T('给抽屉装滑轨'))
        self.assertEqual(checks.check_leaf(tree, leaf, parent='1.1.1.1', segments=segments), [])
        for value in (None, '切开 3 厘米钢管', '用 Bosch 角磨机切钢管'):
            candidate = dict(leaf, example=T(value))
            if value is None:
                del candidate['example']
            self.assertTrue(checks.check_leaf(tree, candidate, parent='1.1.1.1', segments=segments))
        paper = dict(leaf, refs=[{'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3'}])
        self.assertEqual(checks.check_leaf(tree, paper, parent='1.1.1.1', segments={}), [])
        dup = dict(leaf, title={'zh': '标题 1.1.1.1.1', 'en': 'x'}, statement=T('陈述 statement 1.1.1.1.1'))
        self.assertIn('duplicate', checks.check_leaf(tree, dup, parent='1.1.1.1', segments=segments)[0])
        few = dict(leaf, refs=videos[:2] + [dict(videos[0], segment='x')])
        self.assertTrue(checks.check_leaf(tree, few, parent='1.1.1.1', segments=segments)[0].startswith('refs'))
        self.assertEqual(checks.check_leaf(tree, dict(leaf, refs=[]), parent='1.1.1.1', segments=segments), [])
        numbers = dict(leaf, statement=T('夹爪每侧留 2 厘米余量'))
        self.assertTrue(checks.check_leaf(tree, numbers, parent='1.1.1.1', segments={})[0].startswith('numbers: '))
        bad_paper = dict(leaf, refs=[{'kind': 'paper', 'source': 'src1', 'locator': 'p. 7'}])
        self.assertIn('is not a section', checks.check_leaf(tree, bad_paper, parent='1.1.1.1', segments={})[0])
        self.assertTrue(checks.check_leaf(tree, node('1.1.3'), parent='1.1', segments=segments))

    def test_batch_checks(self):
        tree = small_tree()
        one = node('1.1.1.1.1.1', 'leaf', title={'zh': '唯一的子', 'en': 'only child'}, statement=T('一条规则'), example=T('给抽屉装滑轨'))
        per, batch = checks.check_batch(tree, '1.1.1.1.1', [one])
        self.assertEqual(per, [[]])
        self.assertTrue(batch[0].startswith('single-child'))
        two = node('1.1.1.1.1.2', 'leaf', title={'zh': '另一个子', 'en': 'other child'}, statement=T('另一条不同的规则'), example=T('拆下抽屉滑轨'))
        twin = dict(one, id='1.1.1.1.1.3')
        per, batch = checks.check_batch(tree, '1.1.1.1.1', [one, two, twin])
        self.assertEqual((per[:2], batch), ([[], []], []))
        self.assertTrue(any(r.startswith('format: ') or r.startswith('duplicate: ') for r in per[2]), per[2])

    def test_prompts_render(self):
        names = sorted(f.stem for f in session.PROMPTS.glob('*.md'))
        self.assertTrue(names)
        for name in names:
            slots = session.placeholders(name)
            text = session.render(name, **{s: f'<{s}>' for s in slots})
            self.assertNotIn('{{', text, name)
        with self.assertRaises(KeyError):
            session.render(names[0], unknown_slot='x')

    def test_compose_and_catalogue(self):
        with tmpdir() as folder:
            root = write_root(folder, small_nodes())
            with index.open_index(root, Path(folder) / 'index.sqlite') as idx:
                values = session.bundle(idx, '1.1.1.1.1', budget=5)
        self.assertEqual((values['position'], values['split'], values['children']),
                         ('branch 1', 'not set', '- (none)'))
        self.assertIn('1.1.1.1.2  铰链门规则 | hinged door rule  [leaf, 0]', values['siblings'])
        for role in session.ROLES:
            text = session.compose(role, values)
            self.assertNotIn('{{', text)
            self.assertTrue(text.startswith('# The ARS knowledge tree'), role)
            self.assertIn('kx_submit', text)
        self.assertIn('out/proposal.jsonl', session.compose('leaf', values, interface='files'))
        # the catalogue in the shared prompt is the README's (keys and per-position order)
        readme = Path(store.__file__).with_name('README.md').read_text(encoding='utf-8')
        common = (session.PROMPTS / 'common.md').read_text(encoding='utf-8')
        keys = re.findall(r'^\| `(\w+)` \|', readme, re.M)
        self.assertEqual(keys, re.findall(r'^\| (\w+) \| [^|]+ \| [^|]+ \|$', common, re.M)[1:])
        rows = re.findall(r'^\| [^|]+ \| (.+ → leaf) \|$', readme, re.M)
        orders = [[k.strip() for k in row.split('→')[:-1]] for row in rows]
        self.assertEqual(orders, [row.split(', ') for row in re.findall(r'^\| [^|]+ \| ([a-z, ]+) \|$', common, re.M)])
        self.assertEqual(len(orders), 10)

    def test_codex_network_and_web_search(self):
        argv = session.codex_command('codex', 'm', 'W', ['py', 'kx'])
        self.assertEqual(argv[:3], ['codex', '--search', 'exec'])                 # native web search
        for pair in (('--sandbox', 'workspace-write'), ('-c', 'sandbox_workspace_write.network_access=true'),
                     ('-c', 'web_search="live"'), ('-c', 'mcp_servers.kx.command="py"'),
                     ('-c', 'mcp_servers.kx.required=true')):  # wait for the kx handshake, never start without it
            self.assertIn(list(pair), [argv[i:i + 2] for i in range(len(argv) - 1)], pair)
        self.assertEqual(argv[-1], '-')
        off = dict(session.load_config(), codex={'sandbox': 'read-only', 'network_access': False, 'web_search': 'disabled'})
        argv = session.codex_command('codex', 'm', 'W', config=off)
        self.assertEqual(argv[:2], ['codex', 'exec'])
        self.assertIn('sandbox_workspace_write.network_access=false', argv)
        base = {'PATH': 'p'}
        env = session.codex_env(base, 'http://proxy.test:8080')                      # proxy on the child only
        self.assertEqual((env['HTTPS_PROXY'], env['HTTP_PROXY'], env['ALL_PROXY']), ('http://proxy.test:8080',) * 2 + ('',))
        self.assertEqual(base, {'PATH': 'p'})
        self.assertEqual(session.codex_env(base), base)
        meta = session.session_meta(argv, model='m', role='leaf', prompt_sha='abc', proxy='http://proxy.test:8080')
        self.assertEqual((meta['codex']['network_access'], meta['codex']['web_search'], meta['child_proxy']),
                         (True, 'live', True))
        self.assertNotIn('-', meta['argv'])


class KxTest(unittest.TestCase):
    """expand/kx.py: the expansion agents' MCP tools on a temporary root."""

    def setUp(self):
        # the fixtures write Chinese leaf prose with an English twin: pin leaf_language to zh for them
        load = session.load_config
        self.real_config = load()
        patch = mock.patch.object(session, 'load_config',
                                  side_effect=lambda *a, **k: dict(load(*a, **k), leaf_language='zh'))
        patch.start()
        self.addCleanup(patch.stop)

    def server(self, folder, nodes, **kw):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        root = write_root(folder, nodes)
        return kx.Server(root, Path(folder) / 'kx.sqlite', Path(folder) / 'log.jsonl', 's1', 'abc123', **kw), root

    RULES = {'侧装': '滑轨装在侧板外，内宽要扣两侧滑轨间隙。', '底装': '滑轨藏在底板下，厂家规定柜口与内宽之差。',
             '中装': '单根中轨在底板中线，侧面不占宽度但抽屉易晃。', '无轨': '靠侧板直接在柜体槽里滑，摩擦大易卡。',
             '甲': '甲规则。', '乙': '乙规则不同。'}

    def kids(self, *titles):
        return [{'kind': 'leaf', 'title': {'zh': t, 'en': t}, 'example': T('给抽屉装滑轨'), 'statement': T(self.RULES[t])} for t in titles]

    def test_rewrite_preserves_tree_and_can_be_undone(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            nodes = small_nodes()
            target = nodes[-1]
            target['refs'] = [dict(kind='trial', run='trial', record='notes')]
            root = write_root(folder, nodes)
            before = store.load(root).nodes
            edit = dict(title=dict(zh='倒进罐子时留点空', en='Leave space in the jar'),
                        statement=T('往罐子里倒东西时，留点空才不会洒出来。'), example=T('把豆子倒进储物罐'))
            cmd = ['knowledge', '--root', str(root), 'rewrite', '--budget', '1', '--under', target['id']]
            with mock.patch('ars.agent_workflows_verified.knowledge.rewrite.propose',
                            return_value=(json.dumps(edit), 1, 0, '')), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(cmd + ['--dry-run']), 0)
                self.assertIn(edit['example']['zh'], out.getvalue())
                self.assertEqual(store.load(root).nodes, before)
                self.assertFalse((root / store.CHANGES).exists())
                self.assertEqual(cli.main(cmd), 0)
            after = store.load(root).nodes
            n = after[target['id']]
            self.assertEqual(n['prior_text'], [dict(id=target['id'], title=target['title'], statement=target['statement'])])
            self.assertEqual(after, dict(before, **{target['id']: dict(before[target['id']], **edit,
                                                                        prior_text=n['prior_text'])}))
            kx.undo_change(root, store.read_changes(root)[-1]['id'])
            self.assertEqual(store.load(root).nodes, before)

    def test_submit(self):
        split = {'zh': '按滑轨安装方式', 'en': 'By slide mounting'}
        summary = {'zh': '抽屉的内宽取决于滑轨占掉的宽度。', 'en': 'A drawer’s inner width depends on its slides.'}
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), scope=['1.1.1.1.1'], budget=3)
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary, 'children': self.kids('侧装')})
            self.assertEqual((r['ok'], r['batch'][0][:13]), (False, 'single-child:'))
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'children': self.kids('侧装', '底装')})
            self.assertIn('give its summary', r['batch'][0])
            bad = self.kids('侧装', '底装')
            bad[1]['statement'] = T('每侧约 13 毫米。')
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary, 'children': bad})
            self.assertEqual((r['ok'], r['children'][1][0][:9]), (False, 'numbers: '))
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary,
                            'children': self.kids('侧装', '底装')})
            self.assertEqual((r['ok'], r['ids']), (True, ['1.1.1.1.1.1', '1.1.1.1.1.2']))
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            self.assertEqual((tree.get('1.1.1.1.1')['kind'], tree.get('1.1.1.1.1')['split']), ('category', split))
            self.assertNotIn('statement', tree.get('1.1.1.1.1'))
            r = srv.submit({'parent': '1.1.1.2.1', 'children': self.kids('甲', '乙')})
            self.assertIn('outside this session', r['batch'][0])
            r = srv.submit({'parent': '1.1.1.1.1', 'children': self.kids('中装', '无轨')})
            self.assertTrue(r['batch'][0].startswith('budget: 1 of 3'))
            r = srv.submit({'parent': '1.1.1.1.1', 'children': self.kids('中装')})  # a parent with children may take one
            self.assertEqual(r['ids'], ['1.1.1.1.1.3'])

    def test_review_route_and_protocol(self):
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes())
            kids = [{'kind': 'category', 'title': {'zh': t, 'en': t}, 'summary': {'zh': t + '的规律。', 'en': t}}
                    for t in ('甲类', '乙类')]
            r = srv.submit({'parent': '1.1.2.1', 'split': {'zh': '按结构', 'en': 'By structure'}, 'children': kids})
            self.assertEqual((r['ok'], r['review']), (True, False))  # level-5 children are written
            r = srv.submit({'parent': '1.1', 'split': {'zh': '按结构', 'en': 'By structure'}, 'children': kids})
            self.assertFalse(r['ok'])
            self.assertNotIn('1.1.3', store.load(root))
            self.assertIn('rationale:', r['batch'][0])
            reply = srv.answer({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': 'x'}})
            self.assertEqual(reply['result']['serverInfo']['name'], 'kx')
            names = [t['name'] for t in srv.answer({'id': 2, 'method': 'tools/list'})['result']['tools']]
            self.assertEqual(names, ['kx_search', 'kx_browse', 'kx_get', 'kx_path', 'kx_siblings', 'kx_submit',
                                     'kx_refine', 'kx_report', 'kx_regroup', 'kx_resplit', 'kx_move'])
            text = srv.answer({'id': 3, 'method': 'tools/call',
                               'params': {'name': 'kx_path', 'arguments': {'id': '1.1.1.1.2'}}})['result']
            self.assertFalse(text['isError'], text)
            self.assertIn('1.1.1.1  title 1.1.1.1', text['content'][0]['text'])
            text = srv.answer({'id': 4, 'method': 'tools/call',
                               'params': {'name': 'kx_report', 'arguments': {'kind': 'stop', 'node': '1.1.1.1.2',
                                                                            'reason': 'no_split', 'note': 'x'}}})
            self.assertEqual(text['result']['content'][0]['text'], 'recorded\n')
            self.assertIsNone(srv.answer({'method': 'notifications/initialized'}))
            log = [json.loads(line) for line in (Path(folder) / 'log.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([e['tool'] for e in log], ['kx_path', 'kx_report'])
            self.assertEqual({e['prompt'] for e in log}, {'abc123'})


    def test_leaf_language_en(self):
        """leaf_language en (expand/config.json): kx lists, asks for and keeps English-only leaf prose, with titles,
        summaries and splits still {zh, en}; the zh tree asks for both languages; the prompt rules follow."""
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        split = {'zh': '按滑轨安装方式', 'en': 'By slide mounting'}
        summary = {'zh': '抽屉的内宽取决于滑轨占掉的宽度。', 'en': 'A drawer’s inner width depends on its slides.'}
        kids = [{'kind': 'leaf', 'title': {'zh': '侧装', 'en': 'Side-mounted slides'},
                 'statement': {'en': 'When slides sit outside the side panels, the inner width loses both slide gaps.'},
                 'example': {'en': 'fitting slides to a drawer'},
                 'note': {'en': 'Only the width; the depth is a sibling.'}},
                {'kind': 'leaf', 'title': {'zh': '底装', 'en': 'Under-mounted slides'},
                 'statement': {'en': 'Slides hidden under the bottom panel take no width; the maker gives the gap.'},
                 'example': {'en': 'replacing a kitchen drawer'}}]
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), scope=['1.1.1.1.1'], budget=3, leaf='en')
            listed = json.dumps(srv.answer({'id': 1, 'method': 'tools/list'})['result']['tools'], ensure_ascii=False)
            self.assertIn('{en}: English only.', listed)
            self.assertNotIn('Chinese text and its faithful English twin', listed)
            self.assertNotIn('x-prose', listed)
            both = [dict(k, statement=T(k['statement']['en'])) for k in kids]
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary, 'children': both})
            self.assertFalse(r['ok'])
            self.assertTrue(r['batch'][0].startswith('format: child 1 statement is English only'), r)
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary, 'children': kids})
            self.assertTrue(r['ok'], r)
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            for i, kid in zip(r['ids'], kids):
                leaf = tree.get(i)
                self.assertEqual(leaf['title'], kid['title'])
                for k in store.PROSE:
                    self.assertEqual(leaf.get(k), kid.get(k))
                    self.assertIsNone(store.CJK.search(json.dumps(leaf.get(k, ''), ensure_ascii=False)), leaf)
            self.assertEqual(tree.get('1.1.1.1.1')['split'], split)
            # nothing for the translation step to do: prose-apply leaves English-only leaves as they are
            self.assertEqual(kx.prose_apply(root, {})['nodes'], 0)
            r = srv.refine({'node': r['ids'][0], 'statement': T('滑轨装在侧板外，内宽要扣两侧滑轨间隙。')})
            self.assertIn('format: statement is English only', json.dumps(r, ensure_ascii=False))
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), scope=['1.1.1.1.1'], budget=3, leaf='zh')
            listed = json.dumps(srv.answer({'id': 1, 'method': 'tools/list'})['result']['tools'], ensure_ascii=False)
            self.assertIn('Chinese text and its faithful English twin', listed)
            r = srv.submit({'parent': '1.1.1.1.1', 'split': split, 'summary': summary, 'children': kids})
            self.assertFalse(r['ok'])
            self.assertTrue(r['batch'][0].startswith('format: child 1 statement is {"zh"'), r)
        config = session.load_config()
        self.assertEqual(session.leaf_language(self.real_config), 'en')  # the growth writes English-only leaf prose
        for lang, own, other in (('en', 'Statement `{en}`', 'Statement `{zh, en}`'),
                                 ('zh', 'Statement `{zh, en}`', 'Statement `{en}`')):
            with mock.patch.object(session, 'load_config', return_value=dict(config, leaf_language=lang)):
                text = session.render('common', interface='')
            self.assertIn(own, text)
            self.assertNotIn(other, text)
            self.assertNotIn('{{leaf_rules}}', text)
        with mock.patch.object(session, 'load_config', return_value=dict(config, leaf_language='fr')):
            self.assertRaisesRegex(ValueError, 'leaf_language must be one of', session.leaf_language)

    def test_prose_apply_migrates_and_can_be_undone(self):
        """kx prose-apply: plain-string prose becomes {zh, en} (or {en} when it holds no Chinese), one change line
        per shard whose before holds the old texts; a node with a missing or unusable translation stays as it was.
        The old plain-string form is no longer valid, so the lines are a record, not an undo."""
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        nodes = small_nodes()
        for n in nodes:
            if n['kind'] == 'leaf':
                n['statement'] = n['statement']['zh']
        nodes[4]['note'] = '只写宽度'
        nodes[4]['refs'] = [dict(kind='trial', run='trial', record='notes', gist='试过一次')]
        nodes[5]['statement'] = 'Check the hinge side first.'
        texts = {n['statement'] for n in nodes if n['kind'] == 'leaf'} | {'只写宽度', '试过一次'}
        translations = {t: 'English ' + en_twin(t) for t in texts if store.CJK.search(t)}
        translations['放入容器时留余量 margin'] = '留余量'  # still Chinese: unusable
        with tmpdir() as folder:
            root = write_root(folder, nodes)
            before = store.load(root).nodes
            res = kx.prose_apply(root, translations, session='prose-test')
            self.assertEqual(res['missing'], ['放入容器时留余量 margin'])
            self.assertEqual((res['nodes'], res['texts'], res['refused']), (3, 5, {}))
            tree = store.load(root)
            self.assertEqual(tree.get('1.1.1.1.1')['statement'],
                             {'zh': before['1.1.1.1.1']['statement'], 'en': translations[before['1.1.1.1.1']['statement']]})
            self.assertEqual(tree.get('1.1.1.1.1')['note'], {'zh': '只写宽度', 'en': translations['只写宽度']})
            self.assertEqual(tree.get('1.1.1.1.1')['refs'][0]['gist'], translations['试过一次'])
            self.assertEqual(tree.get('1.1.1.1.2')['statement'], {'en': 'Check the hinge side first.'})
            self.assertEqual(tree.get('1.1.2.1.1'), before['1.1.2.1.1'])
            self.assertEqual([p for p in store.validate(tree) if not p.startswith('1.1.2.1.1:')], [])
            lines = store.read_changes(root)
            self.assertEqual(len(lines), len(res['changes']))
            self.assertEqual({(c['kind'], c['session']) for c in lines}, {('prose_english', 'prose-test')})
            self.assertEqual(kx.prose_apply(root, translations)['nodes'], 0)  # already applied
            recorded = {i: n for c in lines for i, n in c['before'].items()}
            self.assertEqual(sorted(recorded), ['1.1.1.1.1', '1.1.1.1.2', '1.1.1.2.1'])
            self.assertEqual({i: {k: v for k, v in n.items() if k != '_shard'} for i, n in recorded.items()},
                             {i: {k: v for k, v in before[i].items() if k != '_shard'} for i in recorded})
            self.assertRaisesRegex(ValueError, 'leaf without a statement', kx.undo_change, root, lines[0]['id'])

    def test_review_apply(self):
        """kx review-apply: each decision one undoable change line; a node no longer flagged is skipped."""
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx, review_apply
        by = 'reviewer'
        nodes = small_nodes()
        nodes[2] = dict(nodes[2], split={'zh': '按结构', 'en': 'By structure'})
        nodes[6] = dict(nodes[6], split={'zh': '按方向', 'en': 'By direction'})
        nodes += [node('1.1.1.1.3', 'leaf', flag='wordy'), node('1.1.1.1.4', 'leaf', flag='numbers'),
                  node('1.1.1.2.2', 'leaf', flag='off scope'), node('1.1.1.2.3', 'leaf', flag='duplicate')]
        rows = [{'id': '1.1.1.1.3', 'decision': 'accept_edit', 'text': {'statement': T('先看前方是否空着。')}},
                {'id': '1.1.1.1.4', 'decision': 'accept_edit', 'text': {'statement': T('每侧留 13 毫米。')}},
                {'id': '1.1.2.1.1', 'decision': 'move', 'target': '1.1.1.2'},
                {'id': '1.1.1.2.2', 'decision': 'accept'},
                {'id': '1.1.1.2.3', 'decision': 'merge_into', 'target': '1.1.1.2.1',
                 'text': {'statement': T('拉开抽屉前先看前方是否空着。')}},
                {'id': '1.1.1.1.2', 'decision': 'accept'}]
        with tmpdir() as folder:
            root = write_root(folder, nodes)
            path = Path(folder) / 'decisions.jsonl'
            path.write_text(json.dumps({'id': '1.1.2.1', 'decision': 'reject'}) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'bad decision line'):
                review_apply.read_decisions(path)
            path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
            rows = review_apply.read_decisions(path)
            dry = review_apply.review_apply(root, rows, approved_by=by, dry_run=True)
            self.assertEqual([r['outcome'] for r in dry], ['would_apply', 'refused', 'would_apply', 'would_apply',
                                                            'would_apply', 'skipped'])
            self.assertTrue(dry[1]['problems'][0].startswith('numbers: '))
            self.assertEqual(store.read_changes(root), [])
            res = review_apply.review_apply(root, rows, approved_by=by)
            self.assertEqual([r['outcome'] for r in res], [r['outcome'].replace('would_apply', 'applied') for r in dry])
            self.assertEqual(res[2]['moves'], {'1.1.2.1.1': '1.1.1.2.4'})
            tree = store.load(root)
            self.assertEqual([i for i in ('1.1.1.1.3', '1.1.1.2.4', '1.1.1.2.2', '1.1.1.1.4') if 'flag' in tree.get(i)],
                             ['1.1.1.1.4'])
            self.assertEqual(tree.get('1.1.1.2.1')['statement']['zh'], '拉开抽屉前先看前方是否空着。')
            self.assertNotIn('1.1.1.2.3', tree)
            self.assertEqual(store.resolve('1.1.2.1.1', store.read_moves(root), tree.__contains__), '1.1.1.2.4')
            lines = store.read_changes(root)
            self.assertEqual({(c['kind'], c['approved_by']) for c in lines},
                             {('review_accept', by), ('review_move', by), ('review_merge', by)})
            again = review_apply.review_apply(root, rows, approved_by=by)
            self.assertEqual([r['outcome'] for r in again], ['skipped', 'refused'] + ['skipped'] * 4)
            kx.undo_change(root, res[2]['change'])
            kx.undo_change(root, res[4]['change'])
            tree = store.load(root)
            self.assertEqual(tree.get('1.1.2.1.1')['flag'], 'unclear')
            self.assertEqual(tree.get('1.1.1.2.3')['flag'], 'duplicate')
            self.assertEqual(tree.get('1.1.1.2.1')['statement']['zh'], '拉开抽屉前先看前方 drawer clearance')

    def test_kx_source_cites_a_web_page(self):
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), allow=['kx_source'])
            text, _ = srv.call('kx_source', {'url': 'http://x.org/a', 'title': 'A', 'section': 's', 'gist': 'g'})
            self.assertIn('https URL', text)
            text, _ = srv.call('kx_source', {'url': 'https://x.org/a', 'title': 'A', 'section': 'Fit', 'gist': 'g'})
            self.assertTrue(srv.source.startswith('web:'), text)
            card = store.load_sources(root)[srv.source]
            self.assertEqual((card['url'], card['sections']), ('https://x.org/a', [{'locator': 'Fit', 'gist': 'g'}]))
            self.assertEqual(srv._ref('g'), {'kind': 'paper', 'source': srv.source, 'locator': 'Fit', 'gist': 'g'})

    def test_flag_gate_and_excluded_rows(self):
        """Every flag keeps the node in the tree with its reason as the flag; an off_scope report leaves a row
        with the session's source in excluded.jsonl."""
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), allow=['kx_flag'])
            (root / 'sources.jsonl').write_text(json.dumps(CARD) + '\n', encoding='utf-8')
            srv.source, srv.locator = 'src1', 'sec. 3'
            text, _ = srv.call('kx_flag', {'node': '1.1.1.2.1', 'reason': 'algorithm: a solver mode.'})
            self.assertTrue(text.startswith('flagged 1.1.1.2.1'), text)
            self.assertIn('1.1.1.2.1', store.load(root))
            srv.call('kx_flag', {'node': '1.1.1.1.2', 'reason': 'niche: one trade.'})
            self.assertEqual(store.load(root).get('1.1.1.1.2')['flag'], 'niche: one trade.')
            srv.call('kx_report', {'kind': 'off_scope', 'node': '1.1.1', 'note': 'plant design'})
            rows = [json.loads(l) for l in (root / kx.EXCLUDED_FILE).read_text(encoding='utf-8').splitlines()]
            self.assertEqual([(r['kind'], r['node'], bool(r['pending'])) for r in rows],
                             [('off_scope_report', '1.1.1', False)])
            self.assertEqual(rows[0]['refs'], [{'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3'}])
            self.assertEqual(store.load(root).get('1.1.1.2.1')['statement']['zh'], '拉开抽屉前先看前方 drawer clearance')

    def test_service_session_over_tcp(self):
        """One session through the kx_service: the client relays the MCP stream to a forked kx server, which writes
        the session log as a kx process would."""
        import subprocess
        import sys
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx_service
        src = str(Path(__file__).resolve().parents[2] / 'src')
        env = dict(os.environ, PYTHONPATH=src, PYTHONDONTWRITEBYTECODE='1')
        with tmpdir() as folder:
            root = write_root(folder, small_nodes())
            svc = subprocess.Popen([sys.executable, '-m', 'ars.agent_workflows_verified.flows.knowledge_growth.expand.kx_service', 'serve',
                                    '--port', '0'], stdout=subprocess.PIPE, env=env)
            try:
                port = json.loads(svc.stdout.readline())['port']
                args = ['--root', str(root), '--index', str(Path(folder) / 'kx.sqlite'), '--log',
                        str(Path(folder) / 'log.jsonl'), '--session', 's1', '--prompt-sha', 'abc123']
                argv = kx_service.client_argv(args, port)
                self.assertEqual(kx_service.kx_args(session.kx_command('py', root=root, index='i', log='l',
                                                                       session='s1', prompt_sha='x'))[:2],
                                 ['--root', str(root)])
                lines = [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': 'x'}},
                         {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
                         {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call',
                          'params': {'name': 'kx_path', 'arguments': {'id': '1.1.1.1.2'}}}]
                r = subprocess.run(argv, input=''.join(json.dumps(m) + '\n' for m in lines).encode(),
                                   capture_output=True, env=env, timeout=120)
                replies = [json.loads(l) for l in r.stdout.decode('utf-8').splitlines()]
                self.assertEqual([m['id'] for m in replies], [1, 2])
                self.assertEqual(replies[0]['result']['serverInfo']['name'], 'kx')
                self.assertIn('1.1.1.1  title 1.1.1.1', replies[1]['result']['content'][0]['text'])
                log = (Path(folder) / 'log.jsonl').read_text(encoding='utf-8').splitlines()
                self.assertEqual([json.loads(l)['tool'] for l in log], ['kx_path'])
            finally:
                svc.kill()
                svc.wait()
                svc.stdout.close()

    def test_video_ref_migration(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        old = dict(kind='paper', source='vid-test', locator='sec. 3', gist='Observed motion.')
        paper = dict(kind='paper', source='src1', locator='sec. 3')
        with tmpdir() as folder:
            root = write_root(folder, [node('1', refs=[old, paper]), node('2', refs=[old])])
            cards = [CARD, dict(CARD, id='vid-test', window_s=[3, 4])]
            (root / store.SOURCES).write_text(''.join(json.dumps(c) + '\n' for c in cards), encoding='utf-8')
            result = kx.migrate_video_refs(root)
            self.assertEqual((set(result['changes']), result['refs']), ({'1', '2'}, 2))
            new = dict(old, kind='video', evidence='human_video')
            tree = store.load(root)
            self.assertEqual(tree.get('1')['refs'], [new, paper])
            self.assertEqual(store.ref_problems(new, tree.sources), '')
            self.assertEqual(kx.migrate_video_refs(root)['changes'], {})
            kx.undo_change(root, result['changes']['1'])
            self.assertEqual(store.load(root).get('1')['refs'], [old, paper])
            server = kx.Server(root, Path(folder) / 'index', Path(folder) / 'log', 'test', 'sha',
                               source='vid-test', locator='sec. 3')
            self.assertEqual(server._ref(old['gist']), new)

    def test_source_card_evidence_reaches_refs(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        loc = CARD['sections'][0]['locator']
        bare = dict(kind='paper', source='trace-x', locator=loc)
        with tmpdir() as folder:
            root = write_root(folder, [node('1', refs=[bare])])
            card = dict(CARD, id='trace-x', evidence='sim_verified', embodiment='arm2')
            (root / store.SOURCES).write_text(json.dumps(card) + '\n', encoding='utf-8')
            server = kx.Server(root, Path(folder) / 'index', Path(folder) / 'log', 'test', 'sha',
                               source='trace-x', locator=loc)
            ref = server._ref('Seen.')
            self.assertEqual(ref, dict(bare, evidence='sim_verified', embodiment='arm2', gist='Seen.'))
            self.assertEqual(store.ref_problems(ref, store.load(root).sources), '')
            kx.backfill_evidence(root)
            self.assertEqual(store.load(root).get('1')['refs'], [dict(bare, evidence='sim_verified', embodiment='arm2')])

    def test_source_refs_and_refine(self):
        with tmpdir() as folder:
            nodes = small_nodes()
            root = write_root(folder, nodes)
            (root / 'sources.jsonl').write_text(json.dumps(CARD) + '\n', encoding='utf-8')
            from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
            srv = kx.Server(root, Path(folder) / 'kx.sqlite', Path(folder) / 'log.jsonl', 's1', 'abc',
                            source='src1', locator='sec. 3')
            kids = self.kids('甲', '乙')
            kids[0]['gist'] = 'Rule A.'
            r = srv.submit({'parent': '1.1.1.1.1', 'split': {'zh': '按结构', 'en': 'By structure'},
                            'summary': {'zh': '甲乙两类规则。', 'en': 'Rules of kinds A and B.'}, 'children': kids})
            self.assertTrue(r['ok'], r)
            tree = store.load(root)
            self.assertEqual(tree.get('1.1.1.1.1.1')['refs'],
                             [{'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3', 'gist': 'Rule A.'}])
            self.assertNotIn('gist', tree.get('1.1.1.1.1.1'))
            self.assertEqual(store.validate(tree), [])
            missing = srv.refine({'node': '1.1.1.2.1', 'statement': T('拉开前先看前方有没有空间。')})
            self.assertIn('example', missing['problems'][0])
            r = srv.refine({'node': '1.1.1.2.1', 'example': T('拉开挨着椅子的抽屉'),
                            'statement': T('拉开前先看前方有没有空间。'), 'gist': 'Look first.'})
            self.assertEqual((r['ok'], r['fields'], r['cited']), (True, ['example', 'statement'], True))
            self.assertEqual(store.load(root).get('1.1.1.2.1')['statement']['zh'], '拉开前先看前方有没有空间。')
            r = srv.refine({'node': '1.1.1.2.1'})
            self.assertTrue(r['problems'][0].startswith('nothing_new'))
            r = srv.refine({'node': '1.1.1.2.1', 'example': T('拉开挨着椅子的抽屉'), 'statement': T('每次拉开约 5 厘米。')})
            self.assertTrue(r['problems'][0].startswith('numbers: '), r)
            r = srv.refine({'node': '1.1.1', 'summary': {'zh': '新的', 'en': 'new'}})
            self.assertTrue(r['problems'][0].startswith('rationale: '), r)
            r = srv.refine({'node': '1.1.1'})  # citing a reviewed node is allowed
            self.assertEqual((r['ok'], r['cited']), (True, True))
            r = srv.refine({'node': '1.1.1.1.2', 'summary': {'zh': '叶子', 'en': 'leaf'}})
            self.assertIn('format: a leaf has no summary', r['problems'])
            r = srv.refine({'node': '1.1.1.1.2', 'aliases': ['door rule']})
            self.assertIn('format: a leaf has no aliases', r['problems'])
            self.assertEqual(store.validate(store.load(root)), [])

    def test_refine_aliases_on_a_capability(self):
        nodes = small_nodes()
        nodes[4] = dict(nodes[4], binds={'tools': ['ars_fk']})  # 1.1.1.1.1 binds code: a capability
        with tmpdir() as folder:
            srv, root = self.server(folder, nodes)
            r = srv.refine({'node': '1.1.1.1.1', 'aliases': ['drawer joint']})
            self.assertTrue(r['ok'], r)
            self.assertEqual(store.load(root).get('1.1.1.1.1')['aliases'], ['drawer joint'])

    def test_length_fanout_flag(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        config = session.load_config()
        config['limits'] = dict(config.get('limits') or {}, max_children=4)
        leaf = lambda t, s: {'kind': 'leaf', 'title': {'zh': t, 'en': t}, 'example': T('移动纸箱'), 'statement': T(s)}
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes(), config=config, allow=['kx_flag'])
            r = srv.submit({'parent': '1.1.1.2', 'children': [leaf('长', '先看' + '侧面' * 40 + '。')]})
            self.assertTrue(r['children'][0][0].startswith('length: '), r)
            r = srv.submit({'parent': '1.1.1.2', 'children': [leaf('短', '先看侧面再推。'), leaf('句', '先看。再推。')]})
            self.assertTrue(r['children'][1][0].startswith('length: '), r)  # one sentence per statement
            r = srv.refine({'node': '1.1.1.2.1', 'example': T('拉开挨着椅子的抽屉'), 'statement': T('拉开前' + '确认' * 40 + '。')})
            self.assertTrue(r['problems'][0].startswith('length: '), r)
            kids = [leaf('侧推', '从侧面推动箱体。'), leaf('顶压', '从顶部压住再拖。'), leaf('抬起', '先抬起一端再移。')]
            self.assertTrue(srv.submit({'parent': '1.1.1.2', 'children': kids})['ok'])
            r = srv.submit({'parent': '1.1.1.2', 'children': [leaf('滚动', '垫上滚轴后推动。')]})
            self.assertTrue(r['batch'][0].startswith('fanout: 1.1.1.2 would have 5 children, at most 4'), r)
            self.assertIn('kx_regroup', r['batch'][0])
            names = [t['name'] for t in srv.answer({'id': 1, 'method': 'tools/list'})['result']['tools']]
            self.assertIn('kx_flag', names)
            r = srv.flag({'node': '1.1.1.2.2', 'reason': 'Machine design, not handling.'})
            self.assertTrue(r['ok'], r)
            n = store.load(root).get('1.1.1.2.2')
            self.assertEqual(n['flag'], 'Machine design, not handling.')
            self.assertIn('evidence:', ' '.join(srv.flag({'node': '1.1.1', 'reason': 'x'})['problems']))
            self.assertEqual(srv.call('kx_report', {'kind': 'off_scope', 'node': '1.1', 'note': 'oven design'}),
                             ('recorded\n', False))
            self.assertEqual(store.validate(store.load(root)), [])
            self.assertEqual(kx.OPTIONAL_TOOLS, ('kx_flag', 'kx_source'))
        with tmpdir() as folder:  # without --allow kx_flag is neither listed nor callable
            srv, root = self.server(folder, small_nodes())
            self.assertTrue(srv.call('kx_flag', {'node': '1.1.1.1.2', 'reason': 'x'})[1])

    def regroup_root(self, folder, **kw):
        """1.1.1.2 (under 1.1.1, which splits by structure) with four leaves; 1.1.1.2.1 cites 1.1.1.2.4 in its note."""
        nodes = small_nodes()
        nodes[2] = dict(nodes[2], split={'zh': '按结构', 'en': 'By structure'})
        nodes[7] = dict(nodes[7], note=T('先抬起的情况见 1.1.1.2.4。'))
        for k, (t, s) in enumerate((('侧推', '从侧面推动箱体。'), ('顶压', '从顶部压住再拖。'), ('抬起', '先抬起一端再移。')), 2):
            nodes.append(node(f'1.1.1.2.{k}', 'leaf', title={'zh': t, 'en': t}, statement=T(s)))
        srv, root = self.server(folder, nodes, **kw)
        self.local_regroup_policy(root)
        return srv, root

    def local_regroup_policy(self, root):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import ladder
        table = dict(ladder.DEFAULT, regroup=['T0'] * 5)
        (root / store.POLICY).write_text(json.dumps({'schema': store.POLICY_SCHEMA, 'ladder': table}))

    CATEGORY = {'title': {'zh': '移动箱体', 'en': 'Moving the box'},
                'summary': {'zh': '推或抬着移动箱体的做法。', 'en': 'Ways to move the box by pushing or lifting.'},
                'split': {'zh': '按动作阶段', 'en': 'By action phase'}}

    def test_regroup_and_redirects(self):
        with tmpdir() as folder:
            srv, root = self.regroup_root(folder)
            call = lambda **kw: srv.regroup(dict({'parent': '1.1.1.2', 'category': self.CATEGORY,
                                                  'dimension': 'phase', 'members': ['1.1.1.2.2', '1.1.1.2.4']}, **kw))
            r = call(dimension='colour')
            self.assertTrue(r['problems'][0].startswith('split: dimension'), r)
            r = call(category=dict(self.CATEGORY, split={'zh': '按结构', 'en': 'By structure'}))
            self.assertTrue(r['problems'][0].startswith("split: 1.1.1 already splits by 'By structure'"), r)
            r = call(members=['1.1.1.2.1', '1.1.1.2.2', '1.1.1.2.3', '1.1.1.2.4'])
            self.assertTrue(any(p.startswith('single-child: ') for p in r['problems']), r)
            r = call(members=['1.1.1.2.2'])
            self.assertTrue(any(p.startswith('fanout: ') for p in r['problems']), r)
            r = call(members=['1.1.1.2.2', '1.1.2.1'])
            self.assertTrue(any(p.startswith('format: members') for p in r['problems']), r)
            r = srv.regroup({'parent': '1.1', 'category': self.CATEGORY, 'dimension': 'phase',
                             'members': ['1.1.1', '1.1.2']})
            self.assertTrue(r['problems'][0].startswith('single-child: '), r)
            self.assertFalse((root / store.MOVES).exists())
            text, err = srv.call('kx_regroup', {'parent': '1.1.1.2', 'category': self.CATEGORY, 'dimension': 'phase',
                                                'members': ['1.1.1.2.2', '1.1.1.2.4']})
            self.assertFalse(err)
            self.assertTrue(text.startswith('regrouped under 1.1.1.2: new category 1.1.1.2.5; moved '
                                            '1.1.1.2.2 -> 1.1.1.2.5.1, 1.1.1.2.4 -> 1.1.1.2.5.2'), text)
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            self.assertEqual(tree.children('1.1.1.2'), ['1.1.1.2.1', '1.1.1.2.3', '1.1.1.2.5'])
            self.assertEqual(tree.get('1.1.1.2.5')['split'], self.CATEGORY['split'])
            self.assertEqual(tree.get('1.1.1.2.5.2')['statement']['zh'], '先抬起一端再移。')
            self.assertEqual(tree.get('1.1.1.2.1')['note']['zh'], '先抬起的情况见 1.1.1.2.5.2。')  # citation follows
            moves = store.read_moves(root)
            self.assertEqual((moves[0]['session'], moves[0]['category'], moves[0]['dimension']),
                             ('s1', '1.1.1.2.5', 'phase'))
            self.assertEqual(moves[0]['moves'], {'1.1.1.2.2': '1.1.1.2.5.1', '1.1.1.2.4': '1.1.1.2.5.2'})
            # old ids resolve in the read tools, the CLI and the write tools
            text = srv.call('kx_get', {'id': '1.1.1.2.4'})[0]
            self.assertTrue(text.startswith('(1.1.1.2.4 has moved to 1.1.1.2.5.2)\n'), text)
            self.assertIn('"id": "1.1.1.2.5.2"', text)
            self.assertIn('1.1.1.2.5.2', srv.call('kx_browse', {'id': '1.1.1.2.5'})[0])
            self.assertIn('1.1.1.2.5.1', srv.call('kx_search', {'text': '侧推', 'under': '1.1.1.2.2'})[0])
            self.assertIn('1.1.1.2.5  Moving the box', srv.call('kx_path', {'id': '1.1.1.2.4'})[0])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = cli.main(['knowledge', '--root', str(root), '--index', str(Path(folder) / 'kx.sqlite'),
                                 '--json', 'get', '1.1.1.2.2'])
            self.assertEqual((code, json.loads(buf.getvalue())['id']), (0, '1.1.1.2.5.1'))
            r = srv.refine({'node': '1.1.1.2.2', 'example': T('拉开挨着椅子的抽屉'), 'statement': T('从侧面推动箱体下部。')})
            self.assertEqual((r['ok'], r['node']), (True, '1.1.1.2.5.1'), r)
            r = srv.flag({'node': '1.1.1.2.3', 'reason': 'Not handling.'})
            self.assertTrue(r['ok'], r)
            r = call(members=['1.1.1.2.1', '1.1.1.2.3'])  # a flagged node does not move
            self.assertTrue(any('duplicate:' in p for p in r['problems']), r)
            self.assertEqual(store.resolve('1.1.1.2.4', moves, tree.__contains__), '1.1.1.2.5.2')
            chain = [{'moves': {'a': 'b'}}, {'moves': {'b': 'c'}}]
            self.assertEqual(store.resolve('a', chain, {'c'}.__contains__), 'c')
            self.assertIsNone(store.resolve('x', chain, {'c'}.__contains__))

    def test_regroup_with_concurrent_writers(self):
        import threading
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            _, root = self.regroup_root(folder)
            make = lambda name: kx.Server(root, Path(folder) / 'kx.sqlite', Path(folder) / f'{name}.jsonl', name, 'x')
            texts = ['从侧面推动箱体' + '慢' * k + '。' for k in range(1, 9)]
            leaves = [{'kind': 'leaf', 'title': {'zh': t, 'en': t}, 'example': T('移动纸箱'), 'statement': T(s)}
                      for t, s in (('斜推', '斜着用力时要防止箱体转动。'), ('拖拽', '拖拽前先确认底面不会刮伤。'),
                                   ('滚动', '垫上滚轴后再推。'))]
            results, start = {'refine': [], 'submit': [], 'regroup': []}, threading.Barrier(3)

            def refine():
                srv = make('a')
                start.wait()
                for t in texts:  # always names the old id
                    results['refine'].append(srv.refine({'node': '1.1.1.2.2', 'example': T('拉开挨着椅子的抽屉'), 'statement': T(t)}))

            def submit():
                srv = make('b')
                start.wait()
                for c in leaves:
                    results['submit'].append(srv.submit({'parent': '1.1.1.2', 'children': [c]}))

            def regroup():
                srv = make('c')
                start.wait()
                results['regroup'].append(srv.regroup({'parent': '1.1.1.2', 'category': self.CATEGORY,
                                                       'dimension': 'phase', 'members': ['1.1.1.2.2', '1.1.1.2.4']}))
            threads = [threading.Thread(target=f) for f in (refine, submit, regroup)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertTrue(all(r['ok'] for rs in results.values() for r in rs), results)
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            moved = results['regroup'][0]['moves']['1.1.1.2.2']
            self.assertEqual(tree.get(moved)['statement']['zh'], texts[-1])
            self.assertEqual(len(tree.children('1.1.1.2')), 3 + len(leaves))
            self.assertEqual(len(tree.nodes), len(small_nodes()) + 3 + len(leaves) + 1)

    def reviewed_root(self, folder, policy=True, **kw):
        """1.1.1 (level 3, split by structure) with seven level-4 children: 1.1.1.1 holds the leaves, 1.1.1.2 cites
        1.1.1.1.2 in its note, level 1 cites 1.1.1.3, 1.1.1.7 is flagged. With `policy` the root lets kx_regroup move
        them."""
        nodes = small_nodes()
        nodes[0] = dict(nodes[0], note=T('细分见 1.1.1.3。'))
        nodes[2] = dict(nodes[2], split={'zh': '按结构', 'en': 'By structure'})
        nodes[3] = dict(nodes[3], split={'zh':'门形','en':'Door shape'})
        nodes[6] = dict(nodes[6], note=T('铰链门见 1.1.1.1.2。'))
        nodes += [node(f'1.1.1.{k}', title={'zh': '结构' + z, 'en': 'structure ' + e}, summary={'zh': z, 'en': e})
                  for k, z, e in ((3, '甲', 'A'), (4, '乙', 'B'), (5, '丙', 'C'), (6, '丁', 'D'))]
        nodes.append(node('1.1.1.7', flag='Not handling.'))
        srv, root = self.server(folder, nodes, **kw)
        if policy:
            self.local_regroup_policy(root)
        return srv, root

    TEXT_KEYS = ('title', 'summary', 'statement', 'note', 'split', 'aliases', 'kind')

    def texts(self, tree, ids):
        return {i: {k: tree.get(i).get(k) for k in self.TEXT_KEYS} for i in ids}

    def test_reviewed_regroup_texts_redirects_and_undo(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        members = ['1.1.1.1', '1.1.1.2', '1.1.1.3']
        call = lambda srv, **kw: srv.regroup(dict({'parent': '1.1.1', 'category': self.CATEGORY,
                                                   'dimension': 'phase', 'members': members}, **kw))
        with tmpdir() as folder:  # no policy.json: children at reviewed levels stay where they are
            srv, root = self.reviewed_root(folder, policy=False)
            r = call(srv)
            self.assertIn('rationale:',r['problems'][0])
            self.assertFalse((root / store.MOVES).exists())
        with tmpdir() as folder:
            srv, root = self.reviewed_root(folder)
            before = store.load(root)
            r = srv.regroup({'parent': '1.1', 'category': self.CATEGORY, 'dimension': 'phase',
                             'members': ['1.1.1', '1.1.2']})
            self.assertTrue(r['problems'][0].startswith('single-child:'), r)  # level 3 never moves
            text, err = srv.call('kx_regroup', {'parent': '1.1.1', 'category': self.CATEGORY, 'dimension': 'phase',
                                                'members': members})
            self.assertFalse(err, text)
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])  # unrewritten citations of old ids still resolve
            line = store.read_moves(root)[-1]
            self.assertNotIn('t', line)
            self.assertEqual(line['category'], '1.1.1.8')
            moved = line['moves']
            self.assertEqual(moved['1.1.1.1.2'], '1.1.1.8.1.2')
            fixed = [i for i in moved if store.depth(i) <= 4]
            self.assertEqual(fixed, ['1.1.1.1', '1.1.1.2', '1.1.1.3'])
            self.assertEqual(self.texts(tree, [moved[i] for i in fixed]),
                             {moved[i]: v for i, v in self.texts(before, fixed).items()})
            self.assertEqual(tree.get('1.1.1.8.1.2')['statement']['zh'], '陈述 statement 1.1.1.8.1.2')  # deeper text follows
            for i in ('1', '1.1', '1.1.1', '1.1.1.4'):  # levels 1-4 that stay are untouched
                self.assertEqual(self.texts(tree, [i]), self.texts(before, [i]))
            self.assertEqual(tree.get('1')['note']['zh'], '细分见 1.1.1.3。')
            self.assertEqual(tree.get(moved['1.1.1.2'])['note']['zh'], '铰链门见 1.1.1.1.2。')
            # redirects: the store, the read tools and the write tools follow the old ids
            self.assertEqual(store.resolve('1.1.1.1.2', store.read_moves(root), tree.__contains__), '1.1.1.8.1.2')
            self.assertTrue(srv.call('kx_get', {'id': '1.1.1.3'})[0].startswith('(1.1.1.3 has moved to 1.1.1.8.3)'))
            r = srv.submit({'parent': '1.1.1.1', 'children': self.kids('甲')})  # attached inside a moved subtree
            self.assertEqual(r['ids'], ['1.1.1.8.1.3'], r)
            # undo: the moved subtrees, with what was attached inside them, get their old ids back
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(kx.main(['undo', '--root', str(root), '--category', '1.1.1.8']), 0)
            undo = json.loads(buf.getvalue())
            self.assertNotIn('t', undo)
            self.assertEqual((undo['kind'], undo['moves']['1.1.1.8.1.3']), ('undo', '1.1.1.1.3'))
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            self.assertEqual(set(tree.nodes), set(before.nodes) | {'1.1.1.1.3'})
            self.assertEqual(self.texts(tree, before.nodes), self.texts(before, before.nodes))
            moves = store.read_moves(root)
            self.assertEqual(store.resolve('1.1.1.8.1.2', moves, tree.__contains__), '1.1.1.1.2')
            self.assertEqual(store.resolve('1.1.1.8.1.3', moves, tree.__contains__), '1.1.1.1.3')
            with self.assertRaisesRegex(ValueError, 'already undone'):
                kx.undo_regroup(root, '1.1.1.8')
            r = call(srv)  # the retired category id is not reused
            self.assertEqual(r['category'], '1.1.1.9', r)
            self.assertTrue(srv.submit({'parent': '1.1.1.9', 'children': self.kids('乙')})['ok'])
            with self.assertRaisesRegex(ValueError, 'now holds'):
                kx.undo_regroup(root, '1.1.1.9')

    def test_reviewed_regroup_with_concurrent_writers(self):
        import threading
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            _, root = self.reviewed_root(folder)
            make = lambda name: kx.Server(root, Path(folder) / 'kx.sqlite', Path(folder) / f'{name}.jsonl', name, 'x')
            texts = ['铰链门先看开启方向' + '慢' * k + '。' for k in range(1, 9)]
            results, start = {'refine': [], 'submit': [], 'regroup': []}, threading.Barrier(3)

            def refine():
                srv = make('a')
                start.wait()
                for t in texts:  # always names the old id
                    results['refine'].append(srv.refine({'node': '1.1.1.1.2', 'example': T('拉开挨着椅子的抽屉'), 'statement': T(t)}))

            def submit():
                srv = make('b')
                start.wait()
                for t in ('甲', '乙', '中装'):
                    results['submit'].append(srv.submit({'parent': '1.1.1.1', 'children': self.kids(t)}))

            def regroup():
                srv = make('c')
                start.wait()
                results['regroup'].append(srv.regroup({'parent': '1.1.1', 'category': self.CATEGORY,
                                                       'dimension': 'phase',
                                                       'members': ['1.1.1.1', '1.1.1.2', '1.1.1.3']}))
            threads = [threading.Thread(target=f) for f in (refine, submit, regroup)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertTrue(all(r['ok'] for rs in results.values() for r in rs), results)
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            self.assertEqual(tree.get('1.1.1.8.1.2')['statement']['zh'], texts[-1])
            self.assertEqual(len(tree.children('1.1.1.8.1')), 2 + 3)

    def test_submit_category_with_its_children_and_fixed_splits(self):
        config = session.load_config()
        pair = lambda *names: [{'kind': 'category', 'title': {'zh': n, 'en': n}, 'summary': {'zh': n + '的做法。', 'en': n},
                                'split': {'zh': '按滑轨安装方式', 'en': 'By slide mounting'}, 'children': self.kids(*k)}
                               for n, k in names]
        split = {'zh': '按结构', 'en': 'By structure'}
        with tmpdir() as folder:
            other = {'zh': '按阶段', 'en': 'By phase'}
            srv, root = self.server(folder, small_nodes() + [node('1.1.3'), node('1.1.4', split=other)],
                                    config=config)
            r = srv.submit({'parent': '1.1.4', 'split': split, 'children': self.kids('甲', '乙')})
            self.assertTrue(r['batch'][0].startswith('rationale:'), r)
            r = srv.submit({'parent': '1.1.3', 'split': split, 'children': pair(('甲类', ('侧装',)), ('乙类', ('甲', '乙')))})
            self.assertFalse(r['ok'])
            self.assertTrue(r['children'][0][0].startswith('child 1: single-child: '), r)
            kids = pair(('甲类', ('侧装', '底装')), ('乙类', ('甲', '乙')))
            kids[1].pop('split')
            self.assertIn('format: child 2 brings children; give its split', srv.submit(
                {'parent': '1.1.3', 'split': split, 'children': kids})['batch'])
            r = srv.submit({'parent': '1.1.3', 'split': split,
                            'children': pair(('甲类', ('侧装', '底装')), ('乙类', ('甲', '乙')))})
            self.assertTrue(r['batch'][0].startswith('rationale:'), r)
            self.assertNotIn('split', store.load(root).get('1.1.3'))  # no policy: an empty level 3 keeps no split
            from ars.agent_workflows_verified.flows.knowledge_growth.expand import ladder
            table = dict(ladder.DEFAULT, first_split=['T0'] * 5, attach=['T0'] * 5)
            (root / store.POLICY).write_text(json.dumps({'schema': store.POLICY_SCHEMA, 'ladder': table}))
            r = srv.submit({'parent': '1.1.3', 'split': split,
                            'children': pair(('甲类', ('侧装', '底装')), ('乙类', ('甲', '乙')))})
            self.assertEqual((r['ok'], r['review'], r['ids']), (True, False, ['1.1.3.1', '1.1.3.2', '1.1.3.1.1',
                                                                               '1.1.3.1.2', '1.1.3.2.1', '1.1.3.2.2']))
            tree = store.load(root)
            self.assertEqual(store.validate(tree), [])
            self.assertEqual(tree.get('1.1.3.1')['split']['en'], 'By slide mounting')
            line = store.read_changes(root)[-1]  # logged for undo
            self.assertEqual((line['kind'], line['target'], line['after']['1.1.3']['split'], len(line['after'])),
                             ('first_split', '1.1.3', split, 7))
            self.assertNotIn('split', line['before']['1.1.3'])
        with tmpdir() as folder:
            srv, root = self.server(folder, small_nodes() + [node('1.1.3')])
            r = srv.submit({'parent': '1.1.3', 'split': split,
                            'children': pair(('甲类', ('侧装', '底装')), ('乙类', ('甲', '乙')))})
            self.assertIn('evidence:', ' '.join(r['batch']))
            self.assertNotIn('1.1.3.1', store.load(root))

    def test_change_log_and_undo_every_kind(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            srv, root = self.regroup_root(folder, allow=['kx_flag'])
            start = store.load(root)
            same = lambda tree, ref: {i: kx._bare(n) for i, n in tree.nodes.items()} == \
                {i: kx._bare(n) for i, n in ref.nodes.items()}
            r = srv.submit({'parent': '1.1.1.1.2', 'split': {'zh': '按结构', 'en': 'By structure'},
                            'summary': {'zh': '甲乙两类规则。', 'en': 'Rules of kinds A and B.'},
                            'children': self.kids('甲', '乙')})
            attach = r['change']
            r2 = srv.refine({'node': '1.1.1.2.3', 'example': T('拉开挨着椅子的抽屉'), 'statement': T('从顶部压住箱体再慢慢拖动。')})
            edit = r2['change']
            flag = srv.flag({'node': '1.1.1.2.2', 'reason': 'Not handling.'})['change']
            regroup = srv.regroup({'parent': '1.1.1.2', 'category': self.CATEGORY, 'dimension': 'phase',
                                   'members': ['1.1.1.2.3', '1.1.1.2.4']})['change']
            kinds = [c['kind'] for c in store.read_changes(root)]
            self.assertEqual(kinds, ['first_split', 'edit_text', 'flag', 'regroup'])
            with self.assertRaisesRegex(ValueError, 'has changed since'):
                kx.undo_change(root, edit)  # the regroup moved 1.1.1.2.3 since
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(kx.main(['undo', '--root', str(root), '--change', regroup]), 0)
            self.assertEqual(json.loads(buf.getvalue())['undo_of'], regroup)
            self.assertNotIn('1.1.1.2.5', store.load(root))
            self.assertEqual(store.resolve('1.1.1.2.5.1', store.read_moves(root), store.load(root).__contains__),
                             '1.1.1.2.3')
            for c in (flag, edit, attach):  # newest first
                kx.undo_change(root, c)
            tree = store.load(root)
            self.assertTrue(same(tree, start))
            self.assertEqual(store.validate(tree), [])
            with self.assertRaisesRegex(ValueError, 'already undone'):
                kx.undo_change(root, attach)
            r = srv.submit({'parent': '1.1.1.2', 'children': self.kids('甲')})
            srv.submit({'parent': r['ids'][0], 'summary': {'zh': '甲类。', 'en': 'Kind A.'},
                        'split': {'zh': '按结构', 'en': 'By structure'}, 'children': self.kids('乙', '中装')})
            with self.assertRaisesRegex(ValueError, 'changed since|attached since'):
                kx.undo_change(root, r['change'])  # its leaf became a category with children
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                kx.main(['changes', '--root', str(root), '--last', '3'])
            rows = [json.loads(l) for l in buf.getvalue().splitlines()]
            self.assertEqual([x['kind'] for x in rows], ['undo', 'attach', 'first_split'])

    CARD2 = {'id': 'src2', 'title': 'Another paper', 'url': 'https://example.org/q', 'read_depth': 'sections',
             'sections': [{'locator': 'sec. 1', 'gist': 'what section 1 says'}]}
    WHY = 'The parent has no case for this kind of rule, and no deeper node can hold it without breaking its split.'

    def ladder_root(self, folder, ladder='default', **kw):
        """regroup_root with six cards (1.1.2, 1.1.1.1.2 and 1.1.1.2.2 cite src2, 1.1.1.2.1 cites src1; 1.1.1,
        1.1.1.1, 1.1.1.2 and 1.1.1.2.3 cite src3-src6) and the ladder in policy.json."""
        _, root = self.regroup_root(folder)
        ns = [{k: v for k, v in n.items() if not k.startswith('_')} for n in store.load(root).nodes.values()]
        one, two = [{'kind': 'paper', 'source': 'src1', 'locator': 'sec. 3'}],             [{'kind': 'paper', 'source': 'src2', 'locator': 'sec. 1'}]
        for n in ns:
            n['refs'] = {'1.1.2': two, '1.1.1.1.2': two, '1.1.1.2.2': two, '1.1.1.2.1': one}.get(n['id'], [])
            k = {'1.1.1': 3, '1.1.1.1': 4, '1.1.1.2': 5, '1.1.1.2.3': 6}.get(n['id'])
            if k:
                n['refs'] = [{'kind': 'paper', 'source': f'src{k}', 'locator': 'sec. 1'}]
        root = write_root(folder, ns)
        cards = [CARD, self.CARD2] + [dict(self.CARD2, id=f'src{k}') for k in range(3, 7)]
        (root / 'sources.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in cards), encoding='utf-8')
        (root / store.POLICY).write_text(json.dumps({'schema': store.POLICY_SCHEMA, 'ladder': ladder}),
                                         encoding='utf-8')
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        return kx.Server(root, Path(folder) / 'kx.sqlite', Path(folder) / 'log.jsonl', 's1', 'abc123', **kw), root

    def test_next_number_retires_ids_moved_away(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        tree = store.Tree(small_nodes(), [])
        self.assertEqual(kx._next_number(tree, '1.1.1.1', []), 3)
        self.assertEqual(kx._next_number(tree, '1.1.1.1', [{'moves': {'1.1.1.1.4': '1.1.1.2.2'}}]), 5)

    def test_facet_role_takes_moves_and_few_children(self):
        """A template facet (here declared at level 4 of branch 1) takes a move without a split, may keep one
        child, and shows as info instead of rot; the default config makes facets of branch 2 only."""
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import checks, kx
        self.assertEqual((checks.role('2.1.1.3'), checks.role('2.1.1'), checks.role('1.1.1.1')), ('facet', None, None))
        move = {'nodes': ['1.1.1.2.2', '1.1.1.2.3', '1.1.1.2.4'], 'to': '1.1.1.1',
                'rationale': 'these three leaves move the box, which the drawer facet does not cover'}
        with tmpdir() as folder:
            srv, root = self.ladder_root(folder)
            text, _ = srv.call('kx_move', move)
            self.assertIn('no split yet', text)
        config = dict(kx.load_config(), template_roles={'facet': {'branch': '1', 'level': 4}})
        with tmpdir() as folder:
            srv, root = self.ladder_root(folder, config=config)
            text, _ = srv.call('kx_move', move)
            self.assertNotIn('rejected', text, text)
            tree = store.load(root)
            self.assertEqual(tree.children('1.1.1.2'), ['1.1.1.2.1'])
            self.assertFalse([p for p in checks.invariants(tree, None, config).values() if '1.1.1.2 ' in p])
            self.assertIn('info: 1.1.1.2 is a facet (fixed by the template) with 1 children',
                          kx.report_rot(root, config)['info'])

    def test_preserve_live_text_and_redirect(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        tree = small_tree()
        nodes = dict(tree.nodes)
        old = nodes.pop('1.1.1.1.1')
        with self.assertRaisesRegex(ValueError, 'node or redirect lost'):
            kx.check_preserved(tree, nodes, {})
        nodes['1.1.1.1.9'] = dict(old, statement=T('另一条规则。'))
        moves = {old['id']: '1.1.1.1.9'}
        with self.assertRaisesRegex(ValueError, 'text lost'):
            kx.check_preserved(tree, nodes, moves)
        kx.retain_text(old, nodes['1.1.1.1.9'])
        kx.check_preserved(tree, nodes, moves)

    def test_ladder_table_floor_and_tiers(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx, ladder
        table = ladder.from_policy({})
        self.assertEqual(table, ladder.DEFAULT)
        low = dict(table, attach=['T3'] * 5)
        self.assertEqual(ladder.from_policy({'ladder': low}), low)
        with self.assertRaises(ladder.LadderError):
            ladder.from_policy({'ladder': {'attach': ['T5'] * 5}})
        tier = lambda *a: ladder.tier(table, *a)
        self.assertEqual([tier('attach', d) for d in (1, 2, 3, 4, 5, 9)], ['T5', 'T5', 'T3', 'T1', 'T0', 'T0'])
        self.assertIsNone(tier('regroup', 1))
        self.assertEqual((tier('edit_text', 6), tier('change_split', 3), tier('regroup', 4)), ('T0', 'T4', 'T2'))
        self.assertEqual(ladder.highest(['T1', 'T3', 'T0']), 'T3')
        self.assertEqual(kx._common(['1.1.2', '1.1.1.3']), '1.1')
        self.assertEqual(kx._common(['1', '2.1']), '')

    def test_ladder_gates_writes_and_queues(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx, proposals
        cat = lambda *kids: {'kind': 'category', 'title': {'zh': '新类', 'en': 'New kind'},
                             'summary': {'zh': '一类新规则。', 'en': 'A new kind of rules.'},
                             'split': {'zh': '按阶段', 'en': 'By phase'}, 'children': self.kids(*kids)}
        with tmpdir() as folder:
            srv, root = self.ladder_root(folder, source='src1', locator='sec. 3')
            names = {t['name'] for t in srv.answer({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})['result']['tools']}
            self.assertLessEqual({'kx_resplit', 'kx_move'}, names)
            # deep: written at once, the tier logged
            r = srv.submit({'parent': '1.1.1.2', 'dimension': 'phase', 'children': self.kids('中装')})
            self.assertTrue(r['ok'] and r['ids'] and not r['queued'], r)
            self.assertEqual(store.read_changes(root)[-1]['tier'], 'T0')
            # a new level-4 category: a rationale, nothing more
            r = srv.submit({'parent': '1.1.1', 'dimension': 'structure', 'children': [cat('甲', '乙')]})
            self.assertFalse(r['ok'])
            self.assertTrue(any(b.startswith('rationale:') for b in r['batch']), r)
            r = srv.submit({'parent': '1.1.1', 'dimension': 'structure', 'children': [cat('甲', '乙')],
                            'rationale': self.WHY})
            self.assertTrue(r['ok'] and r['ids'], r)
            self.assertEqual(store.read_changes(root)[-1]['tier'], 'T1')
            # a new level-3 node: two records from two sources, then queued for a judge, nothing written
            three = {'kind': 'category', 'title': {'zh': '第三类', 'en': 'Third kind'},
                     'summary': {'zh': '另一类物体。', 'en': 'Another kind of object.'}}
            r = srv.submit({'parent': '1.1', 'dimension': 'structure', 'children': [three], 'rationale': self.WHY})
            self.assertFalse(r['ok'])
            self.assertTrue(any('at least 2 cited records from 2 distinct sources; it has 1 from 1' in b
                                for b in r['batch']), r)
            r = srv.submit({'parent': '1.1', 'dimension': 'structure', 'children': [three], 'rationale': self.WHY,
                            'evidence': ['2']})
            self.assertTrue(any(b.startswith('evidence: 2 is not a node under 1.1') for b in r['batch']), r)
            before = store.load(root)
            r = srv.submit({'parent': '1.1', 'dimension': 'structure', 'children': [three], 'rationale': self.WHY,
                            'evidence': ['1.1.2']})
            self.assertTrue(r['ok'] and r['queued'] and not r['ids'], r)
            self.assertEqual(set(store.load(root).nodes), set(before.nodes))
            p = proposals.read(root, r['queued'])
            self.assertEqual((p['status'], p['tier'], p['tool'], p['evidence'], p['sources']),
                             ('queued', 'T3', 'kx_submit', ['1.1.2'], 2))
            self.assertIn('1.1.3', p['after'])
            self.assertIn('queued as proposal', kx._submit_text({}, r, srv))
            # levels 1-2: three judges after much more evidence
            r = srv.submit({'parent': '1', 'dimension': 'structure', 'children': [three], 'rationale': self.WHY,
                            'evidence': ['1.1.2']})
            self.assertTrue(any('at least 6 cited records from 4' in b for b in r['batch']), r)
            # a deep edit: written at once at its depth's tier
            r = srv.refine({'node': '1.1.1.1.1', 'example': T('拉开挨着椅子的抽屉'), 'statement': T('先看清门轴位置再拉。')})
            self.assertTrue(r['ok'] and not r.get('queued'), r)
            line = store.read_changes(root)[-1]
            self.assertEqual((line['kind'], line['tier']), ('edit_text', 'T0'))
            self.assertEqual({p['id'] for p in proposals.listing(root, ('queued',))}, {p['id']})

    def test_resplit_and_move(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        split = {'zh': '按接触方式', 'en': 'By contact'}
        group = lambda zh, *members, **kw: dict({'title': {'zh': zh, 'en': zh}, 'summary': {'zh': zh + '的做法。',
                                                 'en': 'Ways of ' + zh + '.'}, 'members': list(members)}, **kw)
        with tmpdir() as folder:  # no ladder: neither tool is offered or writes
            srv, root = self.regroup_root(folder)
            names = {t['name'] for t in srv.answer({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})['result']['tools']}
            self.assertTrue({'kx_resplit', 'kx_move'} <= names)
            r = srv.resplit({'node': '1.1.1.2', 'split': split, 'dimension': 'phase', 'stay': ['1.1.1.2.1']})
            self.assertFalse(r['ok'], r)
        with tmpdir() as folder:
            srv, root = self.ladder_root(folder)
            args = {'node': '1.1.1.2', 'split': split, 'dimension': 'phase', 'rationale': self.WHY,
                    'evidence': ['1.1.1.2.1']}
            r = srv.resplit(dict(args, groups=[group('推压', '1.1.1.2.2', '1.1.1.2.3')], stay=['1.1.1.2.1']))
            self.assertTrue(any(p.startswith('structure:') and "missing ['1.1.1.2.4']" in p for p in r['problems']), r)
            self.assertTrue(any(p.startswith('format: group 1 takes children; give its split') for p in r['problems']))
            r = srv.resplit(dict(args, groups=[group('抬起', '1.1.1.2.4')], stay=['1.1.1.2.1', '1.1.1.2.2',
                                                                             '1.1.1.2.3']))
            self.assertTrue(any('group 1 takes one child' in p for p in r['problems']), r)
            ok = dict(args, groups=[group('推压', '1.1.1.2.2', '1.1.1.2.3', split={'zh': '按方向', 'en': 'By direction'})],
                      stay=['1.1.1.2.1', '1.1.1.2.4'])
            r = srv.resplit(ok)  # a level-4 split change: queued for a judge
            self.assertTrue(r['ok'] and r['queued'], r)
            srv.applying = r['queued']
            start = store.load(root)
            r = srv.resplit(ok)
            self.assertTrue(r['ok'] and not r['queued'], r)
            tree = store.load(root)
            self.assertEqual(r['categories'], ['1.1.1.2.5'])
            self.assertEqual(tree.get('1.1.1.2')['split'], split)
            self.assertEqual(tree.children('1.1.1.2'), ['1.1.1.2.1', '1.1.1.2.4', '1.1.1.2.5'])
            self.assertEqual(tree.children('1.1.1.2.5'), ['1.1.1.2.5.1', '1.1.1.2.5.2'])
            self.assertEqual(tree.get('1.1.1.2.5.2')['statement'], start.get('1.1.1.2.3')['statement'])
            self.assertEqual(store.resolve('1.1.1.2.3', store.read_moves(root), tree.__contains__), '1.1.1.2.5.2')
            self.assertEqual(store.validate(tree), [])
            change = store.read_changes(root)[-1]
            self.assertEqual((change['kind'], change['tier']), ('change_split', 'T3'))
            kx.undo_change(root, change['id'])
            back = store.load(root)
            self.assertEqual({i: kx._bare(n) for i, n in back.nodes.items()},
                             {i: kx._bare(n) for i, n in start.nodes.items()})
            srv.applying = None
            # move a leaf under another level-4 node: a rationale; the old parent keeps two or more children
            m = {'nodes': ['1.1.1.2.4'], 'to': '1.1.1.1', 'split': {'zh': '按结构', 'en': 'By structure'},
                 'dimension': 'structure'}
            r = srv.move(m)
            self.assertTrue(r['problems'][0].startswith('rationale:'), r)
            r = srv.move(dict(m, rationale=self.WHY))
            self.assertTrue(r['ok'], r)
            self.assertEqual(r['moves'], {'1.1.1.2.4': '1.1.1.1.3'})
            tree = store.load(root)
            self.assertEqual(tree.get('1.1.1.1.3')['statement'], start.get('1.1.1.2.4')['statement'])
            self.assertEqual(store.read_changes(root)[-1]['tier'], 'T1')
            self.assertEqual(store.validate(tree), [])
            r = srv.move({'nodes': ['1.1.1.2.2', '1.1.1.2.3'], 'to': '1.1.1.1', 'rationale': self.WHY})
            self.assertTrue(any(p.startswith('single-child: moving would leave 1.1.1.2') for p in r['problems']), r)
            kx.undo_change(root, store.read_changes(root)[-1]['id'])
            self.assertIn('1.1.1.2.4', store.load(root))
            r = srv.move(dict(m, rationale=self.WHY))  # the undone move's id stays retired
            self.assertEqual(r['moves'], {'1.1.1.2.4': '1.1.1.1.4'})

    def test_judges_apply_through_top_tier(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx, proposals
        three = lambda zh, en: {'kind': 'category', 'title': {'zh': zh, 'en': en},
                                'summary': {'zh': zh + '的物体。', 'en': 'Objects of the ' + en + '.'}}
        ok = {'verdict': 'accept', 'rot_risk': 0, 'exclusive': {'1.1.3': True}, 'reason': 'Clear case.', 'model': 'm',
              'credits': 0.1}

        def judge(root, pid, **entry):
            buf = io.StringIO()
            with mock.patch('sys.stdin', io.StringIO(json.dumps(dict(ok, **entry)))), contextlib.redirect_stdout(buf):
                self.assertEqual(kx.main(['judge', '--root', str(root), '--proposal', pid]), 0)
            return json.loads(buf.getvalue())

        with tmpdir() as folder:
            srv, root = self.ladder_root(folder, source='src1', locator='sec. 3')
            ask = lambda zh, en: srv.submit({'parent': '1.1', 'dimension': 'structure', 'children': [three(zh, en)],
                                             'rationale': self.WHY, 'evidence': ['1.1.2']})['queued']
            # one judge accepts a level-3 attach: applied on the current tree, logged with the proposal
            pid = ask('第三类', 'third kind')
            with self.assertRaisesRegex(ValueError, 'never the proposer'):
                kx.record_judge(root, pid, dict(ok, session='s1'))
            with self.assertRaisesRegex(ValueError, 'only a proposal its judges accepted'):
                kx.apply_proposal(root, pid, by='judges')
            p = judge(root, pid, session='j0001')
            self.assertEqual(p['status'], 'applied')
            self.assertIn('1.1.3', store.load(root))
            self.assertEqual(store.read_changes(root)[-1]['proposal'], pid)
            self.assertEqual([h['status'] for h in p['history']], ['queued', 'judged', 'applied'])
            # a rejection, and a proposal whose node changed under it (stale)
            self.assertEqual(judge(root, ask('第四类', 'fourth kind'), session='j0002', verdict='reject')['status'],
                             'rejected')
            edit = srv.refine({'node': '1.1.1', 'summary': {'zh': '门与抽屉的结构。', 'en': 'Structures of doors and drawers.'},
                               'rationale': self.WHY, 'evidence': ['1.1.1.1.2', '1.1.1.2.1']})['queued']
            self.assertTrue(srv.refine({'node': '1.1.1', 'gist': 'Check clearance before pulling.'})['cited'])
            p = judge(root, edit, session='j0003')
            self.assertEqual(p['status'], 'stale')
            self.assertIn('stale: 1.1.1 changed', p['history'][-1]['problems'][0])
            # Top-level changes require three unanimous judges.
            why = {'node': '1', 'summary': {'zh': '物体与环境的结构。', 'en': 'The structure of objects and scenes.'},
                   'rationale': self.WHY, 'evidence': ['1.1.2', '1.1.1', '1.1.1.1', '1.1.1.2', '1.1.1.2.3']}
            r = srv.refine(why)
            tu = r['queued']
            self.assertEqual(proposals.read(root, tu)['tier'], 'T5')
            for k in (4, 5):
                self.assertEqual(judge(root, tu, session=f'j000{k}')['status'], 'queued')
            self.assertEqual(judge(root, tu, session='j0006')['status'], 'applied')
            with self.assertRaisesRegex(ValueError, 'not queued'):
                kx.record_judge(root, tu, dict(ok, session='j0007'))
            self.assertEqual(store.load(root).get('1')['summary'], why['summary'])
            # no MCP tool applies or approves anything
            names = {t['name'] for t in srv.answer({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})['result']['tools']}
            self.assertFalse({n for n in names if 'apply' in n or 'approve' in n or 'judge' in n})
            from ars.agent_workflows_verified.knowledge import view
            v = view.proposals_view(root)
            self.assertEqual(v['counts'], {'applied': 2, 'rejected': 1, 'stale': 1})
            self.assertEqual(v['open'], [])
            self.assertNotIn('approve', view.PAGE_HTML.split('id="ladder"')[1][:200])

    def test_judge_pass_parts(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import ladder, proposals
        from ars.agent_workflows_verified.flows.knowledge_growth.text import common, passes
        b = common.Budget(10, seed=[3])
        self.assertEqual([b.start() for _ in range(4)], [True, True, True, False])  # 3 x 3 fits, a fourth would not
        b.finish(3)
        self.assertFalse(b.start())  # 3 spent + 3 in flight would pass the cap
        b.finish(3), b.finish(3)
        self.assertEqual((b.spent, b.start()), (9.0, False))
        self.assertTrue(common.Budget(None).start())
        skew = common.Budget(10, seed=[1] * 8 + [4, 4])  # median 1, p90 4: an expensive session is planned for
        self.assertEqual([skew.start() for _ in range(3)], [True, True, False])
        self.assertEqual((common.p90([]), common.p90([2]), round(common.p90(list(range(1, 11))), 6)), (0.0, 2.0, 9.1))
        self.assertEqual(passes.parse_verdict('ok {"x": 1} then {"verdict": "accept", "rot_risk": 1, '
                                              '"exclusive": {"1.2": true}, "reason": "fine"}'),
                         {'verdict': 'accept', 'rot_risk': 1, 'exclusive': {'1.2': True}, 'reason': 'fine'})
        self.assertIsNone(passes.parse_verdict('{"verdict": "maybe", "rot_risk": 0}'))
        decide = lambda tier, *js: proposals.decide({'tier': tier, 'judges': list(js)})
        acc = lambda rot, **kw: dict({'verdict': 'accept', 'rot_risk': rot}, **kw)
        self.assertEqual(decide('T3', acc(1)), 'judged')
        self.assertEqual(decide('T3', acc(2)), 'rejected')
        self.assertEqual(decide('T4', acc(0)), 'queued')
        self.assertEqual(decide('T4', acc(0), acc(0, exclusive={'1.1': False})), 'rejected')
        self.assertEqual(decide('T5', acc(0), acc(0), acc(1)), 'rejected')  # levels 1-2: rot risk 0, all three
        self.assertEqual(decide('T5', acc(0), acc(0), acc(0)), 'judged')
        self.assertEqual(ladder.BURDEN['T5'].judges, 3)
        p = {'tool': 'kx_resplit', 'tier': 'T4', 'rationale': 'Why it is needed.', 'parts': [
            {'kind': 'change_split', 'depth': 3, 'node': '1.1.1'}], 'args': {
            'node': '1.1.1', 'split': {'en': 'By contact'}, 'groups': [{'title': {'en': 'Pushing'}, 'members': ['1.1.1.2']}],
            'stay': ['1.1.1.1']}, 'before': {'1.1.1': node('1.1.1')}, 'after': {'1.1.1': node('1.1.1')},
            'records': [['paper', 'src1', 'sec. 3']], 'sources': 1, 'evidence': [], 'gists': [
            {'node': '1.1.1', 'record': ['paper', 'src1', 'sec. 3'], 'gist': 'What it says.'}]}
        text = proposals.brief(p)
        for part in ('change split at level 3 (1.1.1)', 'Why it is needed.', "members ['1.1.1.2']",
                     'stays as its own value: 1.1.1.1', 'src1 sec. 3: What it says.'):
            self.assertIn(part, text)
        self.assertNotIn('T4', text)
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import session
        prompt = passes.judge_prompt(p, 0, 2)
        self.assertIn('"rot_risk"', prompt)
        self.assertIn(ladder.describe('T4'), prompt)  # the burden of the proposal's own tier

    def test_rot_invariants(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        leaf = lambda i, zh: node(i, 'leaf', statement=T(zh))
        config = dict(session.load_config(), limits={'max_children': 3})
        tree = store.Tree([node('1'), node('1.1', split={'zh': '按阶段', 'en': 'By phase'}), node('1.2'), node('1.3'),
                           leaf('1.1.1', '先看清门轴位置再拉门。'), leaf('1.1.2', '先看清门轴的位置再拉门。'),
                           leaf('1.2.1', '推之前先找支点。'), leaf('1.3.1', '拿起前先看重心。'),
                           leaf('1.3.2', '放下时先找平面。'), leaf('1.3.3', '倒水时先看液面。'),
                           leaf('1.3.4', '拧盖时先找螺纹。')])
        found = checks.invariants(tree, None, config)
        self.assertEqual(sorted(k[0] for k in found), ['duplicate', 'fanout', 'single_child', 'split', 'split'])
        self.assertTrue(all(m.startswith('rot: ') for m in found.values()))
        self.assertIn('rot: 1.2 is a category with one child (1.2.1)', found[('single_child', '1.2')])
        self.assertEqual(set(checks.invariants(tree, {'1.2'}, config)), {('single_child', '1.2')})
        # a change is refused only for the rot it adds on the nodes it touches; old rot there is reported only
        self.assertEqual(kx._new_rot(tree, {'1.3.4': tree.get('1.3.4')}, {'1.3.4': None}, config), [])
        self.assertEqual(kx._new_rot(tree, {'1.2.2': None}, {'1.2.2': leaf('1.2.2', '拉之前先找把手。')}, config), [])
        self.assertEqual(kx._new_rot(tree, {'1.1': tree.get('1.1')}, {'1.1': node('1.1')}, config),
                         ['rot: 1.1 has 2 children but no split: name the one dimension they differ by'])
        new = kx._new_rot(tree, {'1.2.2': None, '1.2.3': None},
                          {'1.2.2': leaf('1.2.2', '拉之前先找把手。'), '1.2.3': leaf('1.2.3', '拉之前先找好把手。')},
                          config)
        self.assertEqual(len(new), 1)
        self.assertIn('rot: 1.2.2 and 1.2.3 under 1.2 are near-duplicates', new[0])
        # a renumbered pair is the same duplicate, not a new one
        moved = {'1.1.1': None, '1.1.2': None, '1.2.2': dict(tree.get('1.1.1'), id='1.2.2', parent='1.2'),
                 '1.2.3': dict(tree.get('1.1.2'), id='1.2.3', parent='1.2')}
        self.assertEqual([m for m in kx._new_rot(tree, {i: tree.nodes.get(i) for i in moved}, moved, config)
                          if 'near-duplicates' in m], [])
        with tmpdir() as folder:  # the gate refuses a write that adds rot, before anything is written or queued
            srv, root = self.ladder_root(folder)
            start = store.load(root)
            real = checks.invariants
            fake = lambda t, ids, c: {**real(t, ids, c), **({('fanout', '1.1.1.2'): 'rot: test'} if
                                                         '1.1.1.2.5' in t else {})}
            with mock.patch.object(checks, 'invariants', fake):
                r = srv.submit({'parent': '1.1.1.2', 'dimension': 'phase', 'children': self.kids('中装')})
            self.assertFalse(r['ok'], r)
            self.assertIn('rot: test', r['batch'])
            self.assertEqual(set(store.load(root).nodes), set(start.nodes))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(kx.main(['invariants', '--root', str(root)]), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report, json.loads(json.dumps(kx.report_rot(root))))
            self.assertEqual(sum(report['counts'].values()), len(report['problems']))

    def test_lock_serialises_writers(self):
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        with tmpdir() as folder:
            path = Path(folder) / kx.LOCK_FILE
            with kx._Lock(path):
                with self.assertRaises(OSError):
                    with kx._Lock(path, wait_s=0.2):
                        pass
            with kx._Lock(path, wait_s=0.2):  # released on exit, the file stays
                self.assertTrue(path.exists())


class ReleaseTest(unittest.TestCase):
    def test_release_copies_a_valid_tree_once_and_refuses_lost_nodes(self):
        with tmpdir() as d:
            nodes = small_nodes()
            nodes[-1]['example'] = T('倒豆子时在罐口留空')
            live = write_root(Path(d) / 'live', nodes)
            (live / store.CHANGES).write_text(json.dumps({'id': 'c1', 't': 'T1', 'kind': 'attach'}) + '\n',
                                              encoding='utf-8')
            (live / store.MOVES).write_text(json.dumps({'t': 'T1', 'moves': {'9': '1'}}) + '\n')
            to = Path(d) / 'repo'
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(['knowledge', 'release', '--from', str(live), '--to', str(to)]), 0)
            note = json.loads(out.getvalue())
            self.assertEqual((note['nodes'], note['added'], note['changes_since']), (11, 11, {'attach': 1}))
            self.assertEqual(store.validate(store.load(to)), [])
            self.assertEqual(store.load(to).get(nodes[-1]['id'])['example'], nodes[-1]['example'])
            self.assertFalse((to / store.CHANGES).exists())
            self.assertEqual(store.read_moves(to), [{'moves': {'9': '1'}}])
            first = {p.relative_to(to): p.read_bytes() for p in to.rglob('*') if p.is_file()}
            from ars.agent_workflows_verified.knowledge import release
            again = release.release(live, to)
            self.assertEqual((again['added'], again['previous'], again['changes_since']), (0, 'c1', {}))
            self.assertEqual(release.release(live, to), again)  # same inputs, same bytes
            self.assertEqual({p.relative_to(to): p.read_bytes() for p in to.rglob('*') if p.is_file()}.keys(), first.keys())
            store.write_tree(live, small_nodes()[:-1])
            with self.assertRaisesRegex(ValueError, '1 nodes .* 1.1.2.1.1'):
                release.release(live, to)


    def test_lost_keeps_repository_translations_and_old_dangling_moves(self):
        from ars.agent_workflows_verified.knowledge import release
        live_nodes = small_nodes()
        leaf = live_nodes[-1]  # the live tree rewrote it in English; the snapshot's English was a repository translation
        leaf['prior_text'] = [{'id': leaf['id'], 'statement': leaf['statement']['zh']}]
        leaf['statement'] = {'en': 'rewritten leaf'}
        old, live = store.Tree(small_nodes()), store.Tree(live_nodes)
        old.moved = frozenset({'1.9'})
        dangling = [{'moves': {'1.9': '1.9.1'}}]  # led nowhere in the old snapshot already
        self.assertEqual(release.lost(old, live, dangling, [], dangling), [])
        self.assertEqual(release.lost(old, live, [], [], [{'moves': {'1.9': '1.1'}}]), ['1.9'])
        del leaf['prior_text']
        self.assertEqual(release.lost(old, live, dangling, [], dangling), ['1.1.2.1.1'])

class StructureTest(unittest.TestCase):
    """The reviewed levels 1-3: six scope branches; every state-change class carries the same five facets."""

    def test_branches_and_effect_facets(self):
        tree = store.load()
        self.assertEqual(tree.children(''), ['1', '2', '3', '4', '5', '6'])
        effects = [i for i in tree.nodes if i.startswith('2.') and store.depth(i) == 3]
        self.assertTrue(effects)
        facets = None
        for effect in effects:
            rows = [(tree.get(c)['title']['zh'], tree.get(c)['kind']) for c in tree.children(effect)]
            facets = facets or rows
            self.assertEqual(rows, facets, effect)
            self.assertTrue(tree.get(effect).get('aliases'), effect)
        self.assertEqual([kind for _, kind in facets], ['category', 'choice', 'category', 'category', 'category'])

    def test_draft_provenance_is_unique(self):
        tree = store.load()
        drafts = [n['draft_id'] for n in tree.nodes.values() if 'draft_id' in n]
        drafts += [item['draft_id'] for item in store.load_unplaced()]
        self.assertEqual(len(drafts), len(set(drafts)))



class CapabilityTest(unittest.TestCase):
    def test_facts_and_profiles(self):
        from ars.agent_workflows_verified.knowledge import capability
        self.assertEqual(capability.facts({'touch': ['tactile_array', 'wrist_ft'], 'arms': 'one'}),
                         {'touch': {'tactile_array', 'wrist_ft'}, 'arms': {'one'}})
        for bad in ({'arms': ['one', 'two_plus']}, {'touch': ['soft']}):
            with self.assertRaises(ValueError):
                capability.facts(bad)
        self.assertEqual(capability.body_facts('human')['contacts'], {'independent_fingers'})
        with tmpdir() as folder:
            (Path(folder) / 'demo').mkdir()
            (Path(folder) / 'demo' / 'part.json').write_text(json.dumps({
                'roles': ['arm', 'gripper'], 'tags': {'ars:gripper.type': 'parallel.two_finger',
                                                      'ars:morphology': 'bimanual-2x6r'},
                'properties': {'actuation': {'value': ['position_servo']}, 'payload_kg': {'value': 1.5}}}))
            self.assertEqual(capability.body_facts('demo', {'mass_kg': 1.0}, packs=folder),
                             {'contacts': {'two_opposed'}, 'adhesion': {'none'}, 'arms': {'two_plus'},
                              'mobility': {'fixed_base'}, 'compliance': {'rigid'}, 'force': {'marginal'}})

    def test_tags_and_evidence_checked_applied_backfilled(self):
        from ars.agent_workflows_verified.knowledge import capability
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        nodes = small_nodes()
        nodes[4] = dict(nodes[4], tags={'contacts': ['five_fingers']})
        self.assertTrue([p for p in store.validate(store.Tree(nodes, {})) if 'tag contacts' in p])
        self.assertTrue(capability.evidence_problem({'evidence': 'sim_verified'}))
        self.assertEqual(capability.evidence_problem({'evidence': 'sim_verified', 'embodiment': 'franka-panda'}), '')
        self.assertEqual(store.ref_problems({'kind': 'video', 'dataset': 'd', 'segment': 's',
                                             'evidence': 'human_video'}, {}), '')
        nodes = small_nodes()
        nodes[7] = dict(nodes[7], refs=[{'kind': 'paper', 'source': CARD['id'],
                                         'locator': CARD['sections'][0]['locator']},
                                        {'kind': 'paper', 'source': 'vid-x',
                                         'locator': CARD['sections'][0]['locator']}])
        with tmpdir() as folder:
            root = write_root(folder, nodes)
            (root / 'sources.jsonl').write_text(json.dumps(CARD) + '\n' + json.dumps(
                dict(CARD, id='vid-x', window_s=[0, 1])) + '\n', encoding='utf-8')
            r = kx.tag_apply(root, [{'id': '1.1.1.2.1', 'tags': {'contacts': ['three_plus', 'two_opposed']}},
                                    {'id': '1.1.1', 'tags': {'arms': ['one']}},
                                    {'id': '1.1.2.1.1', 'tags': {'arms': ['three']}}], session='t1')
            self.assertEqual((r['applied'], [x['id'] for x in r['refused']]), (1, ['1.1.1', '1.1.2.1.1']))
            self.assertEqual(store.load(root).get('1.1.1.2.1')['tags'], {'contacts': ['two_opposed', 'three_plus']})
            b = kx.backfill_evidence(root)
            self.assertEqual([x['evidence'] for x in store.load(root).get('1.1.1.2.1')['refs']],
                             ['literature', 'human_video'])
            self.assertEqual(store.validate(store.load(root)), [])
            kx.undo_change(root, b['change'])
            kx.undo_change(root, r['change'])
            self.assertEqual(store.load(root).get('1.1.1.2.1')['tags'], {})


class EnglishViewTest(unittest.TestCase):
    """Agents read the trees in English only (store.english_view, `ars knowledge --english`); people reviewing the
    tree (`ars knowledge` without the flag, `ars knowledge view`) keep both languages."""

    def nodes(self):
        nodes = small_nodes()
        nodes[0]['aliases'] = ['抽屉', 'drawer']
        leaf = nodes[4]
        leaf.update(example=T('给抽屉装滑轨'), note=T('只管宽度'),
                    prior_text=[dict(id=leaf['id'], title=leaf['title'], statement=T('旧的说法'))],
                    refs=[dict(kind='trial', run='trial', record='notes', locator='第三节', at='第二段')])
        return nodes

    def test_english_view(self):
        tree = store.Tree(self.nodes(), {})
        for n in tree.nodes.values():
            view = store.english_view(n)
            self.assertIsNone(store.CJK.search(json.dumps(view, ensure_ascii=False)), view)
        leaf = store.english_view(tree.get('1.1.1.1.1'))
        self.assertEqual((leaf['title'], leaf['statement'], leaf['example']),
                         ('title 1.1.1.1.1', en_twin('陈述 statement 1.1.1.1.1'), en_twin('给抽屉装滑轨')))
        self.assertNotIn('prior_text', leaf)
        self.assertEqual(leaf['refs'], [dict(kind='trial', run='trial', record='notes')])
        self.assertEqual(store.english_view(tree.get('1'))['aliases'], ['drawer'])
        self.assertEqual(store.english_view({'statement': {'en': 'only English'}})['statement'], 'only English')

    def test_cli_english_and_review_views(self):
        with tmpdir() as folder:
            root = write_root(folder, self.nodes())
            index = str(Path(folder) / 'index.sqlite')

            def run(*args, english=True):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                    code = cli.main(['knowledge', *(['--english'] if english else []), '--root', str(root),
                                     '--index', index, *args])
                self.assertEqual(code, 0, args)
                return buf.getvalue()
            calls = [('search', '标题'), ('search', 'title', '--kind', 'leaf'), ('browse', ''), ('browse', '1.1.1.1'),
                     ('get', '1.1.1.1.1'), ('--json', 'get', '1.1.1.1.1'), ('path', '1.1.1.1.1'),
                     ('siblings', '1.1.1.1.1'), ('applicable', '--tag', 'robot=arm'),
                     ('sample', '--count', '5', '--seed', '3'), ('sample', '--kind', 'leaf', '--count', '5', '--seed', '1')]
            for args in calls:
                out = run(*args)
                self.assertTrue(out.strip(), args)
                self.assertIsNone(store.CJK.search(out), (args, out))
            self.assertEqual(json.loads(run('--json', 'get', '1.1.1.1.1'))['statement'],
                             en_twin('陈述 statement 1.1.1.1.1'))
            for args in (('browse', '1.1.1.1'), ('get', '1.1.1.1.1'), ('search', '标题')):
                self.assertIsNone(store.CJK.search(run(*args, english=False)), args)
            self.assertEqual(json.loads(run('--json', 'get', '1.1.1.1.1', english=False))['note'], T('只管宽度'))

    def test_repository_trees_read_in_english(self):
        """Every node of both repository trees, as the agents get it, holds no Chinese text (binds point into the
        repository by path; a doc anchor names its section heading, often Chinese)."""
        from ars.front.agent_terminal.tools import knowledge as knowledge_tools
        for root in (store.default_root(), knowledge_tools.capability_root()):
            tree = store.load(root)
            bad = [i for i, n in tree.nodes.items()
                   if store.CJK.search(json.dumps(dict(store.english_view(n), binds=None), ensure_ascii=False))]
            self.assertEqual(bad[:5], [], root)
            self.assertGreater(len(tree.nodes), 100, root)


if __name__ == '__main__':
    unittest.main()
