"""Capability tree (content/capabilities) and the shared tree core it uses with the knowledge tree: structure and
shard layout, kinds and text limits (short overviews, details in linked docs), every binding resolves (a removed
symbol, file, tool or doc section fails here), examples name existing leaves, the ars_capability_* tools are
build-tier reads, and search / fuzzy / browse / get / sample / usage / links / impact work on both trees."""
import asyncio
import dataclasses
import importlib
import json
import os
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified.blocks import measure
from ars.agent_workflows_verified.knowledge import index as ix
from ars.agent_workflows_verified.knowledge import cli, links, overview, relations, store, usage
from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / 'content' / 'capabilities'
KNOWLEDGE = ROOT / 'content' / 'knowledge'
EXAMPLES = ROOT / 'examples' / 'articulated' / 'special-objects'
KINDS = {'category': ('summary',), 'leaf': ('statement', 'binds'), 'testpoint': ('statement', 'tests')}
PARENTS = {'category': ('', 'category'), 'leaf': ('category',), 'testpoint': ('leaf', 'testpoint')}
# A node is a short overview; how-to detail lives in the doc its binds.docs point at (README "维护").
LIMITS = {('leaf', 'statement'): 300, ('testpoint', 'statement'): 220, ('category', 'statement'): 300,
          ('*', 'note'): 200, ('*', 'how_simulated'): 200, ('*', 'needs'): 160}
PER_LANGUAGE = {'title': 60, 'summary': 200, 'tests': 100}


def shards():
    return {p: store.read_shard(p) for p in sorted((TREE / 'tree').glob('*.jsonl'))}


def nodes():
    return [n for rows in shards().values() for n in rows]


def overview_size():
    return measure('content/capabilities overview', len(overview.block([('Tree', TREE)]).encode()), 2600, exclusive=True)


def node_sizes(n):
    for field in ('statement', 'note', 'how_simulated', 'needs'):
        if n.get(field):
            limit = LIMITS.get((n['kind'], field), LIMITS.get(('*', field)))
            yield measure(f"node {n['id']} {field}", len(n[field]), limit, unit='chars')
    for field, limit in PER_LANGUAGE.items():
        for lang, text in (n.get(field) or {}).items():
            yield measure(f"node {n['id']} {field}.{lang}", len(text), limit, unit='chars')


def doc_size(doc):
    from ars.base.contracts.agent import docs_index
    return measure(doc['name'], docs_index.serialized({'docs': [doc]}), docs_index.CALL_BYTES)


def symbol(spec):
    module, _, path = spec.partition(':')
    value = importlib.import_module(module)
    for part in path.split('.'):
        value = getattr(value, part)
    return value


class CapabilityTreeTest(unittest.TestCase):
    def test_structure_and_shards(self):
        tree = {}
        for path, rows in shards().items():
            self.assertEqual(rows, sorted(rows, key=lambda n: store.key(n['id'])), path.name)
            for n in rows:
                self.assertNotIn(n['id'], tree)
                self.assertEqual(path.stem, store.shard_of(n['id']), n['id'])
                tree[n['id']] = n
        for n in tree.values():
            with self.subTest(node=n['id']):
                self.assertTrue(set(store.FIELDS) <= set(n), set(store.FIELDS) - set(n))
                self.assertEqual(n['parent'], n['id'].rpartition('.')[0])  # '' at the top, as in every tree
                parent = tree[n['parent']]['kind'] if n['parent'] else ''
                self.assertIn(parent, PARENTS[n['kind']])
                for field in KINDS[n['kind']]:
                    self.assertTrue(n.get(field), field)
                self.assertEqual(set(n['title']), set(store.LANGS))
                if 'tests' in n:
                    self.assertEqual(set(n['tests']), set(store.LANGS))
                self.assertEqual(set(n['usage']), set(store.USAGE))
        self.assertTrue(any(n['kind'] == 'testpoint' for n in tree.values()))

    def test_text_is_a_short_overview(self):
        for n in nodes():
            with self.subTest(node=n['id']):
                sizes = {r['name']: r['size'] for r in node_sizes(n)}
                self.assertEqual(sizes[f"node {n['id']} title.en"], len(n['title']['en']))
                if n['kind'] == 'leaf':  # the details: an exact doc section
                    docs = n['binds'].get('docs', ())
                    self.assertTrue(docs and all('#' in d for d in docs), docs)

    def test_bindings_resolve(self):
        from ars.front.agent_terminal.tools.core import TOOLS
        tree = {n['id']: n for n in nodes()}
        self.assertEqual(links.problems(tree.values(), ROOT), [])
        for n in tree.values():
            binds = n.get('binds', {})
            for spec in binds.get('fields', ()):
                with self.subTest(node=n['id'], field=spec):
                    owner, _, name = spec.rpartition('.')
                    self.assertIn(name, {f.name for f in dataclasses.fields(symbol(owner))})
            for spec in binds.get('symbols', ()):
                with self.subTest(node=n['id'], symbol=spec):
                    symbol(spec)
            for name in binds.get('tools', ()):
                self.assertIn(name, TOOLS, n['id'])
        for listing in EXAMPLES.glob('*/capabilities.json'):
            with self.subTest(example=listing.parent.name):
                ids = json.loads(listing.read_text(encoding='utf-8'))['capabilities']
                self.assertTrue(ids and set(ids) <= {i for i, n in tree.items() if n['kind'] == 'leaf'}, ids)

    def test_doc_bindings_read_through_docs_read(self):
        # ars_capability_get tells the agent a leaf's binds.docs hold its tools' usage: each one must come back from
        # ars_docs_read (that section, in one call's budget); a path no node binds stays unknown.
        from ars.front.agent_terminal.session.common import ToolError
        from ars.front.agent_terminal.tools.docs import DocsTools
        from ars.base.contracts.agent import docs_index
        bound = sorted({d for n in nodes() for d in (n.get('binds') or {}).get('docs', ())})
        self.assertGreater(len(bound), 100)
        tools = DocsTools()
        with mock.patch.dict(os.environ):
            os.environ.pop('ARS_CATALOGUE_ROOT', None)
            os.environ.pop(docs_index.ENV, None)
            for spec in bound:
                with self.subTest(doc=spec):
                    (doc,) = asyncio.run(tools.ars_docs_read([spec]))['docs']
                    self.assertEqual(doc['name'], spec)
                    self.assertTrue(doc['text'].strip())
                    self.assertGreater(doc_size(doc)['size'], 0)
            with self.assertRaisesRegex(ToolError, 'unknown'):
                asyncio.run(tools.ars_docs_read(['README.md']))

    def test_missing_binding_is_reported(self):
        bad = [{'id': '1', 'binds': {'symbols': ['ars.world.physics.effects.common.wiping.stain_shapes:no_such_symbol'],
                                     'tests': ['tests/unit/no_such_test.py'],
                                     'docs': ['examples/cleaning/stain-shapes/README.md#no-such-section'],
                                     'tools': ['ars_no_such_tool']}}]
        self.assertEqual(len(links.problems(bad, ROOT)), 4)

    def test_node_roles(self):
        """`ars tree check` rule: a capability binds code (or its flag names the gap) and sits under a category; a
        test point sits under a capability or a test point and has only test points below it. Capabilities may
        have no test points."""
        self.assertEqual(store.kind_problems(nodes()), [])

        def node(i, kind, **extra):
            return {'id': i, 'parent': i.rpartition('.')[0], 'kind': kind, **extra}
        bad = [node('1', 'category'), node('1.1', 'leaf', binds={'docs': ['a.md#b']}),
               node('1.2', 'testpoint'), node('1.3', 'leaf', binds={'tools': ['t']}),
               node('1.3.1', 'testpoint'), node('1.3.1.1', 'leaf', binds={'symbols': ['m:f']}),
               node('1.4', 'leaf', flag='gap: no code yet')]
        found = store.kind_problems(bad)
        self.assertEqual(sorted(p.split(':')[0] for p in found), ['1.1', '1.2', '1.3.1.1', '1.3.1.1'], found)

    def test_tools_are_build_tier_reads(self):
        from ars.front.agent_terminal.backend.tags import TIERS
        from ars.front.agent_terminal.tools.core import CAPABILITY_TOOLS, KNOWLEDGE_TOOLS, KnowledgeTools, TOOLS
        self.assertIn('ars_capability_sample', CAPABILITY_TOOLS)
        self.assertIn('ars_knowledge_sample', KNOWLEDGE_TOOLS)
        for name in CAPABILITY_TOOLS:
            self.assertEqual((TOOLS[name].cls, TOOLS[name].write), ('capability-read', False))
        self.assertEqual([tier for tier, classes in TIERS.items() if 'capability-read' in classes], [1])
        tools = KnowledgeTools()
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {'ARS_CACHE_ROOT': cache,
                                                                                  'ARS_KNOWLEDGE_INDEX': str(Path(cache) / 'other.sqlite')}):
            os.environ.pop('ARS_CATALOGUE_ROOT', None)
            self.assertIn('2.2.2', asyncio.run(tools.ars_capability_search('weld'))['output'])
            self.assertIn('2.2.2', asyncio.run(tools.ars_capability_browse('2.2'))['output'])
            got = asyncio.run(tools.ars_capability_get('2.2.2'))  # the card (card.py): layers and links, no binds
            self.assertTrue('layers' in got and 'binds' not in got and 'maintainers' not in got, got)
            self.assertIn('maintainers', asyncio.run(tools.ars_capability_get('2.2.2', details=True)))
            drawn = [asyncio.run(tools.ars_capability_sample(under='3.1', kinds=['testpoint'], count=3, seed=4))
                     for _ in range(2)]
            self.assertEqual(drawn[0], drawn[1])
            self.assertIn('3.1.', json.dumps(drawn[0], ensure_ascii=False))
            self.assertFalse((Path(cache) / 'other.sqlite').exists())
            logs = list(Path(cache).rglob('*.usage.jsonl'))  # get counts retrieved, sample counts chosen
            self.assertEqual(len(logs), 1)
            counted = {row['counter'] for row in map(json.loads, logs[0].read_text(encoding='utf-8').splitlines())}
            self.assertEqual(counted, {'retrieved', 'chosen'})


    def test_error_records_schema_and_get(self):
        tree = {n['id']: n for n in nodes()}
        self.assertEqual(store.kind_problems(tree.values()), [])
        self.assertTrue(tree['1.1.5'].get('errors'))
        bad = [
            {'id': '9', 'parent': '', 'kind': 'category', 'title': {'zh': 'a', 'en': 'a'},
             'errors': [{'signature': 's', 'cause': 'c', 'fix': 'f'}]},
            {'id': '9.1', 'parent': '9', 'kind': 'leaf', 'title': {'zh': 'b', 'en': 'b'},
             'errors': [{'signature': 's', 'cause': ''}]},
        ]
        probs = '\n'.join(store.kind_problems(bad))
        self.assertIn('9: error records belong on a capability (leaf)', probs)
        self.assertIn('9.1: errors[0] needs non-empty string keys', probs)
        with tempfile.TemporaryDirectory() as cache:
            idx = ix.open_index(TREE, path=Path(cache) / 'cap.sqlite')
            try:
                got = store.english_view(ix.get(idx, '1.1.5'))
                self.assertTrue(any('AC-05' in e['signature'] for e in got.get('errors', ())))
                b11 = {r['id']: r for r in ix.browse(idx, '1.1')['rows']}
                self.assertEqual(b11['1.1.5'].get('errors'), 4)
                b115 = ix.browse(idx, '1.1.5')
                self.assertEqual(len(b115.get('errors', ())), 4)
                hits = {h['id']: h for h in ix.search(idx, 'AC-05', limit=5)[0]}
                self.assertEqual(hits['1.1.5'].get('errors'), 4)
            finally:
                idx.close()


class SharedTreeCoreTest(unittest.TestCase):
    """One implementation (index.py, links.py, usage.py) behind every tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def open(self, root):
        return ix.open_index(root, path=Path(self.tmp.name) / f'{root.name}.sqlite')

    def test_search_fuzzy_and_sample_on_both_trees(self):
        for root in (TREE, KNOWLEDGE):
            with self.subTest(tree=root.name), self.open(root) as idx:
                first = ix.browse(idx, '', limit=5)['rows'][0]
                hits, _ = ix.search(idx, first['title']['en'], limit=5)
                self.assertIn(first['id'], [h['id'] for h in hits])
                a, info = ix.sample(idx, count=4, seed=11, weight='balanced')
                self.assertEqual(a, ix.sample(idx, count=4, seed=11, weight='balanced')[0])
                self.assertEqual((len(a), info['seed']), (4, 11))
                leaves, _ = ix.sample(idx, count=3, kinds=['leaf'], seed=2, weight='fresh')
                self.assertTrue(leaves and all(h['kind'] == 'leaf' for h in leaves))
        with self.open(TREE) as idx:
            hits, info = ix.search(idx, 'clth')  # a typo with no shared trigram
            self.assertTrue(info['typos'])
            self.assertTrue(any(h['id'].startswith('3.') for h in hits))
            for words in ('lidar', 'laser scanner', 'point cloud'):  # LiDAR binding and scans are found like cameras
                hits, _ = ix.search(idx, words, limit=5)
                self.assertTrue({'4.2.4', '6.13'} & {h['id'] for h in hits}, (words, hits))
            under, _ = ix.sample(idx, count=50, under='3.1', kinds=['testpoint'], seed=1)
            self.assertTrue(under and all(h['id'].startswith('3.1.') for h in under))

    def test_sample_skips_nodes_that_need_a_missing_coupling(self):
        """A node whose `needs` names a missing framework piece (a coupling, a goal kind) is never drawn, nor is
        anything below it, until the piece lands and the field goes; `ars tree check` rejects an empty `needs`."""
        needing = {n['id'] for n in nodes() if n.get('needs')}
        self.assertFalse({'1.1.6.3', '1.1.6.5'} & needing)  # look->friction landed: surface materials (3.1.6)
        with self.open(TREE) as idx:
            for under in ('1.1.6',):
                drawn, _ = ix.sample(idx, count=50, under=under, kinds=['testpoint'], seed=3)
                self.assertTrue(drawn)
                self.assertFalse({h['id'] for h in drawn} & needing, under)
        root = Path(self.tmp.name) / 'needs'
        rows = [dict(id=i, parent=i.rpartition('.')[0], kind=k, title={'zh': i, 'en': i}, tags={}, refs=[], owner='ars',
                     usage={u: 0 for u in store.USAGE}, **f)
                for i, k, f in (('1', 'category', {'summary': {'zh': 's', 'en': 's'}}),
                                ('1.1', 'leaf', {'statement': 's', 'binds': {'tools': ['ars_state']}}),
                                ('1.1.1', 'testpoint', {'statement': 't', 'needs': 'a coupling'}),
                                ('1.1.1.1', 'testpoint', {'statement': 't'}), ('1.1.2', 'testpoint', {'statement': 't'}))]
        store.write_tree(root, rows)
        with ix.open_index(root, path=Path(self.tmp.name) / 'needs.sqlite') as idx:
            drawn, _ = ix.sample(idx, count=5, under='1.1', seed=1)
            self.assertEqual([h['id'] for h in drawn], ['1.1.2'])
        self.assertIn('1.1.1: needs, when present, names the missing framework piece (the sampler skips the node)',
                      store.kind_problems(rows[:2] + [dict(rows[2], needs=' ')]))

    def test_usage_log_and_fold(self):
        path = Path(self.tmp.name) / 'u.sqlite'
        usage.record(path, 'get', 'retrieved', ['3.1'])
        usage.record(path, 'sample', 'chosen', ['3.1', '3.1.4.1'])
        found, _ = usage.counts(path)
        self.assertEqual(found[('3.1', 'retrieved')], 1)
        self.assertEqual(found[('3.1.4.1', 'chosen')], 1)
        with self.assertRaises(ValueError):
            usage.record(path, 'get', 'clicked', ['3.1'])

    def test_links_and_impact(self):
        with self.open(TREE) as idx:
            by_symbol = {r['id'] for r in ix.linked(idx, target='ars.world.physics.effects.common.wiping.stain_shapes:sample')}
            self.assertTrue({'3.1.1', '3.1.1.1'} <= by_symbol)
            self.assertIn('3.1.1', {r['id'] for r in ix.linked(idx, file='src/ars/world/physics/effects/common/wiping/stain_shapes.py')})
            below = {r['file'] for r in ix.linked(idx, file='src/ars/world/physics/', below=True)}
            self.assertTrue(below and all(f.startswith('src/ars/world/physics/') for f in below))
            rows = idx.conn.execute('SELECT n.id, l.kind, l.target, l.file FROM links l JOIN nodes n '
                                    'ON n.rowid=l.node').fetchall()
        span = links.symbol_span(ROOT, 'ars.world.physics.effects.common.wiping.stain_shapes:sample')
        inside = links.impact(ROOT, rows, {span[0]: {span[1][0] + 1}})
        self.assertIn(('symbols', 'ars.world.physics.effects.common.wiping.stain_shapes:sample', 'changed'), inside['3.1.1'])
        outside = links.impact(ROOT, rows, {span[0]: {1}})  # the module docstring: no bound symbol there
        self.assertNotIn(('symbols', 'ars.world.physics.effects.common.wiping.stain_shapes:sample', 'changed'), outside.get('3.1.1.1', []))
        whole = links.impact(ROOT, rows, {'examples/cleaning/stain-shapes/stains.py': None})
        self.assertIn('3.1.1', whole)

    def test_overview_is_the_top_level_only(self):
        for root, top in ((TREE, [str(i) for i in range(1, 9)]), (KNOWLEDGE, None)):
            with self.subTest(tree=root.name):
                text = overview.block([('Tree', root)])
                rows = [line for line in text.splitlines() if line.startswith('- ')]
                ids = [line.split()[1] for line in rows]
                self.assertTrue(rows and all('.' not in i for i in ids), ids)
                if top:
                    self.assertEqual(ids, top)
                self.assertEqual(text.splitlines()[0], 'Tree')
        self.assertGreater(overview_size()['size'], 0)

    def test_old_object_ids_forward_under_the_scene_root(self):
        """Retired object ids follow the ledger. Reused ids refer to their current nodes."""
        moves = store.read_moves(TREE)
        tree = store.load(TREE)
        redirects = store.redirects(TREE)
        self.assertEqual(redirects['1.8.2'], '3.1.4')
        for node_id in tree.nodes:
            self.assertEqual(store.resolve(node_id, moves, tree.__contains__), node_id)
            self.assertNotIn(node_id, redirects)
        self.assertEqual(tree.get('1.1')['title']['zh'], '物体建模与外观')

    def test_relocate_moves_subtrees_and_their_usage(self):
        root = Path(self.tmp.name) / 'tiny'
        (root / 'tree').mkdir(parents=True)
        (root / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')

        def node(i, kind, **extra):
            return {'id': i, 'parent': i.rpartition('.')[0], 'kind': kind, 'title': {'zh': i, 'en': i},
                    'tags': {}, 'refs': [], 'owner': 'ars', 'usage': {u: 0 for u in store.USAGE}, **extra}
        nodes = [node('1', 'category', summary={'zh': 'a', 'en': 'a'}), node('1.1', 'leaf', statement='see 1.2'),
                 node('1.2', 'leaf', statement='x', cost='c'), node('1.1.1', 'testpoint', statement='t'),
                 node('2', 'category', summary={'zh': 'b', 'en': 'b'}),
                 node('2.1', 'leaf', statement='y', relations=[{'type': 'requires', 'to': '1.2', 'when': ''},
                                                              {'type': 'boundary', 'to': '1.1', 'when': 'w'}])]
        nodes[1]['usage']['chosen'] = 3
        store.write_tree(root, nodes)
        log = Path(self.tmp.name) / 'tiny.sqlite'
        usage.record(log, 'get', 'retrieved', ['1.1'])  # before the move
        line = kx.relocate(root, {'moves': {'1.1': '3.2', '2': '3'}, 'into': {'1.2': '3.2'},
                                  'edit': {'3.2': {'statement': 'see 3.1', 'cost': 'c'}}}, session='t')
        tree = store.load(root)
        self.assertEqual(sorted(tree.nodes, key=store.key), ['1', '3', '3.1', '3.2', '3.2.1'])
        self.assertEqual(line['moves'], {'1.1': '3.2', '1.1.1': '3.2.1', '1.2': '3.2', '2': '3', '2.1': '3.1'})
        self.assertEqual(tree.get('3.2')['usage']['chosen'], 3)
        self.assertEqual(tree.get('3.2.1')['parent'], '3.2')
        self.assertEqual([e['to'] for e in tree.get('3.1')['relations']], ['3.2', '3.2'])  # edges follow their ends
        self.assertEqual(store.resolve('1.1.1', store.read_moves(root), tree.__contains__), '3.2.1')
        change = store.read_changes(root)[-1]
        self.assertEqual((change['kind'], change['before']['1.2']['cost'], change['after']['3.2']['statement']),
                         ('relocate', 'c', 'see 3.1'))
        usage.fold(root, log)
        self.assertEqual(store.load(root).get('3.2')['usage']['retrieved'], 1)
        with self.assertRaises(ValueError):  # two subtrees on one id: nothing written
            kx.relocate(root, {'moves': {'3': '1'}})
        self.assertEqual(len(store.read_moves(root)), 1)
        swap = Path(self.tmp.name) / 'swap'  # a new node's edges already use new ids: never renumbered twice
        (swap / 'tree').mkdir(parents=True)
        (swap / 'schema.json').write_text(json.dumps({'schema': store.SCHEMA}), encoding='utf-8')
        store.write_tree(swap, [node('1', 'category', summary={'zh': 'a', 'en': 'a'}),
                                node('1.1', 'leaf', statement='x'), node('1.2', 'leaf', statement='y')])
        kx.relocate(swap, {'moves': {'1.1': '1.2', '1.2': '1.1'}, 'new': [
            node('1.3', 'leaf', statement='z', relations=[{'type': 'boundary', 'to': '1.1', 'when': 'w'}])]}, session='t')
        self.assertEqual(store.load(swap).get('1.3')['relations'][0]['to'], '1.1')


UNVERIFIED_MAX = 3  # limits without a witness (relations.unverified); only ever lower it


class RelationsTest(unittest.TestCase):
    """Typed edges, witnessed limits and the lint (knowledge/relations.py, README "Relations and witnesses")."""


    def test_relations_never_point_to_a_test_point(self):
        nodes = [{'id': '1', 'kind': 'category'}, {'id': '1.1', 'kind': 'leaf', 'relations': [
            {'type': 'boundary', 'to': '1.2.1', 'when': 'w'}]}, {'id': '1.2', 'kind': 'leaf'},
                 {'id': '1.2.1', 'kind': 'testpoint'}]
        self.assertIn('1.1: relation boundary to 1.2.1: a test point is never a relation target',
                      relations.lint(nodes, repo=ROOT)[0])
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_tree_lint_is_clean(self):
        problems, warnings = relations.lint(nodes(), ROOT, relations.read_allow(TREE))
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])  # new comparative or temporal wording: rewrite it, or allowlist policy

    def test_unverified_limits_ratchet(self):
        left = relations.unverified(nodes())
        self.assertLessEqual(len(left), UNVERIFIED_MAX, left)

    def test_edges_project_both_ways(self):
        with ix.open_index(TREE, path=Path(self.tmp.name) / 'c.sqlite') as idx:
            wiping = {(e['type'], e['id']): e for e in relations.related(idx, '3.1.1')}
            self.assertIn(('composes_with', '3.2.1.1'), wiping)
            self.assertIn(('composes_with', '3.2.2.1'), wiping)
            self.assertIn(('scored_by', '7.5'), wiping)
            cloth = wiping[('composes_with', '3.2.1.1')]
            self.assertTrue(cloth['when'] and cloth['usable'])
            self.assertTrue(cloth['limits'] and all(it['witness'] in ('witnessed', 'unverified') for it in cloth['limits']))
            self.assertIn(('composes_with', '3.1.1'), {(e['type'], e['id']) for e in relations.related(idx, '3.2.1.1')})
            self.assertIn(('scores', '3.1.1'), {(e['type'], e['id']) for e in relations.related(idx, '7.5')})
            self.assertIn(('required_by', '2.1.1'), {(e['type'], e['id']) for e in relations.related(idx, '2.1.2')})
            owner = {e['id']: e for e in relations.related(idx, '2.1.1')}['2.1.2']  # folded limits come from the owner
            self.assertEqual(owner['type'], 'requires')
            self.assertTrue(any('num_worlds 1' in it['en'] for it in owner['limits']))
            got = ix.get(idx, '3.1.1')
            self.assertNotIn('usually enough', got['note'])
            self.assertIn('3.2.1.1', {e['id'] for e in got['related']})
            self.assertNotIn('relations', store.english_view(got))  # agents read the generated block only
            hit = next(h for h in ix.search(idx, 'stain', limit=5)[0] if h['id'] == '3.1.1')
            self.assertIn({'id': '3.2.1.1', 'type': 'composes_with'}, hit['related'])

    def test_lint_failures_and_warnings(self):
        def node(i, kind='leaf', **extra):
            return {'id': i, 'parent': i.rpartition('.')[0], 'kind': kind, 'title': {'zh': i, 'en': i}, **extra}
        fixed = 'KG-TEST-999'
        tiny = [node('1', 'category'), node('1.1', note='see 1.2 for more; a 1.5 mm gap stays'),
                node('1.2', limits='one string'),
                node('1.3', relations=[{'type': 'kin_of', 'to': '1.9', 'when': ''}, {'type': 'boundary', 'to': '1.3'},
                                       {'type': 'alternative', 'to': '1.4', 'when': 'x' * 81}]),
                node('1.4', relations=[{'type': 'alternative', 'to': '1.3', 'when': ''}],
                     limits=[{'en': 'a', 'witness': [fixed, 'ars.nowhere:thing', 'tests/unit/missing.py']}]),
                node('1.5', note='A proxy is usually enough for now.')]
        with mock.patch.object(relations, 'read_gaps', return_value={fixed: {'status': 'fixed-in'}}):
            problems, warnings = relations.lint(tiny, ROOT, {})
        text = '\n'.join(problems)
        for want in ('1.1: note cites 1.2 without a relation', '1.2: limits is a string', "relation type 'kin_of'",
                     "to '1.9': no such node", '1.3: relation boundary to itself', 'stored on both nodes',
                     'at most 80 characters', f'witness {fixed} is fixed', 'ars.nowhere:thing does not resolve',
                     'tests/unit/missing.py does not resolve'):
            self.assertIn(want, text)
        self.assertNotIn('1.5 mm', text)  # a measure is not a citation
        self.assertEqual(len([w for w in warnings if w.startswith('1.5:')]), 2)  # usually enough, for now
        _, allowed = relations.lint(tiny, ROOT, {'1.5': ['usually enough', 'for now']})
        self.assertFalse([w for w in allowed if w.startswith('1.5:')])
        self.assertEqual(relations.prose_ids('MuJoCo 4.1 and 1.5-1.7 m, but see 4.2', {'4.1', '1.5', '1.7', '4.2'}),
                         ['4.2'])

    def test_a_witness_change_is_impact(self):
        n = {'id': '9.9', 'limits': [{'en': 'particle scenes lack designated cameras',
                                      'witness': ['ars.world.render.scene:single_surface_world']}]}
        rows = [('9.9', *t) for t in links.targets(n, ROOT)]
        self.assertEqual(rows, [('9.9', 'witness', 'ars.world.render.scene:single_surface_world',
                                 'src/ars/world/render/scene.py')])
        rel, span = links.symbol_span(ROOT, 'ars.world.render.scene:single_surface_world')
        self.assertIn(('witness', 'ars.world.render.scene:single_surface_world', 'changed'),
                      links.impact(ROOT, rows, {rel: {span[0]}})['9.9'])
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            def git(*args):
                subprocess.run(['git', '-C', folder, '-c', 'user.name=Test', '-c', 'user.email=test@example.test',
                                *args], check=True, capture_output=True)
            git('init', '-q')
            git('commit', '--allow-empty', '-qm', 'Initial tree')
            (repo / 'scene.py').write_text('value = 1\n', encoding='utf-8')
            git('add', 'scene.py')
            git('commit', '-qm', 'Add scene')
            self.assertEqual(links.changed_lines(repo, ['HEAD^..HEAD']), {'scene.py': {1}})

    def test_impact_strict_needs_an_update_or_an_ack(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        path = 'src/ars/world/physics/effects/common/wiping/stain_shapes.py'

        def run(*extra):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = cli.main(['--root', str(TREE), '--json', 'impact', '--strict', *extra, path])
            return code, out.getvalue()
        code, text = run()
        rows = json.loads(text)
        self.assertTrue(rows and code == 1)
        acks = [x for r in rows for x in ('--ack', r['id'])]
        self.assertEqual(run(*acks)[0], 0)
        self.assertEqual(links.ACK.findall('fix\n\nTree-ack: 3.1, 3.1.1\n'), ['3.1, 3.1.1'])


if __name__ == '__main__':
    unittest.main()
