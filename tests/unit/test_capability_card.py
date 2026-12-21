"""Capability-tree node cards (knowledge/card.py, README "Node card and link groups"): links grouped by purpose with a why,
derived from binds and witnesses for nodes without link_groups, inherited use/see on test points, the agent card
(compact, English, maintainers only with details), browse/search markers, `ars tree check` of the new fields, the
viewer showing the same card, and ars_docs_read reading every .md link a card shows."""
import asyncio
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

from ars.agent_workflows_verified.blocks import measure
from ars.agent_workflows_verified.knowledge import card, cli, index as ix, layers, store, view

ROOT = Path(__file__).resolve().parents[2]
TREE = ROOT / 'content' / 'capabilities'
SCENE = 'src/ars/agent_workflows_verified/refs/scene.md#collision-joints-and-deformables'
NOISE = ('tags', 'refs', 'owner', 'usage', 'binds', 'tier', 'relations', 'link_groups', 'param_info')


def run(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(list(args))
    return code, out.getvalue()


class GroupsTest(unittest.TestCase):
    def test_binds_and_witnesses_derive_groups(self):
        node = {'id': '9.1', 'kind': 'leaf',
                'binds': {'tools': ['ars_scene_add_object'], 'docs': ['docs/specs/agent-tools.md#ars_scene_add_object',
                                                                      'docs/known-gaps/x.md'],
                          'examples': ['examples/cleaning/stain-shapes'], 'symbols': ['m:S'], 'tests': ['tests/unit/t.py']},
                'cost': 'see KG-PHY-001', 'limits': [{'en': 'no x', 'witness': ['m:S', 'KG-CLOTH-007', 'tests/unit/u.py']}]}
        g = card.groups(node)
        self.assertEqual(list(g), ['use', 'see', 'limits_cost', 'maintainers'])
        self.assertEqual(g['use']['links'], ['ars_scene_add_object', 'docs/specs/agent-tools.md#ars_scene_add_object'])
        self.assertEqual(g['see']['links'], ['examples/cleaning/stain-shapes'])
        self.assertEqual(g['limits_cost']['links'], ['docs/known-gaps/x.md', 'KG-CLOTH-007', 'KG-PHY-001'])
        self.assertEqual(g['maintainers']['links'], ['m:S', 'tests/unit/t.py', 'tests/unit/u.py'])  # m:S once
        self.assertEqual({k: v['why'] for k, v in g.items()}, card.WHY)

    def test_explicit_groups_add_links_and_why(self):
        node = {'id': '9.1', 'kind': 'leaf', 'binds': {'examples': ['examples/a']},
                'link_groups': {'see': {'why': 'Press a dent and watch it stay.', 'links': ['examples/b']},
                                'use': {'links': ['examples/a']}}}
        g = card.groups(node)
        self.assertEqual(g['use']['links'], ['examples/a'])  # a link sits in one group: the first that names it
        self.assertEqual(g['see'], {'why': 'Press a dent and watch it stay.', 'links': ['examples/b']})


def card_size(c):
    return measure('card 3.2.2.2', len(json.dumps(c, ensure_ascii=False).encode()), 2300, exclusive=True)


class CardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.idx = ix.open_index(TREE, path=Path(self.tmp.name) / 'cap.sqlite')
        self.addCleanup(self.idx.close)

    def test_agent_card_of_a_leaf(self):
        c = card.card(self.idx, '3.2.2.2')
        self.assertFalse(set(NOISE) & set(c), c)
        self.assertEqual([g for g in card.GROUPS if g in c], [])  # use/see are in layers; maintainers with details
        self.assertEqual(list(c['layers']), ['building_blocks', 'docs', 'examples'])  # fixed order, no generator yet
        self.assertRegex(c["details"], r"\d+ maintainer links")
        self.assertEqual(c['layers']['examples']['links'][0], 'examples/fluids-granular/dough-press')
        docs = c['layers']['docs']
        self.assertLessEqual(set(docs.get('zh_only', ())), set(docs['links']))
        self.assertTrue(all(isinstance(x, str) for x in c['limits']))  # no witnesses
        self.assertTrue(c['related'] and all(set(e) <= {'id', 'type', 'when', 'title', 'usable'} for e in c['related']))
        self.assertIsNone(store.CJK.search(json.dumps({k: v for k, v in c.items() if k not in card.GROUPS + ('layers',)},
                                                      ensure_ascii=False)))
        full = card.card(self.idx, '3.2.2.2', details=True)
        self.assertIn('%d maintainer links' % len(full['maintainers']['links']), c['details'])  # grouped, deduplicated
        self.assertNotIn('details', full)
        self.assertGreater(card_size(c)['size'], 0)

    def test_test_point_inherits_use_and_see(self):
        c = card.card(self.idx, '3.5.1.1.1')
        L = c['layers']
        self.assertEqual((L['docs']['from'], L['examples']['from']), ('3.5.1', '3.5.1.1'))
        self.assertIn('examples/articulated/special-objects/radish-cut', L['examples']['links'])
        self.assertEqual(c['params']['offset_m']['value'], [-0.003, 0.003])  # now with its param_info
        self.assertEqual(c['path'], 'Physics effects > Cutting > Slice stiff produce > Cut outcome variations')
        leaf = card.card(self.idx, '3.5.1')
        self.assertEqual([t['id'] for t in leaf['testpoints']], ['3.5.1.1', '3.5.1.2', '3.5.1.3'])

    def test_tool_leaf_has_tool_blocks_and_docs(self):
        c = card.card(self.idx, '1.1.5')
        tools = [b for b in c['layers']['building_blocks'] if b['kind'] == 'tool']
        self.assertTrue(tools and all(b['name'].startswith('ars_') and b['call'].startswith(b['name'] + '({')
                                      and b['purpose'] for b in tools), c['layers'])
        self.assertTrue(any(link.endswith('.md') or '.md#' in link for link in c['layers']['docs']['links']))

    def test_check_is_clean(self):
        code, out = run('--root', str(TREE), 'check')
        self.assertEqual((code, out.splitlines()[0]), (0, 'ok'))


class ExplicitFieldsTest(unittest.TestCase):
    """A copy of the tree with link_groups, how_to_use, param_info and errors written into three nodes."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'content' / 'capabilities'  # the checkout layout: <repo>/content/capabilities
        shutil.copytree(TREE, self.root)
        self.index = str(Path(tmp.name) / 'cap.sqlite')
        edits = {
            '3.5.1.1.1': {'param_info': {'offset_m': {'unit': 'm', 'meaning': 'blade offset from the produce centre along x'}},
                        'link_groups': {'see': {'why': 'The example that draws this cut.',
                                                'links': ['examples/articulated/special-objects/radish-cut/README.md']}}},
            '3.2.2.2': {'how_to_use': 'particles: [{material: "dough"}] in the scene file; lower particle_options.min_rtf.',
                     'link_groups': {'use': {'why': 'The particles block of the scene reference.',
                                             'links': [SCENE]},
                                     'limits_cost': {'links': ['KG-CLOTH-007']}}},
            '1.1.5': {'errors': [{'signature': 'slide joint is listed after hinge joint (AC-12)', 'cause': 'c', 'fix': 'f'},
                                 {'signature': 's2', 'cause': 'c2', 'fix': 'f2'}]},
        }
        for shard in (self.root / store.TREE_DIR).glob('*.jsonl'):
            rows = store.read_shard(shard)
            if any(n['id'] in edits for n in rows):
                store.write_shard(shard, [dict(n, **edits.get(n['id'], {})) for n in rows])

    def test_card_shows_the_fields_and_check_accepts_them(self):
        self.assertEqual(run('--root', str(self.root), 'check')[1].splitlines()[0], 'ok')
        code, out = run('--root', str(self.root), '--index', self.index, '--english', '--json', 'get', '3.5.1.1.1')
        c = json.loads(out)
        self.assertEqual(c['params']['offset_m'], {'value': [-0.003, 0.003], 'unit': 'm',
                                                   'meaning': 'blade offset from the produce centre along x'})
        self.assertEqual(c['layers']['examples']['why'], 'The example that draws this cut.')
        self.assertNotIn('from', c['layers']['examples'])  # its own now
        self.assertEqual(c['layers']['docs']['from'], '3.5.1')
        c = json.loads(run('--root', str(self.root), '--index', self.index, '--english', '--json', 'get', '3.2.2.2')[1])
        self.assertTrue(c['how_to_use'].startswith('particles'))
        self.assertEqual(c['layers']['docs']['links'][0], SCENE)
        self.assertNotIn(SCENE, c['layers']['docs'].get('zh_only', ()))
        self.assertTrue(c['limits_cost']['links'][0].startswith('docs/known-gaps/'))
        c = json.loads(run('--root', str(self.root), '--index', self.index, '--english', '--json', 'get', '1.1.5')[1])
        self.assertEqual(len(c['errors']), 2)
        raw = json.loads(run('--root', str(self.root), '--index', self.index, '--json', 'get', '--raw', '1.1.5')[1])
        self.assertIn('binds', raw)

    def test_browse_and_search_markers(self):
        out = run('--root', str(self.root), '--index', self.index, '--english', 'browse', '1.1')[1]
        line = next(x for x in out.splitlines() if x.strip().startswith('1.1.5 '))
        self.assertIn('errors: 2', line)
        out = run('--root', str(self.root), '--index', self.index, '--english', 'search', '--under', '1.1.5',
                  'joint')[1]
        self.assertIn('errors: 2', next(x for x in out.splitlines() if x.startswith('1.1.5 ')))
        out = run('--root', str(self.root), '--index', self.index, '--english', 'browse', '3.5.1')[1]
        self.assertRegex(out, r'3\.5\.1  .*\(3 testpoints; example\)')
        self.assertRegex(out, r'3\.5\.1\.1  .*\(6 testpoints; example\)')

    def test_long_card_text_warns(self):
        node = {'id': '1.1', 'kind': 'leaf', 'how_to_use': 'x' * 301, 'link_groups': {'use': {'why': 'y' * 121}}}
        rows = []
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(card.format_problems([node], ROOT, rows), [])
        self.assertEqual([r['overrun'] for r in rows], [1, 1])
        self.assertIn('WARNING node 1.1 how_to_use', err.getvalue())

    def test_bad_fields_are_reported(self):
        nodes = [{'id': '1', 'kind': 'category', 'link_groups': {'use': {'links': []}}},
                 {'id': '1.1', 'kind': 'leaf', 'link_groups': {'how': {}, 'see': {'why': '为什么', 'links': ['no/such']}},
                  'how_to_use': '', 'params': {'a': [0, 1]}, 'param_info': {'b': {'meaning': 'x'}}},
                 {'id': '1.2', 'kind': 'leaf', 'link_groups': {'use': {'links': ['ars_no_such_tool', 'KG-NO-1']}},
                  'params': {'a': [0, 1]}, 'param_info': {'a': {'unit': 'm'}}}]
        found = '\n'.join(card.format_problems(nodes, ROOT))
        for text in ('1: link_groups is a non-empty object', '1.1: link_groups.see.why is one English line',
                     '1.1: link_groups.see link no/such does not resolve', '1.1: how_to_use',
                     '1.1: param_info names params', '1.2: link_groups.use link ars_no_such_tool',
                     '1.2: link_groups.use link KG-NO-1', '1.2: param_info entries'):
            self.assertIn(text, found)
        bad = dict(store.read_shard(self.root / store.TREE_DIR / '3.5.1.jsonl')[0], link_groups={'see': {'links': ['x/y']}})
        store.write_shard(self.root / store.TREE_DIR / '3.5.1.jsonl',
                          [bad] + store.read_shard(self.root / store.TREE_DIR / '3.5.1.jsonl')[1:])
        code, out = run('--root', str(self.root), 'check')
        self.assertEqual(code, 1)
        self.assertIn('capabilities 3.5.1: link_groups.see link x/y does not resolve', out)

    def test_viewer_shows_the_same_card_with_maintainers(self):
        v = view.Viewer(self.root, Path(self.index).with_name('view.sqlite'))
        self.addCleanup(v.close)
        n = v.node('3.2.2.2')
        agent = json.loads(run('--root', str(self.root), '--index', self.index, '--english', '--json', 'get', '3.2.2.2')[1])
        c = n['card']
        self.assertEqual([g for g in card.GROUPS if g in c], ['limits_cost', 'maintainers'])
        self.assertEqual(list(c['layers']), list(agent['layers']))
        for g in ('docs', 'examples'):
            self.assertEqual(c['layers'][g]['why'], agent['layers'][g]['why'])
            self.assertTrue(all({'bind', 'target', 'file'} <= set(row) for row in c['layers'][g]['links']))
        self.assertEqual(c['layers']['building_blocks'], agent['layers']['building_blocks'])
        for g in ('limits_cost',):
            self.assertEqual(c[g]['why'], agent[g]['why'])
            self.assertTrue(all({'bind', 'target', 'file'} <= set(row) for row in c[g]['links']))
        self.assertEqual(c['limits'], agent['limits'])
        self.assertEqual(c['title'], {'zh': '塑性面团（实验）', 'en': agent['title']})
        self.assertEqual(c['how_to_use'], agent['how_to_use'])
        rows = v.children('1.1')['rows']
        self.assertIn('errors: 2', next(r for r in rows if r['id'] == '1.1.5')['marks'])
        self.assertIn('cardHtml', view.PAGE_HTML)

    def test_docs_read_knows_link_groups_docs(self):
        from ars.front.agent_terminal.tools import docs, knowledge
        with mock.patch.object(knowledge, 'capability_root', lambda: self.root):
            self.assertEqual(docs.bound_docs()[SCENE], self.root.parents[1] / SCENE.partition('#')[0])


class DocsReadTest(unittest.TestCase):
    def test_docs_read_reads_every_card_doc(self):
        """Every .md link an agent card shows (binds.docs, known-gap docs for KG ids) comes back from ars_docs_read."""
        from ars.base.contracts.agent import docs_index
        from ars.front.agent_terminal.tools import docs
        with tempfile.TemporaryDirectory() as cache:
            with ix.open_index(TREE, path=Path(cache) / 'cap.sqlite') as idx:
                leaves = [r[0] for r in idx.conn.execute("SELECT id FROM nodes WHERE kind='leaf'")]
                names = sorted({x for i in leaves for g in card.AGENT_GROUPS
                                for x in card.card(idx, i).get(g, {}).get('links', ()) if '.md' in x})
        self.assertTrue(any(n.startswith('docs/known-gaps/') for n in names), names)
        tools = docs.DocsTools()
        with mock.patch.dict(os.environ):
            os.environ.pop('ARS_CATALOGUE_ROOT', None)
            os.environ.pop(docs_index.ENV, None)
            for name in names:
                with self.subTest(doc=name):
                    (doc,) = asyncio.run(tools.ars_docs_read([name]))['docs']
                    self.assertEqual(doc['name'], name)


class EnglishDocsTest(unittest.TestCase):
    def test_english_edition_replaces_a_chinese_doc(self):
        with tempfile.TemporaryDirectory() as repo:
            Path(repo, 'a.md').write_text('# 标题\n\n## 用法\n中文说明很多中文字。\n', encoding='utf-8')
            self.assertTrue(card.zh_only('a.md#用法', repo))
            self.assertEqual(card.english_doc('a.md#用法', repo), '')
            Path(repo, 'a.en.md').write_text('# Title\n\n## Usage\nEnglish text.\n', encoding='utf-8')
            self.assertEqual(card.english_doc('a.md#usage', repo), 'a.en.md#usage')
            self.assertEqual(card.english_doc('a.md#用法', repo), 'a.en.md')  # no such section: the whole doc
            self.assertEqual(card.agent_links(['a.md#usage'], repo), (['a.en.md#usage'], []))


if __name__ == '__main__':
    unittest.main()


class TestPointValues(unittest.TestCase):
    """A test point names how instances vary; values are drawn params, never baked in (README testpoint)."""

    def test_tree_has_no_baked_values(self):
        nodes = list(store.load(TREE).nodes.values())
        self.assertEqual(card.value_problems(nodes), [])

    def test_flags_text_and_fixed_bounds(self):
        tp = dict(kind='testpoint', title={'zh': '坐垫', 'en': 'Cushion'})
        nodes = [dict(tp, id='1.1', statement='a 2 kg box sinks 4-8 cm', tests={'zh': '回弹到 90%', 'en': 'x'}),
                 dict(tp, id='1.2', statement='s', tests={'zh': 'z', 'en': 'e'},
                      params={'gap_m': 0.008, 'goal': {'kind': 'hold_for', 'seconds': 0.5, 'of': [{'lower': 0.162}]}}),
                 dict(tp, id='1.3', statement='press to a target depth d for 3 steps', tests={'zh': 'z', 'en': 'e'},
                      params={'depth_m': [0.01, 0.02], 'gap_m': 0.008,
                              'goal': {'kind': 'indentation', 'lower': '<depth_m - 0.002>', 'upper': 1}},
                      param_info={'gap_m': {'unit': 'm', 'meaning': 'constant'}, 'goal': {'meaning': 'template'}})]
        found = '\n'.join(card.value_problems(nodes))
        for text in ('2 kg', '4-8 cm', '90%', "gap_m=0.008", 'goal.seconds=0.5', 'goal.of[0].lower=0.162'):
            self.assertIn(text, found)
        self.assertNotIn('1.3:', found)


class EntryTest(unittest.TestCase):
    """Every test point says how one instance is built (`entry`, own or from a test-point ancestor), the card puts
    it first, and the tree keeps no empty test-point levels (README "能力树与共用核心", testpoint)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.idx = ix.open_index(TREE, path=Path(self.tmp.name) / 'cap.sqlite')
        self.addCleanup(self.idx.close)

    def test_card_leads_with_entry_goal_and_tests(self):
        c = card.card(self.idx, '3.1.1.2.3')  # a stain variant: its group's generator draws it
        self.assertEqual(list(c)[:6], ['id', 'kind', 'title', 'path', 'entry', 'tests'])
        self.assertEqual((c['entry']['kind'], c['entry']['from']), ('generator', '3.1.1.2'))
        self.assertNotIn('instance', c['entry'])  # kind and ref speak for themselves
        none = card.card(self.idx, '1.1.10.1')  # nothing builds it yet: one short field, no queue notes
        self.assertEqual(none['entry'], 'none')
        self.assertNotIn('missing', json.dumps(none))
        self.assertEqual(set(card.card(self.idx, '1.1.10.1', details=True)['entry']), {'kind', 'missing'})
        self.assertEqual(c['params_rule'], card.PARAMS_RULE)
        tp = next(n for n in store.load(TREE).nodes.values()
                  if n['kind'] == 'testpoint' and 'goal' in (n.get('params') or {}))
        c = card.card(self.idx, tp['id'])
        self.assertIn('goal', c)
        self.assertNotIn('goal', c.get('params', {}))  # pulled out of the params, next to the entry
        self.assertLess(list(c).index('goal'), list(c).index('params') if 'params' in c else len(c))
        leaf = card.card(self.idx, '3.1.1')
        fold = card.card(self.idx, '7.7')['testpoints'][0]
        self.assertEqual((fold['id'], fold['goal'], fold['entry']), ('7.7.1', 'particle_set_distance', 'test'))
        self.assertEqual(fold['run'], card.card(self.idx, fold['id'])['entry']['run'])
        self.assertTrue(all(t['entry'] in card.ENTRY_KINDS for t in leaf['testpoints']), leaf['testpoints'])

    def test_every_test_point_has_an_entry_and_no_level_is_empty(self):
        nodes = list(store.load(TREE).nodes.values())
        self.assertEqual(card.entry_problems(nodes, ROOT), [])
        self.assertEqual(card.structure_problems(nodes), [])

    def test_entry_and_structure_problems(self):
        def node(i, kind, **extra):
            return {'id': i, 'parent': i.rpartition('.')[0], 'kind': kind, **extra}
        nodes = [node('1', 'category'), node('1.1', 'leaf'), node('1.1.1', 'testpoint'),
                 node('1.1.1.1', 'testpoint', entry={'kind': 'none', 'missing': 'no generator'}),
                 node('1.2', 'leaf', entry={'kind': 'example', 'ref': 'examples/no/such', 'run': 'python x'}),
                 node('1.2.1', 'testpoint', entry={'kind': 'generator', 'ref': 'ars.no_such:f'}),
                 node('1.2.2', 'testpoint', entry={'kind': 'none'}),
                 node('1.2.3', 'testpoint', entry={'kind': 'later', 'run': 'x'}),
                 node('1.2.4', 'testpoint', entry={'kind': 'test', 'ref': 'tests/unit/test_capability_card.py',
                                                    'run': 'python -m unittest tests.unit.test_capability_card'})]
        found = '\n'.join(card.entry_problems(nodes, ROOT))
        for text in ('1.1.1: a test point says how one instance is built', '1.2: entry belongs on a test point',
                     '1.2: entry ref examples/no/such does not resolve', '1.2.1: entry generator names its ref',
                     '1.2.2: entry kind none says in `missing`', '1.2.3: entry is {kind'):
            self.assertIn(text, found)
        self.assertNotIn('1.1.1.1:', found)  # its own entry
        self.assertNotIn('1.2.4:', found)
        found = '\n'.join(card.structure_problems(nodes))
        self.assertIn('1.1: its only test point 1.1.1 is a group', found)
        self.assertIn('1.1.1: a test point with one test-point child 1.1.1.1', found)
        self.assertNotIn('1.2:', found)

    def test_browse_shows_what_a_test_point_tests_and_its_entry(self):
        code, out = run('--root', str(TREE), '--english', 'browse', '3.1.1.2')
        tp = store.load(TREE).nodes['3.1.1.2.3']
        row = next(x for x in out.splitlines() if x.strip().startswith('3.1.1.2.3 '))
        self.assertIn(tp['tests']['en'][:60], row)
        self.assertIn('entry: generator', row)
        self.assertIn('entry: generator | ref: ars.world', out)  # the node header: how an instance is built
        code, out = run('--root', str(TREE), '--english', 'browse', '1.1.10.1')
        self.assertIn('entry: none\n', out)
        self.assertNotIn('candidate', out)  # what is missing is maintainer data

    def test_search_context_reaches_test_points_and_follows_the_capability(self):
        """A test point is found by its capability's words; editing a capability in a branch shard re-indexes the
        test-point shards below it."""
        root = Path(self.tmp.name) / 'content' / 'capabilities'
        shutil.copytree(TREE, root)
        path = Path(self.tmp.name) / 'copy.sqlite'
        with ix.open_index(root, path=path) as idx:
            self.assertFalse([h for h in ix.search(idx, 'zqxjk')[0] if h['id'].startswith('4.1')])
        shard = root / store.TREE_DIR / '4.jsonl'
        rows = store.read_shard(shard)
        store.write_shard(shard, [dict(n, aliases=[*n.get('aliases', []), 'zqxjk']) if n['id'] == '4.1' else n
                                  for n in rows])
        with ix.open_index(root, path=path) as idx:
            hits = [h['id'] for h in ix.search(idx, 'zqxjk', limit=20)[0]]
        self.assertEqual(hits[0], '4.1')
        self.assertTrue(any(h.startswith('4.1.') for h in hits), hits)


class LayersTest(unittest.TestCase):
    """Cards list the ways to build a node from packaged to general (layers.py): generator, building blocks (agent
    tools and the framework calls the generator imports, each with a call and a purpose), docs, examples."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.idx = ix.open_index(TREE, path=Path(self.tmp.name) / 'cap.sqlite')
        self.addCleanup(self.idx.close)

    def test_generator_then_blocks_derived_from_its_imports(self):
        L = card.card(self.idx, '3.1.1.2.3')['layers']
        self.assertEqual(list(L), ['generator', 'building_blocks', 'docs', 'examples'])
        self.assertEqual(L['generator']['ref'], 'ars.world.physics.effects.common.wiping.stain_shapes:sample')
        self.assertTrue(L['generator']['call'].startswith('ars.world.physics.effects.common.wiping.stain_shapes.sample('))
        names = [b['name'] for b in L['building_blocks']]
        self.assertEqual(names[0], 'ars_scene_set_contamination')  # tools first
        self.assertIn('ars.base.contracts.scene.stains:validate_mask', names)  # imported by the generator module
        self.assertNotIn(L['generator']['ref'], names)
        self.assertLessEqual(len(names), layers.BLOCKS)
        leaf = card.card(self.idx, '3.1.1')
        self.assertEqual(leaf['layers']['generator']['ref'], L['generator']['ref'])  # from its test points
        keys = list(leaf)
        self.assertLess(keys.index('how_to_use'), keys.index('layers'))
        self.assertLess(keys.index('layers'), keys.index('testpoints'))

    def test_cached_signature_tracks_source_contents(self):
        repo = Path(self.tmp.name)
        module = repo / 'src/demo.py'
        module.parent.mkdir()
        module.write_text('def build(a): pass', encoding='utf-8')
        cache = repo / 'layers'

        def call():
            return layers.api_block('demo:build', repo, cache)['call']

        self.assertEqual(call(), 'demo.build(a)')
        with mock.patch.object(layers, '_parse', side_effect=AssertionError):
            self.assertEqual(call(), 'demo.build(a)')
        stamp = module.stat()
        module.write_text('def build(b): pass', encoding='utf-8')
        os.utime(module, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.assertEqual(call(), 'demo.build(b)')

    def test_blocks_from_source(self):
        b = layers.api_block('ars.base.contracts.scene.stains:validate_mask', ROOT)
        self.assertEqual(b['call'], 'ars.base.contracts.scene.stains.validate_mask(mask)')
        self.assertEqual(layers.api_block('ars.base.contracts.scene.stains:_private', ROOT), {})
        self.assertEqual(layers.api_block('ars.base.contracts.scene.stains:nothing_here', ROOT), {})
        t = layers.tool_block('ars_capability_get', ROOT)
        self.assertEqual(t['call'], 'ars_capability_get({"id": …})')
        self.assertTrue(t['purpose'].startswith('One capability-tree node'))
        self.assertEqual(layers.tool_block('ars_no_such_tool', ROOT), {})

    def test_only_build_tier_agents_read_cards(self):
        """The solving agent (policy tier) and the privileged teacher tier have no capability-read tools, so the
        framework calls in a card reach only the building agent and its delegated workers."""
        from ars.front.agent_terminal.backend import tags
        from ars.front.agent_terminal.tools import core
        caps = {n for n, spec in core.TOOLS.items() if spec.cls == 'capability-read'}
        self.assertEqual(caps, {'ars_capability_search', 'ars_capability_browse', 'ars_capability_get',
                                'ars_capability_sample'})
        self.assertIn('capability-read', tags.TIERS[1])
        self.assertNotIn('capability-read', tags.TIERS[2] | tags.TIERS[3])
        self.assertFalse(tags.access(3).shell)  # nor can the solver read the tree files from a shell
