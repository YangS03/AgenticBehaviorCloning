"""Knowledge-tree agent tools (front/agent_terminal/tools/knowledge.py): tier, schema, and one real `ars knowledge`
child process per call against the repository tree."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ars.front.agent_terminal.tools import knowledge as knowledge_tools
from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.knowledge import KNOWLEDGE_TOOLS
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools
from ars.agent_workflows_verified.knowledge import store

REPO = Path(__file__).resolve().parents[2]


class KnowledgeToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='ktools-', dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        index = mock.patch.dict(os.environ, {'ARS_KNOWLEDGE_INDEX': str(Path(folder.name) / 'index.sqlite')})
        index.start()
        self.addCleanup(index.stop)
        self.tools = ArsTools(None, None)

    def test_build_and_teacher_tiers(self):
        for name in KNOWLEDGE_TOOLS:
            self.assertEqual((TOOLS[name].cls, TOOLS[name].write), ('knowledge-read', False))
        self.assertEqual([t for t, classes in tags.TIERS.items() if 'knowledge-read' in classes], [1, 2])

    async def test_calls_run_the_cli(self):
        call = self.tools.call
        text, failed = await call('ars_knowledge_search', {'text': '滑动部件', 'limit': 2}, tags.FULL)
        self.assertFalse(failed, text)
        output = json.loads(text)['output']
        self.assertTrue(output.startswith('2.2.1  Sliding parts  [category]'), output)
        self.assertIn('(more: --offset 2)', output)
        # a term that looks like a flag stays a search term: no exact hit, loose hits match 滑动 only
        text, failed = await call('ars_knowledge_search', {'text': '-x 滑动', 'kinds': ['leaf'], 'under': '2.2.1'},
                                  tags.FULL)
        self.assertFalse(failed, text)
        lines = json.loads(text)['output'].splitlines()
        hits = [line for line in lines if not line.startswith('(')]
        self.assertTrue(hits and all('[leaf]  ~0.50  <' in line for line in hits), lines)
        self.assertIn('(fuzzy: loose pass ran; ~share marks hits that match only part of the query)', lines)
        text, _ = await call('ars_knowledge_browse', {'id': '2.2.1', 'limit': 2}, tags.FULL)
        self.assertIn('(more: --after ', json.loads(text)['output'])
        text, _ = await call('ars_knowledge_get', {'id': '2.2.1'}, tags.FULL)
        node = json.loads(text)
        self.assertEqual((node['id'], node['children']), ('2.2.1', 5))
        text, failed = await call('ars_knowledge_get', {'id': '9.9'}, tags.FULL)
        self.assertTrue(failed)
        self.assertIn('unknown node 9.9', text)
        text, failed = await call('ars_knowledge_applicable', {'under': '2.2.1', 'limit': 1}, tags.FULL)
        self.assertFalse(failed, text)
        self.assertIn('(more: --after ', json.loads(text)['output'])
        self.assertEqual(self.tools.untagged, {})
        text, failed = await call('ars_knowledge_search', {'text': '抽屉', 'limit': 1}, tags.access(2, 'teacher'))
        self.assertFalse(failed, text)
        text, failed = await call('ars_knowledge_search', {'text': '抽屉'}, tags.access(3))
        self.assertTrue(failed)

    async def test_kx_reads_match(self):
        """The expansion agents' kx_* read tools (knowledge/expand/kx.py) are these tools under other names."""
        from ars.agent_workflows_verified.knowledge import store
        from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx
        for name in ('search', 'get'):
            self.assertEqual(kx.TOOLS['kx_' + name][1], KNOWLEDGE_TOOLS['ars_knowledge_' + name][1], name)
        index = os.environ['ARS_KNOWLEDGE_INDEX']
        server = kx.Server(store.default_root(), index, Path(index).with_name('log.jsonl'), 's', 'sha')
        for name, args in (('search', {'text': '滑动部件', 'limit': 2}), ('browse', {'id': '2.2.1', 'limit': 2})):
            text, failed = await self.tools.call('ars_knowledge_' + name, args, tags.FULL)
            self.assertFalse(failed, text)
            # the same rows; kx (the growth agents) shows both languages, the agent tools English only
            ids = [[line.split()[0] for line in out.splitlines()] for out in (server.read('kx_' + name, args),
                                                                              json.loads(text)['output'])]
            self.assertEqual(ids[0], ids[1])
            self.assertIsNone(store.CJK.search(text), text)
        text, _ = await self.tools.call('ars_knowledge_get', {'id': '2.2.1'}, tags.FULL)
        self.assertEqual(store.english_view(json.loads(server.read('kx_get', {'id': '2.2.1'}))), json.loads(text))

    async def test_agent_returns_are_english(self):
        """Every knowledge and capability tool returns English only (the --english agent view), also for a
        Chinese query; binds are repository paths (a doc anchor names its heading, often Chinese)."""
        import re
        call, ids = self.tools.call, re.compile(r'^\s*(\d+(?:\.\d+)*)\s')
        for tree in ('knowledge', 'capability'):
            outputs = []
            for name, args in (('search', {'text': '滑动部件', 'limit': 20}), ('search', {'text': 'drawer', 'limit': 20}),
                               ('browse', {'id': '', 'limit': 20}), ('browse', {'id': '2', 'limit': 20}),
                               ('sample', {'count': 30, 'seed': 1}), ('sample', {'kinds': ['leaf'] if tree == 'knowledge'
                                                                                 else ['testpoint'], 'count': 30, 'seed': 2})):
                text, failed = await call(f'ars_{tree}_{name}', args, tags.FULL)
                self.assertFalse(failed, (name, args, text))
                outputs.append(json.loads(text)['output'])
            if tree == 'knowledge':
                text, failed = await call('ars_knowledge_applicable', {'limit': 30}, tags.FULL)
                self.assertFalse(failed, text)
                outputs.append(json.loads(text)['output'])
            got = sorted({m.group(1) for out in outputs for line in out.splitlines() if (m := ids.match(line))})
            self.assertGreater(len(got), 20, tree)
            for i in got[:40]:
                text, failed = await call(f'ars_{tree}_get', {'id': i}, tags.FULL)
                self.assertFalse(failed, text)
                got_node = dict(json.loads(text), binds=None)
                for group in ('use', 'see', 'limits_cost'):  # capability card link groups: paths, as binds
                    if group in got_node:
                        got_node[group] = got_node[group]['why']
                for group in ('docs', 'examples'):  # the same links in the card's layers
                    if group in got_node.get('layers', {}):
                        got_node['layers'][group] = got_node['layers'][group]['why']
                outputs.append(json.dumps(got_node, ensure_ascii=False))
            for out in outputs:
                self.assertIsNone(store.CJK.search(out), out[:400])


class SnapshotLayoutTests(unittest.IsolatedAsyncioTestCase):
    """A launch snapshot (tools/launch/ars_runtime.py) holds sources/<tree>/ars and no content/: the tools find the
    tree through ARS_CATALOGUE_ROOT, and a missing tree fails with one plain line."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='ksnap-', dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        snapshot = Path(folder.name) / 'sources' / 'tree'
        shutil.copytree(REPO / 'src' / 'ars', snapshot / 'ars', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        env = {k: v for k, v in os.environ.items() if k not in ('ARS_CATALOGUE_ROOT', 'ARS_KNOWLEDGE_ROOT')}
        env['ARS_KNOWLEDGE_INDEX'] = str(Path(folder.name) / 'index.sqlite')
        for patch in (mock.patch.dict(os.environ, env, clear=True),
                      mock.patch.object(knowledge_tools, 'SRC', str(snapshot))):
            patch.start()
            self.addCleanup(patch.stop)
        self.tools = ArsTools(None, None)

    async def test_tree_from_catalogue_root(self):
        text, failed = await self.tools.call('ars_knowledge_browse', {'id': '2.2.1', 'limit': 1}, tags.FULL)
        self.assertTrue(failed)
        self.assertEqual(len(text.splitlines()), 1, text)
        self.assertIn('knowledge tree not found', text)
        self.assertNotIn('Traceback', text)
        os.environ['ARS_CATALOGUE_ROOT'] = str(REPO)
        text, failed = await self.tools.call('ars_knowledge_browse', {'id': '2.2.1', 'limit': 1}, tags.FULL)
        self.assertFalse(failed, text)
        self.assertIn('2.2.1  Sliding parts', json.loads(text)['output'])


class ScopedTests(unittest.IsolatedAsyncioTestCase):
    """ARS_KNOWLEDGE_SCOPED=1 (human2sim's editor): no broad knowledge-tree queries."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix='kscoped-', dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(folder.cleanup)
        env = mock.patch.dict(os.environ, {'ARS_KNOWLEDGE_INDEX': str(Path(folder.name) / 'index.sqlite'),
                                           knowledge_tools.SCOPED_ENV: '1'})
        env.start()
        self.addCleanup(env.stop)
        self.tools = ArsTools(None, None)

    async def test_refuses_unscoped_and_large_only(self):
        call = self.tools.call
        for name, args in (('ars_knowledge_search', {'text': '滑动部件'}), ('ars_knowledge_applicable', {}),
                           ('ars_knowledge_search', {'text': '滑动', 'under': '2.2.1', 'limit': 50})):
            text, failed = await call(name, args, tags.FULL)
            self.assertTrue(failed, text)
            self.assertIn('no broad knowledge-tree queries', text)
        text, failed = await call('ars_knowledge_search', {'text': '滑动', 'under': '2.2', 'limit': 2}, tags.FULL)
        self.assertFalse(failed, text)
        rows = [line for line in json.loads(text)['output'].splitlines() if not line.startswith('(')]
        self.assertTrue(rows and all(line.startswith('2.2.') for line in rows), text)
        # a scoped query with a very common word is answered; the CLI's own `(broad: ...)` note tells how to narrow
        broad = '2.2.1  滑动部件 | Sliding parts  [category]  < x\n(broad: over 10000 matches, ordered by field then tree order)\n'
        with mock.patch.object(ArsTools, '_knowledge', mock.AsyncMock(return_value=broad)):
            text, failed = await call('ars_knowledge_search', {'text': 'the drawer', 'under': '2'}, tags.FULL)
        self.assertFalse(failed, text)
        self.assertEqual(json.loads(text)['output'], broad)
        with mock.patch.dict(os.environ, {knowledge_tools.SCOPED_ENV: ''}):
            text, failed = await call('ars_knowledge_search', {'text': '滑动部件', 'limit': 1}, tags.FULL)
        self.assertFalse(failed, text)

    def test_human2sim_sets_it(self):
        from ars.agent_workflows_verified.driver import session
        self.assertEqual(session.Session('video-human-single').editor_env(), {knowledge_tools.SCOPED_ENV: '1'})

    def test_real2sim_tree_profiles(self):
        from ars.agent_workflows_verified.driver import session
        for base in ('video-replay', 'video-replay-compose', 'video-task'):
            with self.subTest(base):
                agent = session.Session(base + '-tree')
                self.assertEqual((agent.profile['base'], agent.workflow), (base, 'real2sim'))
                self.assertEqual(agent.features, dict(session.Session(base).features, knowledge_tree=True))
                self.assertEqual(agent.editor_env(), {knowledge_tools.SCOPED_ENV: '1'})
                self.assertEqual(session.select(f'profile: {base}-tree\nRobots: x'), base + '-tree')
                self.assertFalse(session.Session(base).feature('knowledge_tree'))


if __name__ == '__main__':
    unittest.main()
