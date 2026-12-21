"""ars_docs_read (front/agent_terminal/tools/docs.py, base/contracts/agent/docs_index.py) and the human2sim driver's
soft doc reminders (driver_editor.Editor.docs_notes): whole files, only the indexed names inside the assembled root, the
profile's feature blocks resolved, a receipt per call, no unread-guides line (FLOW.md is resident and nothing forces
first-turn reads), a re-read line after a context compaction."""
from ars.base.contracts.agent.usage import Outages
import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.session_log import CALL_RECORD
from ars.front.agent_terminal.tools.core import TOOLS, ArsTools
from ars.agent_workflows_verified.blocks import measure
from ars.agent_workflows_verified.driver import session
from ars.base.contracts.agent import docs_index
from ars.agent_workflows_verified.driver import editor as driver_editor

SPEC = dict(status='provisioned', reason='fixture', robots=[dict(scene=dict(name='robot_1', pack='packs/x'))])
START = dict(task_text='t', inputs_dir='i', manifest='m', scene_root='s', output_root='o', env_config='e', robot_spec=SPEC,
             inputs_summary='{}', budgets={'tokens': 1}, task_path='/w/task.json', handoff_path='/w/handoff.json',
             plan_store='/w/plan-store', tree_overview='Tree\n- 1 Scene: s')


def temp_dir(test):
    path = Path(tempfile.mkdtemp(prefix='docs-read-', dir=os.environ.get('ARS_TEST_TMP')))
    test.addCleanup(shutil.rmtree, path, True)
    return path


def call(root, arguments, access=tags.FULL):
    with patch.dict(os.environ, {docs_index.ENV: str(root)}):
        return asyncio.run(ArsTools(None, None)._call('ars_docs_read', arguments, access))


class DocsReadTool(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)
        self.docs = self.root / 'agent'
        self.prompt = session.Session('video-human-single').start(self.docs, **START)

    def test_returns_whole_rendered_files(self):
        names = ['refs/scene.md', '../refs/trial.md', './flows/human2sim/FLOW.md']
        out, failed = call(self.docs, {'names': names})
        self.assertFalse(failed)
        docs = json.loads(out)['docs']
        self.assertEqual([d['name'] for d in docs], ['refs/scene.md', 'refs/trial.md', 'flows/human2sim/FLOW.md'])
        for d in docs:
            text = (self.docs / d['name']).read_text(encoding='utf-8')
            self.assertEqual(d['text'], text)
            self.assertEqual(d['bytes'], len(text.encode('utf-8')))
        listing, _ = call(self.docs, {})
        self.assertIn(('refs/scene.md', docs[0]['bytes']), [(d['name'], d['bytes']) for d in json.loads(listing)['docs']])
        for result in (out, listing):  # every result field carries a tier tag
            self.assertEqual(tags.untagged(json.loads(result), TOOLS['ars_docs_read'].fields), [])

    def test_listing_gives_each_doc_what_it_is_for(self):
        """No names: the catalogue, each package doc with its frontmatter description (the tool doc with its title)."""
        from ars.agent_workflows_verified import blocks
        listing = {d['name']: d for d in json.loads(call(self.docs, {})[0])['docs']}
        self.assertEqual(listing['refs/scene.md']['description'], blocks.description('refs/scene.md'))
        self.assertEqual(listing['flows/human2sim/FLOW.md']['description'], blocks.description('flows/human2sim/FLOW.md'))
        self.assertNotIn('description', listing['docs/specs/agent-tools.md'])
        self.assertTrue(listing['docs/specs/agent-tools.md']['title'])

    def test_only_indexed_names_inside_the_root(self):
        (self.root / 'secret.md').write_text('secret', encoding='utf-8')
        index = json.loads((self.docs / docs_index.INDEX).read_text(encoding='utf-8'))
        index['names'].append('../secret.md')
        (self.docs / docs_index.INDEX).write_text(json.dumps(index), encoding='utf-8')
        (self.docs / 'notes.md').write_text('not rendered', encoding='utf-8')
        for name in ('../secret.md', '../../secret.md', 'notes.md', '/etc/passwd', 'refs/../../secret.md'):
            out, failed = call(self.docs, {'names': [name]})
            self.assertTrue(failed, name)
            self.assertIn('unknown', out)
            self.assertIn('refs/scene.md', out)  # the valid names
            self.assertNotIn('secret', out.split('the docs are:')[1])
        out, failed = call(self.root / 'nowhere', {'names': ['refs/scene.md']})
        self.assertTrue(failed)
        self.assertIn('no instruction docs', out)

    def test_a_binds_docs_section_reads_alone(self):
        out, failed = call(self.docs, {'names': ['docs/specs/agent-tools.md#ars_scene_add_object']})
        self.assertFalse(failed, out)
        doc = json.loads(out)['docs'][0]
        self.assertEqual(doc['name'], 'docs/specs/agent-tools.md#ars_scene_add_object')
        self.assertTrue(doc['text'].startswith('### ars_scene_add_object\n'), doc['text'][:80])
        self.assertNotIn('### ars_asset_stage', doc['text'])
        self.assertEqual(doc['bytes'], len(doc['text'].encode('utf-8')))
        out, failed = call(self.docs, {'names': ['docs/specs/agent-tools.md#ars_scene']})  # the PANDA-07 request
        self.assertFalse(failed, out)
        self.assertTrue(json.loads(out)['docs'][0]['text'].startswith('### ars_scene\n'))
        out, failed = call(self.docs, {'names': ['docs/specs/agent-tools.md#no_such_tool']})
        self.assertTrue(failed)
        self.assertIn('no section #no_such_tool', out)
        self.assertIn('ars_scene_add_object', out)  # the doc's anchors

    def test_real2sim_profiles_see_their_own_goal_and_one_budget_line(self):
        for profile, own in (('video-replay', '- **Replay**'), ('video-task', '- **Task**'), ('scan-scene', '- **Scene only**')):
            text = session.Session(profile).start(self.root / profile, **START, camera_instructions='c')
            goal = text.split('## Goal\n', 1)[1].split('\n## ', 1)[0]
            delivers = [line for line in goal.splitlines() if line.startswith('- **')]
            self.assertEqual(len(delivers), 1, (profile, delivers))
            self.assertTrue(delivers[0].startswith(own), (profile, delivers))
            self.assertEqual(sum(line.startswith('- Budgets: ') for line in text.splitlines()), 1, profile)

    def test_profile_feature_blocks_are_resolved(self):
        with_docs, without_docs = self.root / 'task-tree', self.root / 'task-notree'
        session.Session('video-task-tree').start(with_docs, **START)
        session.Session('video-task').start(without_docs, **START)
        with_tree, _ = call(with_docs, {'names': ['flows/real2sim/FLOW.md', 'refs/motion.md']})
        without, _ = call(without_docs, {'names': ['flows/real2sim/FLOW.md', 'refs/motion.md']})
        for out in (with_tree, without):
            for d in json.loads(out)['docs']:
                self.assertNotIn('<!-- knowledge_tree', d['text'])
        self.assertIn('knowledge', json.loads(with_tree)['docs'][0]['text'].lower())
        self.assertNotIn('knowledge', json.loads(without)['docs'][0]['text'].lower())
        self.assertIn('refs/knowledge.md', docs_index.indexed(with_docs))
        out, failed = call(without_docs, {'names': ['refs/knowledge.md']})
        self.assertTrue(failed)

    def test_call_budget_and_split(self):
        every = docs_index.indexed(self.docs)
        out, failed = call(self.docs, {'names': every})
        self.assertTrue(failed)
        self.assertIn(' then '.join(map(str, docs_index.calls(docs_index.entry_sizes(self.docs, every)))), out)
        sizes = docs_index.entry_sizes(self.docs, [n for n in every if n.startswith('refs/')])
        calls = docs_index.calls(sizes)
        self.assertNotIn(json.dumps(calls[0]), self.prompt)  # no forced first-turn reading split in the prompt
        for names in calls:
            out, failed = call(self.docs, {'names': names})
            self.assertFalse(failed)
            size = len(out.encode('utf-8'))  # the result as the model gets it
            if len(names) == 1:
                measure(names[0], size, docs_index.CALL_BYTES)
            else:
                self.assertLessEqual(size, docs_index.CALL_BYTES)
            self.assertEqual(size, docs_index.WRAP + sum(sizes[n] for n in names) + len(names) - 1)
        big = docs_index.calls({'a': 40000, 'b': 1, 'c': 35987, 'd': 2})
        self.assertEqual(big, [['a'], ['b', 'c'], ['d']])  # {"docs":[b,c]} is exactly 36,000 bytes
        self.assertEqual(docs_index.calls({'a': 10, 'b': 20}, budget=42), [['a', 'b']])
        self.assertEqual(docs_index.calls({'a': 10, 'b': 20}, budget=41), [['a'], ['b']])

    def test_each_call_leaves_a_receipt(self):
        record = {'receipts': []}
        token = CALL_RECORD.set(record)
        try:
            call(self.docs, {'names': ['refs/scene.md']})
        finally:
            CALL_RECORD.reset(token)
        size = (self.docs / 'refs/scene.md').stat().st_size
        self.assertEqual(record['receipts'], [{'docs_read': [{'name': 'refs/scene.md', 'bytes': size}]}])

    def test_tiers(self):
        for access, offered in ((tags.FULL, True), (tags.access(2, 'teacher'), True), (tags.access(3, 'student'), False)):
            names = [e['name'] for e in ArsTools.catalogue(access)]
            self.assertEqual('ars_docs_read' in names, offered, access.tier)
        out, failed = call(self.docs, {'names': ['refs/scene.md']}, tags.access(3, 'student'))
        self.assertTrue(failed)
        self.assertIn('not available', out)

    def test_render_indexes_what_it_wrote(self):
        names = docs_index.indexed(self.docs)
        written = sorted(p.relative_to(self.docs).as_posix() for p in self.docs.rglob('*.md'))
        self.assertEqual(sorted(names), written)
        self.assertIn('refs/trial.md', names)
        self.assertIn('flows/human2sim/FLOW.md', names)
        self.assertIn('# human2sim flow', self.prompt)  # FLOW.md is resident in the start text
        docs_index.write_index(self.docs, ['extra.md'])  # a later render keeps the earlier names
        self.assertEqual(docs_index.indexed(self.docs), names)  # extra.md is not a file


class FakeService:
    """Each send emits the scripted events (agent event dicts without `session`) for that call."""

    def __init__(self, editor, script):
        self.editor, self.script, self.sent = editor, list(script), []

    async def send(self, text, session):
        self.sent.append(text)
        for event in (self.script.pop(0) if self.script else [dict(kind='done')]):
            self.editor.event(dict(event, session=session))


class DocReminders(unittest.TestCase):
    def setUp(self):
        self.root = temp_dir(self)
        self.agent = session.Session('video-human-single')
        self.agent.start(self.root / 'agent', **START)
        stage = SimpleNamespace(name='recon', sample=lambda *a: None, check=lambda: None, last_usage={}, caps={}, outages=Outages(),
                                budget_low=set())
        self.editor = driver_editor.Editor(SimpleNamespace(agent=self.agent), stage, self.root / 'scene.json', self.root)
        self.editor.lease_ready.set()

    def read(self, *names):
        return dict(kind='tool_call', tool='ars/ars_docs_read', status='completed', final=True,
                    title=json.dumps({'names': list(names)}))

    def test_no_unread_guides_note(self):
        script = [[self.read('refs/scene.md'), dict(self.read('refs/trial.md'), status='failed'), dict(kind='done')],
                  [dict(kind='done')], [dict(kind='done')]]
        self.editor.service = FakeService(self.editor, script)
        self.editor.docs_session = 1
        for prompt in ('start', 'next', 'last'):
            asyncio.run(self.editor.turn(1, prompt))
        self.assertEqual(self.editor.service.sent, ['start', 'next', 'last'])
        with self.assertRaises(Exception):
            self.agent.event('guides-unread', guides='refs/scene.md')

    def test_compaction_steers_one_reread_line(self):
        compacted = self.agent.event('context-compacted')
        script = [[self.read('refs/scene.md'), dict(kind='compaction', id='c1', turn='t')], [dict(kind='done')],
                  [dict(kind='compaction', id='c2', turn='t'), dict(kind='done')], [dict(kind='done')]]
        self.editor.service = FakeService(self.editor, script)
        self.editor.docs_session = 1
        asyncio.run(self.editor.turn(1, 'start'))  # compaction mid-turn: steered into the running turn
        self.assertEqual(self.editor.service.sent, ['start', compacted])
        asyncio.run(self.editor.turn(1, 'next'))  # compaction at the turn's end: with the next message
        asyncio.run(self.editor.turn(1, 'last'))
        self.assertEqual(self.editor.service.sent[2:], ['next', 'last\n\n' + compacted])

    def test_other_sessions_and_real2sim_get_nothing(self):
        self.editor.service = FakeService(self.editor, [[dict(kind='compaction'), dict(kind='done')]])
        self.editor.docs_session = 1
        asyncio.run(self.editor.turn(2, 'review'))  # a card-review session
        asyncio.run(self.editor.turn(2, 'again'))
        self.assertEqual(self.editor.service.sent, ['review', 'again'])
        self.editor.pipeline = SimpleNamespace(agent=None)
        self.assertEqual(self.editor.docs_notes(1), [])

    def test_real2sim_budget_note_in_the_h2s_wording(self):
        """real2sim's build session gets the same soft budget note from its Session, and no guides-unread line."""
        agent = session.Session('video-replay')
        self.assertEqual(agent.workflow, 'real2sim')
        pipe = SimpleNamespace(agent=agent, profile={'id': 'video-replay'})
        stage = SimpleNamespace(name='recon', sample=lambda *a: None, check=lambda: None, last_usage={'tokens': 90}, outages=Outages(),
                                caps={'tokens': 100}, budget_low=set())
        editor = driver_editor.Editor(pipe, stage, self.root / 'scene.json', self.root)
        editor.lease_ready.set()
        editor.service = FakeService(editor, [[self.read('refs/scene.md'), dict(kind='done')], [dict(kind='done')]])
        editor.docs_session = 1
        for prompt in ('start', 'next'):
            asyncio.run(editor.turn(1, prompt))
        low = agent.event('budget-low', used='{"tokens": 90}', caps='{"tokens": 100}', left='{"tokens": 10}')
        self.assertEqual(editor.service.sent, ['start\n\n' + low, 'next'])

    def test_codex_reports_a_compaction(self):
        from ars.front.agent_terminal.backend.codex import CodexAppServer
        from ars.front.agent_terminal.session.config import read_config
        events = []
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(self.root)})
        backend = CodexAppServer(config, ['codex'], lambda kind, **fields: events.append((kind, fields)))
        backend._item({'type': 'contextCompaction', 'id': 'c1'}, final=False, turn='t1')
        backend._item({'type': 'contextCompaction', 'id': 'c1'}, final=True, turn='t1')
        self.assertEqual(events, [('compaction', {'id': 'c1', 'turn': 't1'})])


if __name__ == '__main__':
    unittest.main()
