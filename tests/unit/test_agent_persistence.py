import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.session.config import read_config
from ars.front.agent_terminal.session.service import AgentTerminalService, Session
from ars.front.agent_terminal.session.session_log import MCP_REQUEST, SessionLog, canonical, coord, worker_result
from test_agent_tools import make_tools


def records(log, kind):
    index = (log.store.path / 'records.jsonl').read_text().splitlines()
    return [(row['id'], log.store.get_record(row['id'])['body'])
            for raw in index if (row := json.loads(raw))['schema'] == kind]


def sample(step=7):
    return dict(schema='ars.articulated-state.v2', generation=2, step=step, time_s=step * .01,
                history_version=4, body_q=[[0, 0, 0, 0, 0, 0, 1]], joint_q=[.2])


def owner(session, state=None):
    value = SimpleNamespace(worker=SimpleNamespace(ready={'session_id': session}))
    if state is not None:
        value.published_sample = dict(session_id=session, state=state)
    return value


class PersistenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': self.folder.name})
        self.tools, _, _ = make_tools()
        self.startup = SimpleNamespace(owner=owner('worker-A', sample()))
        self.tools.bridge.startup = self.startup
        self.service = AgentTerminalService(config, {}, self.tools, self.startup)
        self.session = Session(1, tags.FULL._replace(session=1))
        self.session.backend = SimpleNamespace(name='codex', version='test-version', thread='thread-1',
                                              turn=None, info=dict(model='test-model', effort='high'))
        self.session.instructions = 'test instructions'
        self.service.sessions[1] = self.session
        self.log = SessionLog(self.folder.name, 1, lambda *a, **kw: self.fail(str((a, kw))))
        self.addCleanup(self.log.close)
        self.service.recorders[1] = self.log

    def begin(self, turn='turn-1'):
        self.session.backend.turn = turn
        self.service._emit(1, 1, 'session', state='busy')

    def end(self):
        self.session.backend.turn = None
        self.service._emit(1, 1, 'done', turn='turn-1', status='completed')

    def test_session_manifest_fields_and_default_resume(self):
        self.service._emit(1, 1, 'session', state='idle')
        rid, row = records(self.log, 'ars.agent-session.v1')[0]
        self.assertEqual(set(row), {'session', 'backend', 'backend_version', 'model', 'effort', 'tier', 'role',
                                   'policy_sha', 'instructions_sha', 'tool_surface_sha', 'thread_ids',
                                   'resumed_from', 'recorder_session_dir'})
        self.assertEqual((row['session'], row['backend_version'], row['model'], row['effort'], row['tier'], row['role']),
                         (1, 'test-version', 'test-model', 'high', 1, 'user'))
        self.assertEqual(row['thread_ids'], ['thread-1'])
        self.assertIsNone(row['resumed_from'])
        self.assertEqual(row['instructions_sha'], hashlib.sha256(b'test instructions').hexdigest())
        self.assertEqual(row['tool_surface_sha'], hashlib.sha256(canonical(self.tools.catalogue(self.session.access))).hexdigest())
        self.assertFalse(Path(row['recorder_session_dir']).is_absolute())
        self.assertEqual(rid, hashlib.sha256(self.log.store.read_object(rid)).hexdigest())

    def test_turn_samples_use_published_coords_and_missing_sample_reason(self):
        self.begin()
        self.startup.owner.published_sample['state'] = sample(9)
        self.end()
        states = records(self.log, 'ars.state.v1')
        self.assertEqual([r['coord'] for _, r in states], [coord('worker-A', sample(7)), coord('worker-A', sample(9))])
        self.assertEqual([r['boundary'] for _, r in states], ['before', 'after'])
        for _, row in states:
            self.assertEqual(self.log.store.read_object(row['blob']), canonical(sample(row['coord']['step'])))
            self.assertEqual(row['fidelity'], 'APPROX')
        self.startup.owner = owner('worker-B')
        self.begin('turn-2')
        self.end()
        missing = records(self.log, 'ars.turn-samples.v1')[-1][1]
        self.assertEqual(len(records(self.log, 'ars.state.v1')), 2)
        self.assertIsNone(missing['state_before'])
        self.assertIsNone(missing['state_after'])
        self.assertEqual(missing['reason_before'], 'no_published_sample')
        self.assertEqual(missing['reason_after'], 'no_published_sample')

    async def test_write_link_uses_receipt_coords_and_tool_worker_identity(self):
        self.begin()
        async def call(*args):
            worker_result({'data': sample(7)}, 'worker-A')
            receipt = dict(before=dict(generation=2, step=20), after=dict(generation=2, step=23),
                           sequence=11, request_id='worker-request', status='APPLIED')
            worker_result(receipt, 'worker-A', write=True)
            worker_result(receipt, 'worker-A', write=True)
            worker_result({'data': sample(9)}, 'worker-A')
            return {'status': 'APPLIED'}, False
        self.tools._call = call
        token = MCP_REQUEST.set('mcp-request')
        try:
            await self.tools.call('ars_step', {'count': 3}, self.session.access)
        finally:
            MCP_REQUEST.reset(token)
        self.startup.owner.published_sample['state'] = sample(9)
        self.end()
        link = records(self.log, 'ars.step-link.v1')[0][1]
        self.assertEqual(link['before'], coord('worker-A', sample(20)))
        self.assertEqual(link['after'], coord('worker-A', sample(23)))
        self.assertEqual(link['journal_sequence'], 11)
        self.assertEqual((link['session'], link['turn'], link['request_id']), (1, 'turn-1', 'mcp-request'))
        self.assertIsNone(link['scene_file_id'])
        self.assertIsNone(link['state_before'])
        self.assertIsNone(link['state_after'])
        tool = json.loads((self.log.path / 'tools.jsonl').read_text())
        self.assertEqual(tool['worker_session_id'], 'worker-A')
        self.assertEqual(tool['before']['worker_session_id'], 'worker-A')
        self.assertEqual(tool['after']['worker_session_id'], 'worker-A')
        self.assertEqual(len(tool['receipts']), 3)

    def test_worker_sessions_are_never_mixed_even_with_equal_gen_step(self):
        self.begin()
        # Replacement mutates the owner in place; its old cached sample must not be relabelled.
        self.startup.owner.worker.ready = {'session_id': 'worker-B'}
        self.assertIsNone(self.service.published_sample())
        self.startup.owner.published_sample = dict(session_id='worker-B', state=sample())
        self.log.action(request_id='request-B', before=coord('worker-B', sample()), after=coord('worker-B', sample()))
        self.end()
        states = records(self.log, 'ars.state.v1')
        link = records(self.log, 'ars.step-link.v1')[0][1]
        self.assertEqual([r['coord']['worker_session_id'] for _, r in states], ['worker-A', 'worker-B'])
        self.assertIsNone(link['state_before'])
        self.assertEqual(link['reason_before'], 'sample_coord_differs')
        self.assertEqual(link['state_after'], states[1][0])
        self.assertEqual(link['before']['worker_session_id'], 'worker-B')
