from ars.base.contracts.agent.usage import Outages
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ars.front.agent_terminal.session.config import read_config
from ars.front.agent_terminal.session.service import AgentTerminalService
from ars.agent_workflows_verified.driver.editor import Editor
from ars.agent_workflows_verified.driver.stage import FrameworkError
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.front.cli.main import pipeline_ports
from ars.base.contracts.agent import budgets


class SessionResume(unittest.IsolatedAsyncioTestCase):
    async def run_stage(self, failure, cap):
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as directory:
            root = Path(directory)
            (root/'task.md').write_text('Reconstruct the scene.')
            pipeline = Pipeline(root, root/'run', ports=pipeline_ports())
            (root/'budget.json').write_text(json.dumps({'stages': {'recon': {'max_resumes': cap}}}))
            pipeline.limits = budgets.resolve(root/'budget.json')
            rpc = root/'rpc.jsonl'
            service = AgentTerminalService(read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': directory}), {})
            fake = Path(__file__).resolve().parents[1]/'fixtures/agent_terminal/fake_codex_app_server.py'
            service.located['codex'] = [sys.executable, str(fake)], None

            async def operation(run, stage):
                editor = Editor(pipeline, stage, root/'scene.json', root)
                editor.port = 1
                editor.lease_ready.set()
                editor.service = service
                stage.services[editor.identity] = service
                service.log.listeners.add(editor.event)
                try:
                    await editor.turn(await editor.start(1), 'Build the scene.')
                    return {}
                finally:
                    await service.close()

            with patch.dict(os.environ, FAKE_CODEX_FAILURE=failure, FAKE_CODEX_LOG=str(rpc)), \
                    patch('ars.agent_workflows_verified.driver.editor.RESUME_DELAYS', (0,)):
                succeeded = await asyncio.wait_for(pipeline.stage('recon', operation), 20)
            calls = [json.loads(line) for line in rpc.read_text().splitlines()]
            self.assertEqual(sum(c.get('method') == 'thread/start' for c in calls), 1)
            return (succeeded, [c['params']['threadId'] for c in calls if c.get('method') == 'thread/resume'],
                    pipeline.summary['stages']['recon']['state'])

    async def test_transport_resumes_same_thread_and_completes(self):
        self.assertEqual(await self.run_stage('once', 3), (True, ['thr-1'], 'succeeded'))

    async def test_agent_failure_is_terminal(self):
        self.assertEqual(await self.run_stage('agent', 3), (False, [], 'failed'))

    async def test_stage_resume_cap(self):
        # A transport error that persists through the resumes is the infrastructure's: the stage ends as framework_error.
        self.assertEqual(await self.run_stage('always', 2), (False, ['thr-1', 'thr-1'], 'framework_error'))


class TransportFailuresInARow(unittest.TestCase):
    def test_resume_cap_counts_consecutive_transport_failures(self):
        # max_resumes caps transport failures in a row: a turn that completes normally starts the count again.
        stage = SimpleNamespace(name='recon', resumes=0, max_resumes=3, infra_retries=0, framework=[],
                                check=lambda: None, sample=lambda *a: None, outages=Outages())
        backend = SimpleNamespace(emit=lambda *a, **k: None, name='codex', thread='thr', resume=AsyncMock(return_value=None))
        editor = Editor.__new__(Editor)
        editor.transport_retries = {}
        editor.stage, editor.pipeline, editor.prompts, editor.cwd = stage, SimpleNamespace(out=None), {}, Path('.')
        editor.identity, editor.completed, editor.events, editor.turns, editor.compacted = 'e', set(), [], {}, set()
        editor.service, editor.send = SimpleNamespace(sessions={'s': SimpleNamespace(backend=backend)}), AsyncMock()

        def transport_failure():
            editor.event(dict(session='s', kind='error', transport=True, code='TURN_FAILED', message='HTTP 503'))
            editor.event(dict(session='s', kind='done', status='failed', transport=True))
            asyncio.run(editor.recover())
        with patch('ars.agent_workflows_verified.driver.stage.asyncio.sleep', AsyncMock()):
            for _ in range(3):
                transport_failure()
            editor.event(dict(session='s', kind='done', status='completed'))
            for _ in range(3):
                transport_failure()
            self.assertEqual((stage.resumes, backend.resume.await_count), (3, 6))
            with self.assertRaises(FrameworkError):
                transport_failure()
