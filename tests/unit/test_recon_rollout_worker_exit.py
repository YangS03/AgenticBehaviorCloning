import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ars.agent_workflows_verified.flows.teacher_student import rollout


class Process:
    def __init__(self, code):
        self.code = code

    def poll(self):
        return self.code


class WorkerExit(unittest.TestCase):
    def test_exit_row(self):
        for code, extra in ((None, {}), (1, {}), (-9, dict(signal='SIGKILL')), (0xC0000005, dict(ntstatus='0xC0000005'))):
            with self.subTest(code=code):
                worker = SimpleNamespace(process=Process(code), stderr_path=Path('worker-0010-stderr.log'))
                self.assertEqual(rollout.worker_exit(worker), dict(returncode=code, stderr='worker-0010-stderr.log', **extra))
        self.assertEqual(rollout.worker_exit(None), dict(returncode=None, stderr='None'))



class FinalizationBug(unittest.TestCase):
    def test_kept_success_reports_its_finalization_errors(self):
        rows = []
        editor = SimpleNamespace(stage='stage', pipeline=SimpleNamespace(framework_bug=lambda *a, **k: rows.append((a, k))))
        rollout.finalization_bug(editor, dict(state='succeeded'), 'e1')
        rollout.finalization_bug(editor, dict(state='succeeded', finalization_errors=['trial end: TimeoutError', 'x']), 'e2')
        self.assertEqual(rows, [(('stage', 'trial finalization', 'trial end: TimeoutError; x'), dict(episode_id='e2'))])

class ReconTrial(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def trial(self, state, samples):
        root = self.root / state / str(samples)
        root.mkdir(parents=True)
        (root / 'episode-e1-outcome.json').write_text(json.dumps(dict(state=state, reason='worker connection closed')))
        if samples:
            (root / 'episode-e1-samples.npz').write_bytes(b'')
        graded = []

        async def run():
            async def start(task, preserve_sessions=()):
                return None
            runner = asyncio.get_running_loop().create_future()
            runner.set_result(None)
            episode = SimpleNamespace(id='e1', active=False, start=start, runner=runner, marks=[], REVISION_REASON_CHARS=200)
            sent = []

            async def send(session, text):
                sent.append(text)
            editor = SimpleNamespace(
                startup=SimpleNamespace(episode=episode, owner=SimpleNamespace(worker=SimpleNamespace(
                    process=Process(3221225477), stderr_path=root / 'worker-0010-stderr.log'))),
                stage=SimpleNamespace(check=lambda: None, caps=dict(tokens=10), usage=lambda: dict(tokens=0), outcomes=[]),
                cwd=root, send=send, events=[], directory=root,
                service=SimpleNamespace(sessions=dict(s=SimpleNamespace(backend=SimpleNamespace(turn=None)))),
                pipeline=SimpleNamespace(ports=SimpleNamespace(grade_records=lambda states: graded.append(states) or 'graded')))
            return await rollout.recon_rollout(editor, dict(budgets=dict(tokens=10)), trial_prompt=lambda run_id: 'go',
                                               session='s')
        if samples:
            from unittest import mock
            with mock.patch('ars.base.records.samples.read_samples', return_value=['state']):
                return asyncio.run(run()), graded
        return asyncio.run(run()), graded

    def test_errored_trial_without_samples_records_the_worker_exit(self):
        result, graded = self.trial('error', samples=False)
        self.assertEqual(result['worker_exit']['returncode'], 3221225477)
        self.assertEqual(result['worker_exit']['ntstatus'], '0xC0000005')
        self.assertNotIn('samples_path', result)
        self.assertNotIn('health', result)
        self.assertEqual((result['outcome']['state'], graded), ('error', []))

    def test_samples_are_graded_when_written(self):
        result, graded = self.trial('error', samples=True)
        self.assertEqual((result['health'], graded), ('graded', [['state']]))
        self.assertNotIn('worker_exit', result)

    def test_missing_samples_of_a_trial_that_did_not_error_still_raise(self):
        with self.assertRaises(FileNotFoundError):
            self.trial('failed', samples=False)


if __name__ == '__main__':
    unittest.main()
