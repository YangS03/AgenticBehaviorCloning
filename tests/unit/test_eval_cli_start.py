"""`ars eval run` before and around a case: the Codex CLI check at the start, and the restore stage and the
verdicts of --plumbing-only."""
import contextlib
import io
import time
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from ars.app.evaluation.env import EvalStatus
from ars.front.cli import eval_episode, eval_plumbing, eval_results, eval_runner
from ars.front.cli.eval_suite import Agent


class CodexCheckTests(unittest.TestCase):
    def run_suite(self, *flags):
        with tempfile.TemporaryDirectory() as work, \
                mock.patch.dict(os.environ, dict(PATH=work, ARS_AGENT_TERMINAL_CODEX='', ARS_AGENT_TERMINAL_CODEX_BACKEND='')), \
                mock.patch.object(eval_episode, 'run_suite', return_value=[dict(verdict='success')]) as suite, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            code = eval_episode.main([str(Path(work)/'suite.json'), '--output', str(Path(work)/'out'), *flags])
        return code, err.getvalue(), suite.call_count

    def test_missing_codex_stops_before_the_first_environment(self):
        code, text, ran = self.run_suite()
        self.assertEqual((code, ran), (2, 0))
        for part in ('Codex CLI not found', 'ARS_AGENT_TERMINAL_CODEX', 'SETUP.md, section 4.6'):
            self.assertIn(part, text)
        self.assertIn('### 4.6', (Path(__file__).resolve().parents[2]/'SETUP.md').read_text(encoding='utf-8'))

    def test_modes_without_a_model_need_no_codex(self):
        for flag in ('--plumbing-only', '--dry-run'):
            self.assertEqual(self.run_suite(flag), (0, '', 1))


class Branch:
    """A contact goal as the evaluator reports it: no reading from a restore until the next control step."""
    fingerprint, camera_use, health = {}, staticmethod(lambda: None), staticmethod(dict)

    def __init__(self, lost=False):
        self.tick, self.known, self.lost = 5, True, lost

    def spec(self):
        return dict(robots=['arm'], cameras=[])

    def render(self, cameras):
        return {}

    def evaluate(self):
        return EvalStatus(False, False, '', self.tick, [dict(label='held', satisfied=self.known, value=self.tick)])

    def checkpoint(self):
        return self.tick

    def step(self, action):
        self.tick += action['payload']['count']
        self.known = not self.lost

    def restore(self, ref):
        self.tick, self.known = ref, False
        return {}, self.evaluate()


class RestoreStageTests(unittest.TestCase):
    def plumb(self, branch):
        case = SimpleNamespace(source=None, device='cpu', camera_renderer=None, seed=None)
        primary = SimpleNamespace(reset=lambda seed: ({}, None), close=lambda: dict(status='CLOSED'))
        branches = contextlib.nullcontext((branch, {}, branch.evaluate()))
        result = {}
        with tempfile.TemporaryDirectory() as work, mock.patch.object(eval_plumbing, 'open_env', return_value=primary), \
                mock.patch.object(eval_plumbing, 'probe_branch', return_value=branches), \
                mock.patch.object(eval_plumbing, 'noop', mock.AsyncMock()), mock.patch.object(eval_plumbing, 'hold', return_value={}):
            eval_plumbing.plumbing(None, case, Path(work), True, result, lambda: None)
            json.dumps(result['leaves'])
        return result

    def test_contact_goal_is_compared_one_step_after_the_restore(self):
        result = self.plumb(Branch())
        self.assertEqual(result['verdict'], 'setup_ok')
        self.assertTrue(result['leaves'][0]['satisfied'])
        self.assertEqual(result['plumbing']['restored_step'], 6)

    def test_a_goal_changed_by_the_restore_fails(self):
        class Changed(Branch):
            def restore(self, ref):
                self.lost = True
                return super().restore(ref)
        with self.assertRaisesRegex(ValueError, 'evaluation changed across restore'):
            self.plumb(Changed())


def passes(agent, case, folder, dry, result, begin):  # module level: the runner starts each case in a spawned process
    result.update(verdict='setup_ok', plumbing=dict(passed=True, stage='complete'))


def fails(agent, case, folder, dry, result, begin):
    result['plumbing'] = dict(passed=False, stage='render')
    raise ValueError('missing designated camera')


def crashes(agent, case, folder, dry, result, begin):
    os._exit(3)


def slow_start(agent, case, folder, dry, result, begin):
    time.sleep(3)   # longer than the wall limit, as a first compilation can be
    left = begin().deadline - time.monotonic()
    result.update(verdict='success' if .5 < left <= 1 else 'failed')


def slow_agent(agent, case, folder, dry, result, begin):
    begin()
    time.sleep(60)


class WallLimitTests(unittest.TestCase):
    def run_one(self, execute):
        config = Agent('codex', 'model', 'low', 1, 1, 1, None)
        case = SimpleNamespace(name='coin', seed=0, repeat=1)
        said = io.StringIO()
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as work, \
                mock.patch.object(eval_runner, 'load', return_value=(config, [case])), contextlib.redirect_stderr(said):
            return eval_runner.run_suite(None, Path(work)/'out', False, execute)[0], said.getvalue()

    def test_preparation_does_not_use_the_wall_limit(self):
        result, said = self.run_one(slow_start)
        self.assertEqual(result['verdict'], 'success', result)
        self.assertGreaterEqual(result['preparation_s'], 3)
        self.assertIn('case 1 of 1: coin, seed 0', said)
        self.assertIn('compiles the physics', said)

    def test_the_limit_holds_after_the_preparation(self):
        result, _ = self.run_one(slow_agent)
        self.assertEqual(result['verdict'], 'wall_budget', result)

    def test_a_preparation_that_never_ends(self):
        with mock.patch.object(eval_runner, 'SETUP_S', 1):
            result, _ = self.run_one(never_ready)
        self.assertEqual((result['verdict'], result['reason']), ('infra_failure', 'not prepared within 1 s'))


def never_ready(agent, case, folder, dry, result, begin):
    time.sleep(60)


class FailureTextTests(unittest.TestCase):
    def test_one_line_without_traceback_secrets_or_folders(self):
        for message, shown in (
                ('no such\n  file', 'E: no such file'), ('', 'E'), (None, 'E'), ('x' * 900, 'E: ' + 'x' * 297 + '...'),
                ('worker failed\nTraceback (most recent call last):\n  File "/a/b.py", line 3\nKeyError: 1', 'E: worker failed'),
                ('Traceback (most recent call last):\n  File "/a/b.py", line 3\nKeyError: 1', 'E: KeyError: 1'),
                ("[Errno 2] No such file: '/data/home/me/scene.json'", "E: [Errno 2] No such file: '.../scene.json'"),
                (r"cannot open C:\Users\me\scene.json", 'E: cannot open .../scene.json'),
                ('401: Authorization: Bearer abc.def', 'E: 401: Authorization: Bearer <hidden>'),
                ('{"api_key": "abc123", "n": 1}', 'E: {"api_key": <hidden>", "n": 1}'),
                ('Incorrect API key provided: sk-proj-12345678', 'E: Incorrect API key provided: <hidden>'),
                ('GET https://me:pw@host/v1/x?sig=1 failed', 'E: GET https://<hidden>@host/v1/x?<hidden> failed'),
                ('1.5 m/s is over 2 rad/s', 'E: 1.5 m/s is over 2 rad/s')):
            with self.subTest(message=message):
                self.assertEqual(eval_results.failure('E', message), shown)

    def test_result_and_summary_say_why(self):
        config = Agent('codex', 'model', 'low', 60, 1, 1, None)
        case = SimpleNamespace(name='coin', seed=0, repeat=1)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as work, \
                mock.patch.object(eval_runner, 'load', return_value=(config, [case])), contextlib.redirect_stderr(io.StringIO()):
            result = eval_runner.run_suite(None, Path(work)/'out', False, fails)[0]
            summary = (Path(work)/'out/summary.md').read_text(encoding='utf-8')
        self.assertEqual((result['verdict'], result['error']), ('infra_failure', 'ValueError: missing designated camera'))
        self.assertIn('coin (seed 0, repeat 1) broke down: ValueError: missing designated camera', summary)


class SetupVerdictTests(unittest.TestCase):
    """--plumbing-only attempts no task: nothing it writes says success."""
    def run_check(self, check):
        config = Agent('codex', 'model', 'low', 60, 1, 1, None)
        case = SimpleNamespace(name='coin', seed=0, repeat=1)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as work,                 mock.patch.object(eval_runner, 'load', return_value=(config, [case])),                 mock.patch.object(eval_plumbing, 'plumbing', check):
            out = Path(work)/'out'
            code = eval_episode.main(['suite.json', '--output', str(out), '--plumbing-only'])
            return (code, json.loads((out/'0001-coin/result.json').read_text(encoding='utf-8')),
                    (out/'summary.md').read_text(encoding='utf-8'))

    def test_a_passed_check_is_not_a_success(self):
        code, result, summary = self.run_check(passes)
        self.assertEqual((code, result['verdict'], result['adapter']), (0, 'setup_ok', 'none'))
        self.assertIn('no task was attempted. 1 of 1 environments passed', summary.splitlines()[0])
        self.assertNotIn('success |', summary.replace('First success step |', ''))

    def test_every_failure_is_setup_failed(self):
        for check, why in ((fails, 'failed at render: ValueError: missing designated camera'), (crashes, 'failed at start: worker_exit_3')):
            with self.subTest(check=check.__name__):
                code, result, summary = self.run_check(check)
                self.assertEqual((code, result['verdict']), (1, 'setup_failed'))
                self.assertIn('0 of 1 environments passed', summary)
                self.assertIn(why, summary)


if __name__ == '__main__':
    unittest.main()
