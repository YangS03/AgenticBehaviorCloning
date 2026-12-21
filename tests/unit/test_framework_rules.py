from ars.base.contracts.agent.usage import Outages
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ars.agent_workflows_verified.driver import plateau
from ars.agent_workflows_verified.driver import session
from ars.agent_workflows_verified.driver.editor import Editor, infra_error
from ars.agent_workflows_verified.driver.stage import FrameworkError
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.trial import trial_success
from ars.agent_workflows_verified.driver.seal import trial_attempts
from ars.agent_workflows_verified.rubric.loader import RUBRIC_DIR
from ars.agent_workflows_verified.checks import ars, final, task
from ars.agent_workflows_verified.checks.common import checker_error, framework_error
from ars.agent_workflows_verified.checks.seal import framework_rows
from ars.agent_workflows_verified.scene_tools.workspace import git
from ars.base.contracts.agent.recon_log import build_log
from r2s_support import seal_warnings, seal_unknown
from ars.agent_workflows_verified.driver import editor as driver_editor
from ars.agent_workflows_verified.driver import seal as driver_seal
from ars.agent_workflows_verified.driver import stage as driver_stage
from ars.agent_workflows_verified.driver import trial as driver_trial

CRASH = checker_error(KeyError('upper'))
PASSING = [dict(id=item, target='scene', verdict='pass') for item in ('TSK-01', 'GEN-07', 'VIS-09', 'VIS-10')]


def fail_blocks(row):
    """Whether one failing row becomes a warning card for the agent at the video-task seal (rubric v2: nothing blocks)."""
    return bool(seal_warnings('video-task', [row]))


class FrameworkRules(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='framework-rules-', dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.stage = SimpleNamespace(name='recon', root=self.root, framework=[], infra_retries=0, check=lambda: None, outages=Outages(),
                                     resumes=0, max_resumes=3)
        self.fake = SimpleNamespace(out=self.root)
        self.fake.framework_bug = lambda *a, **k: Pipeline.framework_bug(self.fake, *a, **k)
        self.fake._infra_retry = lambda *a, **k: driver_stage.infra_retry(self.fake, *a, **k)

    def bugs(self):
        path = self.root / driver_stage.FRAMEWORK_BUGS
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.is_file() else []

    def test_1_no_health_flag_voids_a_success(self):
        # rubric v2 (G-2): the driver never voids a trial on its health grade; EFF-01 and PHY-09 warn at the seal.
        flags = lambda *f: dict(health=dict(severity='INVALID', flags=list(f)))
        self.assertFalse(hasattr(driver_trial, 'health_void'))
        workspace = self.root / 'ws'
        for name, text in (('task.json', '{}'), ('t.json', '{}'), ('o.json', '{}')):
            (workspace / name).parent.mkdir(exist_ok=True)
            (workspace / name).write_text(text, encoding='utf-8')
        driver_stage.write(workspace / 'candidate-0000.json', dict(plan_id='p', physical_identity='id', task=dict(scene_sha256='s')))
        record = dict(candidate=str(workspace / 'candidate-0000.json'), outcome=dict(state='succeeded'),
                      task_path=str(workspace / 't.json'), outcome_path=str(workspace / 'o.json'))
        for name in ('PEN_FAIL', 'NONFINITE'):
            driver_stage.write(workspace / 'trial-0000.json', dict(record, **flags(name)))
            self.assertEqual(trial_success(workspace, 'video-human')[0], 0, name)
        # INVALID flags go to the trial record; all but NONFINITE (the scene's: EFF-01) also to the bug queue.
        trial = dict(outcome=dict(state='succeeded', episode_id='e1'), **flags('PEN_FAIL'))
        driver_trial.health_diagnostic(self.fake, self.stage, trial)
        self.assertEqual(trial['framework_diagnostics'][0]['flags'], ['PEN_FAIL'])
        trial = dict(outcome=dict(state='succeeded', episode_id='e2'), **flags('NONFINITE'))
        driver_trial.health_diagnostic(self.fake, self.stage, trial)
        self.assertEqual(trial['framework_diagnostics'][0]['flags'], ['NONFINITE'])
        self.assertEqual([(b['kind'], b['reason']) for b in self.bugs()], [('health', 'PEN_FAIL')])
        self.assertFalse(fail_blocks(dict(id='PHY-09', verdict='fail', report_only=True)))
        self.assertTrue(fail_blocks(dict(id='EFF-01', target='scene', verdict='fail', reason='non-finite state')))

    def test_1b_a_reviewed_replay_success_reseals(self):
        from ars.agent_workflows_verified.flows.real2sim.replay import replay_success
        from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow
        workspace = self.root / 'workspace'
        workspace.mkdir()
        driver_stage.write(workspace / 'task.json', dict(goal='g'))
        trial = dict(outcome=dict(state='succeeded', episode_id='e1'), run_dir='r')
        driver_stage.write(workspace / 'trial-0000.json', dict(trial, physical_identity='id'))
        with self.assertRaises(RuntimeError):  # no review yet
            replay_success(workspace)
        driver_stage.write(workspace / 'replay-0000-review.json', dict(episode_id='e1', action='accept', reason='ok'))
        self.assertEqual(replay_success(workspace), (0, dict(raw=dict(goal='g'), trial=trial, identity='id'), {}))
        driver_stage.write(workspace / 'trial-0000.json', trial)
        with self.assertRaises(RuntimeError):  # a record without its identity
            replay_success(workspace)
        driver_stage.write(workspace / 'trial-0000.json', dict(trial, physical_identity='id'))
        replay = SimpleNamespace(profile=dict(id='video-replay', trial='replay'))
        self.assertEqual(r2s_flow.last_success(replay, workspace), replay_success(workspace))
        with self.assertRaises(RuntimeError):
            r2s_flow.last_success(SimpleNamespace(profile=dict(id='video-scene', trial='none')), workspace)
        (self.root / 'stages').mkdir()
        driver_stage.write(self.root / 'stages/recon.json', dict(state='failed', log_dir=str(self.root)))
        fake = SimpleNamespace(out=self.root, profile=dict(id='video-replay', trial='replay'), flow=r2s_flow)
        self.assertEqual(Pipeline.reseal_episodes(fake), {'e1'})  # run cleanup keeps its samples

    def test_1c_summary_health_keeps_the_sealed_trial_apart(self):
        failed = dict(outcome=dict(state='failed', episode_id='e1'), health=dict(severity='INVALID', flags=['PEN_FAIL']))
        sealed = dict(outcome=dict(state='succeeded', episode_id='e4'), health=dict(severity='OK', flags=[]))
        driver_trial.health_diagnostic(self.fake, self.stage, failed)
        driver_trial.health_diagnostic(self.fake, self.stage, sealed)  # OK: no diagnostic
        self.assertEqual([(b['episode_id'], b['trial_state']) for b in self.bugs()], [('e1', 'failed')])
        self.assertEqual(failed['framework_diagnostics'][0]['trial_state'], 'failed')
        stages = dict(recon=dict(state='succeeded', outcomes=[failed, sealed], result=dict(trial=sealed)),
                      seal=dict(state='succeeded'), episodes=dict(state='pending'))
        run = SimpleNamespace(summary=dict(stages=stages), profile=dict(id='video-human', behaviour_scripts=[]),
                              route_source=None, route_reason=None, out=self.root, summary_path=self.root / 'summary.json',
                              agent=SimpleNamespace(id='video-human-single', feature_values=lambda: {}))
        run.accepted_health = lambda: Pipeline.accepted_health(run)
        Pipeline.save(run)
        health = json.loads(run.summary_path.read_text(encoding='utf-8'))['health']
        self.assertEqual((health['worst_severity'], health['flags'], health['outcomes']), ('INVALID', ['PEN_FAIL'], 2))
        self.assertEqual(health['accepted'], dict(worst_severity='OK', flags=[], outcomes=1, trial_episode_id='e4'))
        stages['recon']['result'] = {}  # nothing accepted yet
        Pipeline.save(run)
        self.assertIsNone(run.summary['health']['accepted'])

    def test_2_the_plateau_is_information_only(self):
        for directory in (RUBRIC_DIR,):
            thresholds = json.loads((directory / 'thresholds.json').read_text(encoding='utf-8'))
            self.assertNotIn('plateau_trials', thresholds['TSK-01'], directory)
            self.assertNotIn('TSK-01.plateau_trials', thresholds['notes'], directory)
        self.assertFalse(hasattr(Pipeline, '_plateau_block'))
        status = plateau.Plateau([.5] * 30).status()
        self.assertEqual(status['trials_since_best'], 29)
        self.assertNotIn('limit', status)
        # A trial a framework error ended never counts as an agent attempt.
        workspace = self.root / 'ws'
        driver_stage.write(workspace / 'trial-0000.json', dict(score=.5))
        driver_stage.write(workspace / 'trial-0001.json', dict(score=.9, framework_error='scene changed during physical trial'))
        self.fake._trial_score = lambda trial: (trial['score'], None)
        counter = driver_trial.trial_plateau(self.fake, None, workspace)
        self.assertEqual((counter.trials, counter.best), (1, .5))

    def test_3_checker_crashes_are_framework_errors(self):
        for reason in (CRASH, 'no checker verdict', 'check module did not run (no verdicts file)',
                       'ROB-03.penetration_max_m is not set in thresholds.json'):
            self.assertTrue(framework_error(dict(reason=reason)), reason)
        self.assertFalse(framework_error(dict(reason='physical trial failed')))
        profile = 'video-task'
        crashed = [v for v in PASSING if v['id'] != 'TSK-01'] + [dict(id='TSK-01', target='scene', verdict='unknown', reason=CRASH)]
        self.assertEqual(seal_warnings(profile, crashed), [])
        self.assertEqual(framework_rows(crashed), [dict(id='TSK-01', target='scene', verdict='framework_error', reason=CRASH)])
        self.assertFalse(fail_blocks(dict(id='TSK-01', verdict='fail', reason=CRASH)))
        agent = session.Session('video-human-single')
        cards = agent.warning_cards([dict(id='TSK-01', target='scene', verdict='unknown', reason=CRASH)], ran=['task'])
        self.assertEqual({c['actor'] for c in cards if c['id'] == 'TSK-01'}, {'framework'})

    def test_4_gen07_needs_no_entry_for_driver_trials_or_evidence_commits(self):
        workspace = self.root / 'ws'
        driver_stage.write(workspace / 'trial-0000.json', dict(outcome=dict(state='succeeded', episode_id='e1'), segment={}))
        driver_stage.write(workspace / 'trial-0001.json', dict(outcome=dict(state='succeeded', episode_id='e2'), confirmation=dict(of_trial=1)))
        driver_stage.write(workspace / 'trial-0002.json', dict(outcome=dict(state='failed'), framework_error='trial outcome'))
        attempts = trial_attempts(workspace)
        self.assertEqual([(a['trial'], a.get('driver_only', False)) for a in attempts], [(1, False), (2, True)])
        # Evidence-only commits (write_evidence sidecars and the files they cite) are no build.
        scene = self.root / 'scene'
        scene.mkdir()
        run = lambda *args: subprocess.run(['git', '-C', str(scene), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid',
                                            *args], check=True, capture_output=True)
        run('init', '-q')

        def commit(path, text):
            (scene / path).parent.mkdir(parents=True, exist_ok=True)
            (scene / path).write_text(text, encoding='utf-8')
            run('add', '-A')
            run('commit', '-q', '-m', path)
        commit('scene.json', '{}')  # the driver seed
        commit('scene.json', '{"a": 1}')  # build 1
        commit('evidence/lid.json', '{}')
        commit('evidence/files/lid.png', 'png')
        commit('log.md', '# Reconstruction log\n## Understanding\n' + 'u' * 50 + '\n## Build 1\n' + 'b' * 50 + '\n')
        _, problems, depth = build_log(scene, git(scene, 'rev-parse', 'HEAD'), 40, git)
        self.assertEqual((problems, depth), ([], []))

    def test_5_framework_rows_never_reach_the_seal_repair_loop(self):
        # The seal-warnings turn carries only the agent's cards: framework rows are listed, not sent.
        profile = 'video-task'
        rows = [v for v in PASSING if v['id'] not in ('GEN-07', 'VIS-09')] + [
            dict(id='VIS-09', target='scene', verdict='fail', framework_error=True, reason='renderer failed: crash'),
            dict(id='PHY-09', target='scene', verdict='fail', reason='nonfinite trial state or contact')]
        reasons = seal_warnings(profile, rows)
        self.assertEqual([r.split(':')[0] for r in reasons], ['PHY-09'])
        listed = {r['id'] for r in framework_rows(rows, seal_unknown(profile, rows))}
        self.assertLessEqual({'GEN-07', 'VIS-09'}, listed)
        self.assertNotIn('PHY-09', listed)
        agent = session.Session('video-human-single')
        cards = agent.warning_cards([dict(id='VIS-09', target='scene', verdict='fail', framework_error=True,
                                          reason='renderer failed: crash')], ran=['final'])
        self.assertEqual({c['actor'] for c in cards if c['id'] == 'VIS-09'}, {'framework'})

    def test_6_tsk01_is_the_task_goal_within_budget(self):
        # Plan step order is reported in the TSK-01 measure, not required (behaviour: test_r2s_video_task_checks
        # test_driver_trial_step_goal_order); the rubric says so.
        steps = [dict(step_id='a', first_met=5, holds_at_end=True), dict(step_id='b', first_met=2, holds_at_end=True)]
        self.assertIn('b first met before a', task.step_order(steps))
        for directory in (RUBRIC_DIR,):
            record = next(i for i in json.loads((directory / 'TSK.json').read_text(encoding='utf-8'))['items'] if i['id'] == 'TSK-01')
            self.assertIn("the agent's task Goal within budget", record['text'])
            self.assertIn('plan steps and their order are reported, not required', record['fix'])

    def test_7_trial_start_infrastructure_rows_are_diagnostics(self):
        agent = session.Session('video-human-single')
        unset = dict(id='ROB-03', verdict='unknown', reason='ROB-03.penetration_max_m is not set in thresholds.json')
        rows = agent.trial_start_rows([unset, dict(id='ARS-03', verdict='fail', reason='load')], ran=['ars'])
        self.assertEqual([(r['id'], framework_error(r)) for r in rows],
                         [('ARS-03', False), ('ROB-03', True), ('checks.mj', True), ('checks.task', True)])

    def test_8_infrastructure_errors_retry_twice_then_end_as_framework_error(self):
        self.assertFalse(infra_error(dict(kind='error', code='AGENT_LOG_WRITE_FAILED', message='disk full')))
        self.assertTrue(infra_error(dict(kind='error', code='BACKEND_ERROR', message='prompt flagged by the API')))
        self.assertFalse(infra_error(dict(kind='error', code='BACKEND_ERROR', message='invalid agent request')))
        self.assertFalse(infra_error(dict(kind='error', transport=True, code='AGENT_LOG_WRITE_FAILED')))
        failed = dict(status='FAILED', error=dict(code='WORKER_EXITED'))
        reloader = SimpleNamespace(reload=AsyncMock(side_effect=[failed, failed, dict(status='RELOADED')]))
        editor = SimpleNamespace(startup=SimpleNamespace(reloader=reloader), lease_ready=asyncio.Event())
        with patch('ars.agent_workflows_verified.driver.stage.asyncio.sleep', AsyncMock()) as sleep:
            self.assertEqual(asyncio.run(driver_editor.reload(self.fake, self.stage, editor, 'trial-'))['status'], 'RELOADED')
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [30, 120])
            with self.assertRaises(FrameworkError):  # the third failure since the last finished trial
                asyncio.run(driver_stage.infra_retry(self.fake, self.stage, 'trial outcome', 'feasibility trial: error'))
            invalid = dict(status='FAILED', error=dict(code='SCENE_INVALID', message='bad joint'))
            reloader.reload = AsyncMock(return_value=invalid)
            with self.assertRaises(RuntimeError) as raised:  # an invalid scene stays the run's error
                asyncio.run(driver_editor.reload(self.fake, self.stage, editor, 'trial-'))
            self.assertNotIsInstance(raised.exception, FrameworkError)
        self.assertEqual([b['attempt'] for b in self.bugs()], [1, 2, 3])
        # A worker reset in place keeps its lease: no scene_changed reconnect comes, so _reload sets lease_ready itself.
        reloader.reload = AsyncMock(return_value=dict(status='RELOADED', lease=dict(policy='kept')))
        editor.lease_ready.clear()
        asyncio.run(driver_editor.reload(self.fake, self.stage, editor, 'trial-', reuse=True))
        self.assertTrue(editor.lease_ready.is_set()); self.assertEqual(reloader.reload.await_args.kwargs, dict(origin='http', reuse=True))
        reloader.reload = AsyncMock(return_value=dict(status='RELOADED', lease=dict(policy='drop')))
        editor.lease_ready.clear()
        asyncio.run(driver_editor.reload(self.fake, self.stage, editor, 'trial-'))
        self.assertFalse(editor.lease_ready.is_set()); self.assertEqual(reloader.reload.await_args.kwargs, dict(origin='http'))
        # Agent backend: an infrastructure error resumes like a transport error; an agent-fault error stays terminal.
        backend = SimpleNamespace(emit=lambda *a, **k: None, name='codex', thread='thr', resume=AsyncMock(return_value=None))
        editor = Editor.__new__(Editor)
        stage = SimpleNamespace(**vars(self.stage), last_usage=None)
        stage.infra_retries, stage.framework = 0, []
        editor.stage, editor.pipeline, editor.prompts, editor.cwd = stage, self.fake, {}, self.root
        editor.transport_retries = {}
        editor.service, editor.send = SimpleNamespace(sessions={'s': SimpleNamespace(backend=backend)}), AsyncMock()
        flagged = dict(session='s', kind='error', code='BACKEND_ERROR', message='prompt flagged by the API')
        with patch('ars.agent_workflows_verified.driver.stage.asyncio.sleep', AsyncMock()):
            editor.events = [dict(flagged)]
            asyncio.run(editor.recover())
            self.assertEqual((stage.infra_retries, editor.events), (1, []))
            backend.resume.assert_awaited_once()
            stage.infra_retries, editor.events = driver_stage.INFRA_RETRIES, [dict(flagged)]
            with self.assertRaises(FrameworkError):
                asyncio.run(editor.recover())
            editor.events = [dict(session='s', kind='error', code='BACKEND_ERROR', message='invalid agent request')]
            with self.assertRaises(RuntimeError) as raised:
                asyncio.run(editor.recover())
            self.assertNotIsInstance(raised.exception, FrameworkError)
        stage.sample, stage.framework, editor.identity, editor.events = (lambda *a: None), [], None, []
        editor.event(dict(session='s', kind='error', code='AGENT_LOG_WRITE_FAILED', message='[Errno 13] denied: x'))
        self.assertEqual(editor.events, [])
        self.assertEqual(stage.framework, [dict(kind='agent log', reason='[Errno 13] denied: x', session='s')])

    def test_9_a_renderer_failure_is_a_framework_diagnostic(self):
        self.assertTrue(final.black({'cam': [[0., 0., 0.], [.5, 0., 0.]], 'top': [[0., 0., 0.]]}))
        self.assertFalse(final.black({'cam': [[0., 0., 0.]], 'top': [[0., .01, 0.]]}))  # dim, not black: the agent's light
        log = self.root / 'data/run/agent/session-1/tools.jsonl'
        log.parent.mkdir(parents=True)
        rows = [dict(tool='ars_recording_render', arguments=dict(renderer='mujoco'), status='completed', result={}),
                dict(tool='ars_recording_render', arguments=dict(renderer='nyx_reference'), status='failed',
                     result='video operation failed: worker exited')]
        log.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
        self.assertEqual(driver_seal.renderer_failure(None, self.stage), 'renderer failed: video operation failed: worker exited')
        with log.open('a', encoding='utf-8') as stream:  # a later ray-traced render completed: the renderer works
            stream.write(json.dumps(dict(tool='ars_recording_render', arguments={}, status='completed', result={})) + '\n')
        self.assertIsNone(driver_seal.renderer_failure(None, self.stage))
        profile = 'video-task'
        rows = [v for v in PASSING if v['id'] != 'VIS-09'] + [
            dict(id='VIS-09', target='scene', verdict='fail', framework_error=True, reason='renderer failed: black')]
        self.assertEqual(seal_warnings(profile, rows), [])

    def test_10_a_cpu_run_never_touches_cuda(self):
        pipe = SimpleNamespace(device='cpu')
        self.assertEqual(Pipeline.child_env(pipe), {'CUDA_VISIBLE_DEVICES': ''})
        self.assertEqual(Pipeline.child_env(SimpleNamespace(device='cuda:1')), {})
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), patch.object(ars, 'run_ars') as run:
            self.assertTrue(ars._lane(None, ['run'], 'cuda:0', None)[4])
            run.assert_not_called()  # a hidden GPU is never asked for
            run.return_value = (True, {}, '', '')
            self.assertIsNone(ars._lane(None, ['run'], 'cpu', None)[4])
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0'}), patch.object(ars, 'run_ars') as run:
            for text in ('Warp CUDA error 100: no CUDA-capable device is detected', 'Invalid device identifier: cuda:0'):
                run.return_value = (False, {'error': text}, '', '')
                self.assertIn('cuda:0 is not available on this host', ars._lane(None, ['run'], 'cuda:0', None)[4])
            run.return_value = (False, {'error': 'scene load failed: bad joint'}, '', '')
            self.assertFalse(ars._lane(None, ['run'], 'cuda:0', None)[4])
        absent = ars._unavailable('ARS-03', 'cuda:0', 'framework: cuda:0 is not available on this host')
        self.assertTrue(framework_error(absent))
        rows = session.Session('video-human-single').trial_start_rows([absent, dict(id='ARS-03', verdict='pass')], ran=None)
        self.assertFalse([r for r in rows if not framework_error(r)])  # nothing refuses the trial


if __name__ == '__main__':
    unittest.main()
