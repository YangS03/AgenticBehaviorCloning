"""Closed rollout failures remain reviewable and cannot claim task success."""
from contextlib import asynccontextmanager, redirect_stdout
import io
import json
import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch, AsyncMock

from ars.front.editor.episode import Episode
from ars.agent_workflows_verified.driver.run import STAGES, Pipeline
from ars.agent_workflows_verified.driver.editor import Editor
from ars.agent_workflows_verified.driver.stage import read, write
from ars.front.cli.main import main, pipeline_ports
from ars.base.contracts.agent import budgets
from ars.base.project.exec_file import read_exec_manifest
import test_exec_file
from test_trial import TrialEnd, sample
from driver_support import set_editor, set_stages


class PipelineOutcomes(unittest.IsolatedAsyncioTestCase):
    def make_pipeline(self, states, messages=0, policies=0):
        fixture = test_exec_file.ExecFileTests()
        fixture.setUp()
        inputs = fixture.root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Move the robot.\nRobots: fixture robot.')
        pipeline = Pipeline(inputs, fixture.root/'pipeline', ports=pipeline_ports(), episodes=len(states), stages=STAGES)
        results, self.collected = [], []
        for i, state in enumerate(states):
            run, outcome, _ = fixture.episode(i, state)
            outcome['reason'] = 'goal' if state == 'succeeded' else state + ':fixture'
            outcome['usage'].update(teacher_messages=messages, policy_writes=policies)
            path = run/f'episode-{i}-outcome.json'
            write(path, outcome)
            results.append(dict(run_dir=str(run), outcome=outcome, outcome_path=str(path)))

        async def recon(run, stage):
            return dict(task={}, cwd=str(fixture.root), scene=str(fixture.scene))

        async def seal(run, stage):
            return dict(scene=str(fixture.scene), plan_id=fixture.plan_id, scene_file_id=fixture.scene_id)

        @asynccontextmanager
        async def editor(run, stage, scene, cwd, **kwargs):
            async def rollout(task):
                self.collected.append(task['seed'])
                result = results[task['seed']]
                stage.outcomes.append(result)
                return result
            async def start(tier):return 1
            async def handoff(session, prompt, report):
                write(report, dict(findings=[]))
            yield SimpleNamespace(rollout=rollout, start=start, handoff=handoff, directory=fixture.root/'review')

        set_stages(self, pipeline, recon=recon, seal=seal)
        set_editor(self, editor)
        return pipeline, results

    async def test_outcome_states_review_archive_and_exit(self):
        for states, expected in [(['succeeded'], 'succeeded'), (['failed'], 'failed'),
                (['budget'], 'budget'), (['error'], 'failed'),
                (['succeeded', 'failed'], 'partial'), (['succeeded', 'budget', 'error'], 'partial'),
                (['failed', 'budget'], 'budget')]:
            with self.subTest(states=states):
                pipeline, results = self.make_pipeline(states)
                summary = await pipeline.run()
                for stage in ('episodes', 'review', 'assemble'):
                    self.assertEqual(summary['stages'][stage]['state'], 'succeeded', summary)
                archive = read_exec_manifest(summary['stages']['assemble']['result']['exec_file'])
                self.assertEqual([e['outcome'] for e in archive['episodes']], [r['outcome'] for r in results])
                self.assertTrue(all(Path(r['run_dir'], 'leak_flags.json').is_file() for r in results))
                self.assertEqual([f['reason'] for f in summary['failures']],
                                 [r['outcome']['reason'] for r in results if r['outcome']['state'] != 'succeeded'])
                self.assertEqual(summary['state'], expected)
                self.assertEqual(read(pipeline.summary_path), summary)
                with patch('ars.agent_workflows_verified.driver.run.run', return_value=summary), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(['pipeline', 'run', '--input', str(pipeline.inputs),
                        '--out', str(pipeline.out)]), 0 if expected == 'succeeded' else 1)
                resumed = await pipeline.run()
                self.assertEqual(resumed['state'], expected)
                self.assertEqual(resumed['failures'], summary['failures'])

    async def test_a_repeated_run_collects_only_the_episodes_that_did_not_succeed(self):
        pipeline, results = self.make_pipeline(['succeeded', 'failed'])
        await pipeline.run()
        results[1]['outcome'] = dict(results[1]['outcome'], state='succeeded', reason='goal')
        write(Path(results[1]['outcome_path']), results[1]['outcome'])
        self.assertEqual((await pipeline.run())['state'], 'succeeded')
        self.assertEqual(self.collected, [0, 1, 1])
        await pipeline.run()
        self.assertEqual(self.collected, [0, 1, 1])

    async def test_independence_requires_success_and_no_teacher_intervention(self):
        for state, messages, policies, independent in [('succeeded', 0, 0, True),
                ('succeeded', 0, 1, False), ('succeeded', 1, 0, False),
                ('succeeded', 1, 1, False), ('failed', 0, 0, False)]:
            with self.subTest(state=state, messages=messages, policies=policies):
                pipeline, _ = self.make_pipeline([state], messages, policies)
                summary = await pipeline.run()
                result = summary['stages']['episodes']['result']['episodes'][0]
                self.assertEqual(result['independent'], independent)
                self.assertEqual(result['outcome']['usage']['teacher_messages'], messages)
                self.assertEqual(result['outcome']['usage']['policy_writes'], policies)

    def test_policy_counter_counts_only_teacher_pending_writes(self):
        episode = Episode(None, pause=None, broadcast=None)
        episode.active = True
        episode.counts = dict(teacher_messages=0, teacher_characters=0, policy_writes=0)
        for source, state in [('student', 'pending'), ('user', 'applied'), ('teacher', 'applied')]:
            episode.event(dict(kind='policy', state=state, source=source))
        self.assertEqual(episode.counts['policy_writes'], 0)
        episode.event(dict(kind='policy', state='pending', source='teacher'))
        self.assertEqual(episode.counts['policy_writes'], 1)


class EpisodeFinalization(unittest.IsolatedAsyncioTestCase):
    async def test_finalization_cancel_error_and_duplicate(self):
        for mode in ('cancel', 'pause_error', 'stop_error', 'normal'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                entered, release = asyncio.Event(), asyncio.Event()
                async def pause(sample):
                    entered.set()
                    await release.wait()
                    if mode == 'pause_error':raise RuntimeError('pause failed')
                async def broadcast(event):pass
                episode = Episode(None, pause=pause, broadcast=broadcast)
                if mode == 'stop_error':
                    async def interrupt(number, *, if_running=False):pass
                    async def stop(number):raise RuntimeError('stop failed')
                    episode.agents = SimpleNamespace(running=lambda: [SimpleNamespace(number=1)],
                        interrupt=interrupt, stop=stop)
                episode.directory, episode.id = Path(directory), 'neutral'
                (episode.directory/'episode-neutral-task.json').write_text('{}', encoding='utf-8')  # outcome task_sha256
                episode.active, episode.sample, episode.watch = True, None, TrialEnd(episode, [sample(7)])
                first = asyncio.create_task(episode.finish('succeeded', 'goal', {'step': 7}, {'sim_steps': 7}))
                await entered.wait()
                duplicate = asyncio.create_task(episode.finish('budget', 'budget:tokens', None, {}))
                if mode == 'cancel':
                    first.cancel()
                    with self.assertRaises(asyncio.CancelledError):await first
                    persisted = (episode.directory/'episode-neutral-outcome.json').is_file()
                else:
                    release.set()
                    await first
                release.set()
                await duplicate
                if mode == 'cancel':self.assertTrue(persisted)
                record = read(episode.directory/'episode-neutral-outcome.json')
                self.assertEqual(record['coord'], {'step': 7})
                self.assertEqual(record['usage'], {'sim_steps': 7})
                self.assertNotIn('budget:', record['reason'])
                # the worker decided success: finalisation errors are kept aside, never turned into an error state
                self.assertEqual((record['state'], record['reason']), ('succeeded', 'goal'))
                errors = dict(normal=None, cancel=['finalization cancelled'], pause_error=['pause failed'],
                              stop_error=['stop failed'])[mode]
                self.assertEqual(record.get('finalization_errors'), errors)

    async def test_budget_cancels_rollout_waiter_and_close_collects_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            entered, release, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
            async def pause(sample):
                entered.set()
                await release.wait()
            episode = Episode(None, pause=pause, broadcast=AsyncMock())
            episode.directory, episode.id = Path(directory), 'neutral'
            episode.sample, episode.active, episode.watch = None, True, TrialEnd(episode, [sample(7)])
            episode.runner = asyncio.create_task(episode.finish('succeeded', 'goal', {'step': 7}, {}))
            await entered.wait()
            editor = object.__new__(Editor)
            editor.events = []
            editor.startup = SimpleNamespace(episode=episode, owner=None)
            editor.directory = editor.cwd = Path(directory)
            editor.start = AsyncMock(return_value=1)
            editor.send = AsyncMock()
            editor.pipeline = SimpleNamespace(task_text='Move object')
            editor.stage = SimpleNamespace(reason='budget:tokens', blocked=None, outcomes=[],
                sample=lambda *args: None, services={})
            editor.service = SimpleNamespace(log=SimpleNamespace(listeners=set()))
            editor.identity = 'neutral'
            editor.runner = SimpleNamespace(cleanup=episode.close)
            with patch('ars.agent_workflows_verified.driver.editor.start_episode', new=AsyncMock(side_effect=lambda *args: started.set())):
                waiter = asyncio.create_task(editor.rollout({}, trial_prompt=lambda _: 'Move object'))
                await started.wait()
                editor.send.assert_not_awaited()
                waiter.cancel()
                with self.assertRaises(asyncio.CancelledError):await waiter
            self.assertFalse(episode.runner.cancelled())
            release.set()
            await editor.close()
            self.assertEqual(len(editor.stage.outcomes), 1)
            result = editor.stage.outcomes[0]
            self.assertEqual(read(result['outcome_path']), result['outcome'])
            self.assertEqual(result['outcome']['state'], 'succeeded')

    async def test_blocked_close_stops_idle_and_busy_sessions(self):
        """A blocked stage stops every running session; only one in a turn is interrupted (CodexBackend refuses an
        idle one)."""
        with tempfile.TemporaryDirectory() as directory:
            sessions = {1: SimpleNamespace(number=1, backend=SimpleNamespace(turn=None)),
                        2: SimpleNamespace(number=2, backend=SimpleNamespace(turn='turn'))}
            interrupted, stopped = [], []
            async def interrupt(number, *, if_running=False):
                if sessions[number].backend.turn is None:
                    if not if_running:raise RuntimeError('no turn is running')
                    return
                interrupted.append(number)
            async def stop(number):stopped.append(number)
            editor = object.__new__(Editor)
            editor.startup = SimpleNamespace(episode=SimpleNamespace(active=False, outcome=None), owner=None)
            editor.directory = Path(directory)
            editor.stage = SimpleNamespace(reason=None, blocked=dict(reason='fixture'), outcomes=[],
                                           sample=lambda *args: None, services={})
            editor.service = SimpleNamespace(running=lambda: [sessions[n] for n in sorted(sessions) if n not in stopped],
                                             interrupt=interrupt, stop=stop, log=SimpleNamespace(listeners=set()))
            editor.identity = 'neutral'
            editor.runner = SimpleNamespace(cleanup=AsyncMock())
            await editor.close()
            self.assertEqual((interrupted, stopped), ([2], [1, 2]))

    async def test_shared_budget_ends_preserved_recon_and_closes_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            inputs=root/'inputs';inputs.mkdir()
            (inputs/'task.md').write_text('Move the robot.\nRobots: fixture robot.')
            pipeline=Pipeline(inputs,root/'run',ports=pipeline_ports())
            (root/'budget.json').write_text(json.dumps({'stages':{'recon':{'tokens':10}}}))
            pipeline.limits=budgets.resolve(root/'budget.json')
            backend=SimpleNamespace(thread='same-thread',turn='trial-turn',usage={'input':20,'output':9})
            session=SimpleNamespace(number=1,backend=backend)
            closed=[];editors=[]
            backend.closed=False
            async def interrupt(number,**kwargs):backend.turn=None
            async def close_service():
                backend.closed=True
                closed.append(True)
            service=SimpleNamespace(sessions={1:session},running=lambda:[] if backend.closed else [session],interrupt=interrupt,
                close=close_service,log=SimpleNamespace(listeners=set()))
            async def operation(run, stage):
                editor=Editor(pipeline,stage,root/'scene.json',root)
                editors.append(editor)
                editor.directory=stage.root
                editor.lease_ready.set()
                editor.service=service
                stage.services[editor.identity]=service
                episode=Episode(None,pause=AsyncMock(),broadcast=AsyncMock(),agents=service)
                episode.id='budget-trial';episode.directory=stage.root;episode.watch=TrialEnd(episode,[sample(9)])
                episode.sample={'worker_session_id':'worker','generation':0,'step':9}
                episode.usage=lambda:{'tokens':{'1':3},'sim_steps':9}
                async def start(task,**kwargs):
                    episode.preserve_sessions=kwargs['preserve_sessions']
                    episode.active=True
                    async def run():
                        while episode.active:await asyncio.sleep(.01)
                    episode.runner=asyncio.create_task(run())
                episode.start=start
                async def send(*args,**kwargs):backend.usage['output']=10
                service.send=send
                editor.startup=SimpleNamespace(episode=episode,owner=None)
                async def cleanup():
                    await episode.close()
                    await service.close()
                editor.runner=SimpleNamespace(cleanup=cleanup)
                try:await editor.rollout({'budgets':{'tokens':20_000_000}},session=1,trial_prompt=lambda _: 'Control the robot.')
                finally:await editor.close()
            self.assertFalse(await pipeline.stage('recon',operation))
            record=read(pipeline.out/'stages/recon.json')
            self.assertEqual(record['state'],'budget')
            self.assertEqual(record['usage']['tokens'],10)  # output only
            self.assertEqual(len(record['outcomes']),1)
            outcome=read(record['outcomes'][0]['outcome_path'])
            self.assertEqual(outcome['state'],'budget')
            self.assertEqual(outcome['coord']['step'],9)
            self.assertEqual(outcome['usage']['tokens'],{'1':3})
            self.assertEqual(closed,[True])
            self.assertTrue(backend.closed)
            self.assertTrue(editors[0].startup.episode.runner.done())
            self.assertTrue(editors[0].cleanup_task.done())
            self.assertEqual(record['outcomes'][0]['outcome'],outcome)
            self.assertIsNone(backend.turn)
            self.assertEqual(backend.thread,'same-thread')
