from ars.base.contracts.agent.usage import Outages
from ars.front.cli.main import pipeline_ports
import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
import unittest.mock
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from contextlib import asynccontextmanager

from ars.agent_workflows_verified.driver.stage import BudgetLimit, Stage, read, write
from ars.agent_workflows_verified.driver.editor import Editor
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.base.contracts.agent import budgets
from ars.agent_workflows_verified.driver import seal as driver_seal
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.driver import run as driver_run
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow


RECON_TOKENS = budgets.DEFAULTS['stages']['recon']['tokens']
EPISODE_TOKENS = budgets.DEFAULTS['episode']['tokens']


def budget_limits(root, **sections):
    """budgets.resolve() with a budget file holding `sections`."""
    path = Path(root)/'budget.json'
    write(path, sections)
    return budgets.resolve(path)


class PipelineStages(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='pipeline-unit-', dir=os.environ['ARS_TEST_TMP']))
        inputs = self.root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Move the robot.\nRobots: fixture robot.', encoding='utf-8')
        self.pipeline = Pipeline(inputs, self.root/'run', ports=pipeline_ports())

    def test_replay_records_stay_frozen_during_final_render(self):
        from ars.agent_workflows_verified.flows.real2sim.replay import replay_records
        from ars.agent_workflows_verified.driver.stage import verify_records as verify_replay_records
        root = self.root
        trial = {key + '_path': root / path for key, path in (
            ('task', 'task.json'), ('outcome', 'outcome.json'), ('replay', 'run.json'), ('comparisons', 'pairs/index.json'))}
        for path in trial.values():write(path, {})
        write(trial['replay_path'], dict(samples=dict(file='samples.npz')))
        mask, samples, video = root/'evidence/final/mask.png', root/'samples.npz', root/'evidence/video.json'
        write(video, dict(comparisons=[dict(mask=dict(path='evidence/final/mask.png'))]))
        for path in (mask, samples):write(path, 0)
        snapshot = replay_records(root, trial)
        write(root/'evidence/final/final_render.json', {})
        verify_replay_records(*snapshot)
        for path in (mask, samples, video, root/'pairs/extra.png'):
            with self.subTest(path=path):
                original = path.read_bytes() if path.exists() else None
                write(path, 'changed')
                with self.assertRaises(RuntimeError) as error:verify_replay_records(*snapshot)
                self.assertEqual(str(error.exception), f'replay records changed: {path}')
                if original is not None:path.write_bytes(original)

    async def test_seal_renders_and_commits_the_final_video(self):
        """The seal gate's final video (agent_workflows_verified/scene_tools/final_video.py): rendered by the driver with `ars render-final`
        at the scene HEAD, committed under evidence/final/video/, kept while samples and look are unchanged; a failed
        render is a framework error that leaves the scene as committed; a cpu run renders nothing."""
        import subprocess
        from ars.agent_workflows_verified.driver.stage import digest
        from ars.agent_workflows_verified.scene_tools import final_video
        scene = self.root/'scene'
        scene.mkdir()
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        write(scene/'scene.json', {})
        repo = self.pipeline.ports.SceneRepo.open(scene/'scene.json')
        repo.commit('seed', {})
        samples = self.root/'episode-1-samples.npz'
        samples.write_bytes(b'samples')
        trial = dict(samples_path=str(samples), binding=dict(commit=repo.head()))
        calls = []

        async def command(*args):
            calls.append(args)
            out = Path(args[args.index('--out')+1])
            out.mkdir(parents=True)
            (out/'cam.mp4').write_bytes(b'video')
            write(out/'cam.mp4.json', dict(video=str(out/'cam.mp4'), samples=str(samples), scene=str(out/'clone/scene.json'),
                                           samples_sha256=digest(samples), provenance=dict(source=str(out/'clone/scene.json'))))
            write(out/'final_video.json', dict(schema=final_video.SCHEMA, samples_sha256=digest(samples),
                                               scene_commit=args[args.index('--commit')+1]))
        stage = SimpleNamespace(root=self.root/'stage', command=command, early_final=None)
        self.pipeline.device = 'cuda:0'
        self.pipeline.framework_bug = bugs = unittest.mock.Mock()
        rendered = repo.head()
        self.assertIsNone(await driver_seal.final_video(self.pipeline, stage, scene, trial))
        self.assertEqual(calls[0][:2], ('-m', 'ars'))
        self.assertEqual((calls[0][2], calls[0][calls[0].index('--commit')+1]), ('render-final', rendered))
        self.assertNotEqual(repo.head(), rendered)
        self.assertFalse(repo.dirty())
        self.assertEqual(sorted(repo.git('ls-files', final_video.DIR).splitlines()),
                         [final_video.DIR+name for name in ('cam.mp4', 'cam.mp4.json', 'final_video.json')])
        self.assertEqual(trial['binding']['commit'], repo.head())
        # The committed summaries name scene files only, so the seal packages them (GEN-06).
        from ars.base.contracts.scene.repo import package_errors
        summary = read(scene/final_video.DIR/'cam.mp4.json')
        self.assertEqual((summary['video'], summary['samples'], summary['scene'], summary['provenance']['source']),
                         (final_video.DIR+'cam.mp4', None, 'scene.json', 'scene.json'))
        self.assertEqual(package_errors(scene, {}, repo.git('ls-files').splitlines()), [])
        self.assertIsNone(await driver_seal.final_video(self.pipeline, stage, scene, trial))  # same samples and look: kept
        self.assertEqual(len(calls), 1)
        write(scene/'evidence/look/lid.json', {})  # a look change renders again
        repo.commit('look', {})
        self.assertIsNone(await driver_seal.final_video(self.pipeline, stage, scene, trial))
        self.assertEqual(len(calls), 2)
        write(scene/'evidence/look/lid.json', {'rgba': 1})
        repo.commit('look 2', {})
        head = repo.head()

        async def broken(*args):
            write(scene/final_video.DIR/'partial.mp4', 0)
            raise RuntimeError('command exited 1')
        stage.command = broken
        reason = await driver_seal.final_video(self.pipeline, stage, scene, trial)
        self.assertTrue(reason.startswith('final video render failed: RuntimeError'), reason)
        self.assertEqual((repo.head(), bool(repo.dirty())), (head, False))
        self.assertEqual(bugs.call_args[0][1], 'final video')
        self.pipeline.device = 'cpu'
        self.assertIn('no GPU', await driver_seal.final_video(self.pipeline, stage, scene, trial))

    async def test_final_video_starts_at_the_trial_success(self):
        """start_final_video renders at the success HEAD while the agent's turn runs; the seal awaits that render when
        only record files (RECORD_CHANGES) changed since, and stops it and renders again after a look change."""
        import subprocess
        from ars.agent_workflows_verified.driver.stage import digest
        from ars.agent_workflows_verified.scene_tools import final_video
        scene = self.root/'scene'
        scene.mkdir()
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        write(scene/'scene.json', {})
        repo = self.pipeline.ports.SceneRepo.open(scene/'scene.json')
        repo.commit('seed', {})
        samples = self.root/'episode-1-samples.npz'
        samples.write_bytes(b'samples')
        trial = dict(samples_path=str(samples), binding=dict(commit=repo.head()))
        calls, gate = [], asyncio.Event()

        async def command(*args):
            calls.append(args[args.index('--commit')+1])
            await gate.wait()
            out = Path(args[args.index('--out')+1])
            out.mkdir(parents=True)
            (out/'cam.mp4').write_bytes(b'video')
            write(out/'final_video.json', dict(schema=final_video.SCHEMA, samples_sha256=digest(samples),
                                               scene_commit=args[args.index('--commit')+1]))
        stage = SimpleNamespace(root=self.root/'stage', command=command, early_final=None)
        self.pipeline.device = 'cuda:0'
        self.pipeline.profile = dict(self.pipeline.profile, trial='agent')
        self.pipeline.framework_bug = unittest.mock.Mock()
        success = repo.head()
        driver_seal.start_final_video(self.pipeline, stage, scene, trial)
        await asyncio.sleep(0)
        self.assertEqual(calls, [success])  # rendering while the agent finalizes
        write(scene/'log.md', 'trial notes')  # a record file only
        repo.commit('log', {})
        gate.set()
        self.assertIsNone(await driver_seal.final_video(self.pipeline, stage, scene, trial))
        self.assertEqual(calls, [success])  # the early render was used
        self.assertEqual(read(scene/final_video.RECORD)['scene_commit'], success)
        self.assertIsNone(stage.early_final)

        gate.clear()
        samples.write_bytes(b'samples 2')  # a new success whose look then changes
        success = repo.head()
        driver_seal.start_final_video(self.pipeline, stage, scene, trial)
        await asyncio.sleep(0)
        early = stage.early_final['task']
        write(scene/'evidence/look/lid.json', {})
        repo.commit('look', {})
        gate.set()
        self.assertIsNone(await driver_seal.final_video(self.pipeline, stage, scene, trial))
        self.assertTrue(early.cancelled())
        self.assertEqual(calls[1:], [success, repo.git('rev-parse', 'HEAD~1').strip()])  # stopped, then the look
        self.pipeline.framework_bug.assert_not_called()

    def test_render_final_finds_the_trial_samples_of_a_cleaned_run(self):
        """`ars render-final <run>` (final_video.run_inputs): the pipeline record names the scene, commit and trial; when
        run cleanup removed the step data, the copy the scene committed under evidence/final/ is used."""
        from ars.agent_workflows_verified.scene_tools import final_video
        log_dir = self.root/'out'/'recon'/'abc'
        samples = log_dir/'data'/'episode-1-samples.npz'
        write(self.root/'out'/'stages'/'recon.json', dict(log_dir=str(log_dir), result=dict(
            commit='c'*40, trial=dict(samples_path=str(samples)))))
        committed = log_dir/'workspace'/'scene'/'evidence'/'final'/samples.name
        committed.parent.mkdir(parents=True)
        committed.write_bytes(b'samples')
        self.assertEqual(final_video.run_inputs(self.root), (log_dir/'workspace'/'scene', 'c'*40, committed))
        samples.parent.mkdir(parents=True)
        samples.write_bytes(b'samples')
        self.assertEqual(final_video.run_inputs(self.root/'out')[2], samples)

    def test_render_final_record_names_no_host_path(self):
        import contextlib
        import io
        import subprocess
        from pathlib import PureWindowsPath
        from ars.agent_workflows_verified.scene_tools import final_video
        scene = self.root/'scene'
        scene.mkdir()
        subprocess.run(['git', 'init', '-q', str(scene)], check=True)
        write(scene/'scene.json', {})
        repo = self.pipeline.ports.SceneRepo.open(scene/'scene.json')
        repo.commit('seed', {})
        samples = self.root/'samples.npz'
        samples.write_bytes(b'samples')

        def render(scene_json, samples, out, **options):
            record = dict(schema=final_video.SCHEMA, renderer='nyx_fast', wall_s=1.0, tile=None, scene_commit=options['commit'],
                          videos=[dict(camera='cam', video='cam.mp4', summary='cam.mp4.json')])
            (out/'final_video.json').write_text(json.dumps(record, indent=1), encoding='utf-8')
            return record
        out, printed = self.root/'render', io.StringIO()
        with patch.object(final_video, 'render', render), contextlib.redirect_stdout(printed):
            final_video.main([str(scene), '--samples', str(samples), '--samples-sha256', final_video._sha256(samples),
                              '--out', str(out)], render_recording=None,
                             video_writer=None)
        record = read(out/'final_video.json')
        self.assertEqual(record['scene_commit'], repo.head())
        self.assertFalse({'run', 'scene_repository'} & set(record))
        self.assertEqual([v for v in json.dumps(record).split('"') if Path(v).is_absolute() or PureWindowsPath(v).drive], [])
        self.assertEqual(json.loads(printed.getvalue())['scene_repository'], str(scene))

    async def test_build_is_bounded_by_stage_cap(self):
        calls = []
        async def operation(run, stage):
            workspace = stage.root/'workspace'
            workspace.mkdir()
            path = workspace/'handoff.json'
            editor = Editor(self.pipeline, stage, workspace/'scene.json', workspace)
            editor.lease_ready.set()
            backend = SimpleNamespace(thread='build', turn=None, usage={'input': 0, 'output': 0})
            session = SimpleNamespace(number=7, backend=backend)
            async def send(text, *, session):
                calls.append(text)
                backend.usage['output'] += RECON_TOKENS*3//5 if len(calls) == 1 else RECON_TOKENS*2//5
                if len(calls) == 2:write(path, {'plan_id': 'ready'})
                editor.event({'kind': 'done', 'session': session, 'status': 'completed'})
            editor.service = SimpleNamespace(send=send, running=lambda: [session])
            stage.services[editor.identity] = editor.service
            return await editor.build_handoff(7, 'build', path)
        self.assertFalse(await self.pipeline.stage('recon', operation))
        self.assertEqual(len(calls), 2)
        marker = read(self.pipeline.out/'stages/recon.json')
        self.assertEqual(marker['state'], 'budget')
        self.assertEqual(marker['reason'], f'budget:tokens: used={RECON_TOKENS} cap={RECON_TOKENS}; '
                         f'limit stages.recon.tokens={RECON_TOKENS} (set in src/ars/base/contracts/agent/budgets.json)')

    async def test_continue_turns_without_progress_end_as_stalled(self):
        calls = []
        async def operation(run, stage):
            workspace = stage.root/'workspace'
            workspace.mkdir()
            editor = Editor(self.pipeline, stage, workspace/'scene.json', workspace)
            editor.directory = stage.root/'run'
            tools = editor.directory/'agent/session-007/tools.jsonl'
            tools.parent.mkdir(parents=True)
            editor.lease_ready.set()
            def call(tool, step):
                with tools.open('a', encoding='utf-8') as file:
                    file.write(json.dumps(dict(tool=tool, status='completed', before=dict(generation=0, step=0),
                                               after=dict(generation=0, step=step)))+'\n')
            async def send(text, *, session):
                calls.append(text)
                if len(calls) == 2:write(workspace/'notes.json', {'step': 1})
                if len(calls) == 3:call('ars_step', 5)
                if len(calls) == 4:call('ars_scene', 0)
                editor.event({'kind': 'done', 'session': session, 'status': 'completed'})
            editor.service = SimpleNamespace(send=send, running=lambda: [])
            return await editor.build_handoff(7, 'build', workspace/'handoff.json')
        self.assertFalse(await self.pipeline.stage('recon', operation))
        self.assertEqual(len(calls), 5)
        self.assertIn('handoff.blocked.json', calls[1])
        marker = read(self.pipeline.out/'stages/recon.json')
        self.assertEqual((marker['state'], marker['reason']), ('failed', 'stalled: 2 continue turns without progress'))

    def test_command_log_has_start_and_end_lines(self):
        # The minutes after the session (packing) showed no time in commands.log: each command now brackets its output.
        stage = Stage(self.root, 'recon', None)
        asyncio.run(stage.command('-c', 'print("packed")'))
        lines = (self.root/'commands.log').read_text(encoding='utf-8').splitlines()
        self.assertRegex(lines[0], r'^== \S+ start: -c print\("packed"\)$')
        self.assertEqual(lines[1], 'packed')
        self.assertRegex(lines[2], r'^== \S+ end: exit 0 after \d+\.\d s$')

    def test_only_output_tokens_count(self):
        stage = Stage(self.root, 'recon', None)
        backend = SimpleNamespace(thread='t', turn=None, usage={'input': 1000, 'cached_input': 900, 'output': 10})
        stage.services['e'] = SimpleNamespace(running=lambda: [SimpleNamespace(number=1, backend=backend)])
        self.assertEqual(stage.usage() | {'wall_s': 0}, dict(wall_s=0, outage_s=0, outages=0, tokens=10, turns=0, input=1000, cached_input=900, output=10))
        backend.usage.update(input=10**9, cached_input=10**9)
        self.assertEqual(stage.usage()['tokens'], 10)  # input, cached or not, never counts

    @patch('ars.agent_workflows_verified.driver.stage.time', new=SimpleNamespace(monotonic=lambda: 100_000.))
    def test_long_recon_ignores_wall_time_but_enforces_tokens(self):
        for name in ('recon', 'episodes', 'review'):
            with self.subTest(stage=name):
                stage = Stage(self.root, name, None, budget_limits(self.root, stages={name: {'tokens': 10}}))
                stage.started -= 100_000
                backend = SimpleNamespace(thread='t', turn=None, usage={'input': 1000, 'cached_input': 900, 'output': 9})
                stage.services['e'] = SimpleNamespace(running=lambda: [SimpleNamespace(number=1, backend=backend)])
                stage.check()
                self.assertEqual(stage.usage()['wall_s'], 100_000)
                self.assertNotIn('wall_s', stage.caps)
                backend.usage['output'] = 10
                with self.assertRaisesRegex(BudgetLimit, rf'budget:tokens: used=10 cap=10; limit stages\.{name}\.tokens=10 \(set in .*budget\.json\)'):
                    stage.check()
        for name in ('seal', 'assemble'):
            stage = Stage(self.root, name, None)
            stage.started -= 1801
            with self.assertRaisesRegex(BudgetLimit, 'budget:wall_s'):
                stage.check()

    async def test_recon_budget_above_the_defaults_is_never_truncated(self):
        """A budget file with recon 1M output tokens: the stage cap, the trial task, its episode start (as at a restart,
        with the remaining tokens above the recon default), the delivery task check and the bound-trial check keep it."""
        from ars.base.tasks.definition import load_task
        from ars.front.editor.episode import Episode
        from ars.agent_workflows_verified.checks.task import PROBE
        import hashlib
        import subprocess
        import sys
        self.assertLess(RECON_TOKENS, 1_000_000)
        self.pipeline.limits = budget_limits(self.root, stages={'recon': {'tokens': 1_000_000}})
        stage = Stage(self.root, 'recon', None, self.pipeline.limits)
        self.assertEqual(stage.caps, {'tokens': 1_000_000, 'turns': 2000})
        # A real scene: Goal.check reads bodies, objects and robots to name what a Goal may reference.
        scene = self.root/'budget-scene.json'
        write(scene, {'schema_version': 1, 'bodies': [{'name': 'item', 'position': [0, 0, .1], 'half_extents': [.05, .05, .05]}]})
        raw = dict(schema='ars.task.v2', name='budget_case', scene=str(scene), scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
                   goal={'kind':'body_axis','subject':'item','index':0,'lower':0,'upper':1}, max_steps=10,
                   terminate_on_success=True, instructions=['fixture'], text='fixture', roles=[{'role':'teacher','tier':1}])
        trial = driver_trial.task(self.pipeline, raw, scene, recon_tokens=stage.caps['tokens']-300_000)
        self.assertEqual(trial['budgets']['tokens'], 700_000)
        self.assertEqual(driver_trial.task(self.pipeline, {**raw, 'budgets': {'tokens': 25_000}}, scene, recon_tokens=700_000)['budgets']['tokens'], 25_000)
        self.assertEqual(driver_trial.task(self.pipeline, raw, scene)['budgets']['tokens'], EPISODE_TOKENS)
        task_path = self.root/'budget-task.json'
        write(task_path, trial)
        self.assertEqual(load_task(task_path).budgets.tokens, 700_000)
        write(self.root/'agent-task.json', raw)
        session = SimpleNamespace(number=7, access=SimpleNamespace(tier=1), backend=SimpleNamespace(thread='same', turn=None, usage={}))
        agents = SimpleNamespace(sessions={7:session},log=SimpleNamespace(listeners=set()))
        startup = SimpleNamespace(status='READY',context=SimpleNamespace(path=self.root),config=scene,owner=SimpleNamespace(access={}))
        episode = Episode(startup,pause=AsyncMock(),broadcast=AsyncMock(),agents=agents)
        sent = []
        def exchange(kind, command=None, payload=None):
            sent.append(payload)
            return {'status':'READY','data':{'slice_steps':1,'sample':{'step':0}}}
        worker = SimpleNamespace(exchange=exchange)
        with patch('ars.front.editor.episode.WorkerClient',return_value=worker), patch.object(episode,'run',new=AsyncMock()):
            await episode.start(trial,preserve_sessions=(7,))
            await episode.runner
        from ars.app.evaluation.trial import Trial
        limits = Trial(sent[-1]['trial'], 60).evaluator.budgets  # the worker's trial of this start
        self.assertEqual(limits.tokens,700_000)
        self.assertFalse(limits.exhausted({'tokens':{'7':600_000}}))
        self.assertEqual(limits.exhausted({'tokens':{'7':700_000}}),'tokens')
        # The delivery check builds and loads the trial task from env.json trial_budgets, as the driver writes them.
        request = dict(operation='task', task=str(self.root/'agent-task.json'), scene=str(scene), text='fixture', plan_id=None,
                       trial_budgets=dict(budgets.section(self.pipeline.limits, 'episode'), tokens=stage.caps['tokens']),
                       output=str(self.root/'pre-trial-task.json'))
        done = subprocess.run([sys.executable, '-B', '-c', PROBE], input=json.dumps(request), capture_output=True, text=True)
        self.assertEqual(json.loads(done.stdout)['errors'], [], done.stderr)
        self.assertEqual(read(self.root/'pre-trial-task.json')['budgets']['tokens'], 1_000_000)

    async def test_finished_marker_skips_stage_after_restart(self):
        calls = []
        async def operation(run, stage):
            calls.append(stage.name)
            return dict(artifact='saved')
        self.assertTrue(await self.pipeline.stage('recon', operation))
        original = (self.pipeline.out/'stages/recon.json').read_bytes()
        resumed = Pipeline(self.pipeline.inputs, self.pipeline.out, ports=pipeline_ports())
        self.assertTrue(await resumed.stage('recon', operation))
        self.assertEqual(calls, ['recon'])
        self.assertEqual((resumed.out/'stages/recon.json').read_bytes(), original)

    async def test_caps_end_stage_as_budget(self):
        for key in ('tokens', 'turns'):
            with self.subTest(key=key):
                closed = asyncio.Event()
                self.pipeline.limits = budget_limits(self.root, stages={'recon': {key: 1}})
                async def operation(run, stage):
                    try:
                        if key == 'tokens':stage.tokens['fake'] = 1
                        if key == 'turns':stage.turns.add('fake')
                        await asyncio.Event().wait()
                    finally:closed.set()
                self.assertFalse(await self.pipeline.stage('recon', operation))
                marker = read(self.pipeline.out/'stages/recon.json')
                self.assertEqual(marker['state'], 'budget')
                self.assertIn(f'budget:{key}: used=1 cap=1; limit stages.recon.{key}=1 (set in {self.root/"budget.json"})', marker['reason'])
                self.assertTrue(closed.is_set())

    async def test_blocked_handoff_interrupts_within_one_watch_tick(self):
        for completed in (False, True):
            with self.subTest(turn_completed=completed):
                blocked = dict(status='blocked', ready_for_trial=False,
                    required_environment_changes=['Restore scene writes.'],
                    remaining_dependencies=['Matching sim shots.'])
                if completed:blocked['reason'] = 'Missing build interface'
                checks = []
                calls = []

                async def operation(run, stage):
                    workspace = stage.root/'workspace'
                    workspace.mkdir()
                    editor = Editor(self.pipeline, stage, workspace/'scene.json', workspace)
                    editor.lease_ready.set()

                    class FakeBackend:
                        active, turn = True, None
                        async def send(self, text, session):
                            calls.append('send')
                            write(workspace/'handoff.blocked.json', blocked)
                            # A completed turn leaves the session idle; otherwise it is still in its turn.
                            if completed:editor.completed.add(session)
                            else:self.turn = 'recon-turn'
                        async def interrupt(self, session, *, if_running=False):
                            # As AgentTerminalService.interrupt: if_running skips a session without a turn.
                            if if_running and self.turn is None:return
                            calls.append('interrupt')
                        async def close(self, session):
                            calls.append('close')
                            self.active = False

                    backend = FakeBackend()
                    session = SimpleNamespace(number=1, backend=backend)
                    editor.service = SimpleNamespace(send=backend.send, interrupt=backend.interrupt,
                        stop=backend.close, running=lambda: [session] if backend.active else [],
                        log=SimpleNamespace(listeners={editor.event}))
                    editor.startup = SimpleNamespace(episode=SimpleNamespace(active=False, outcome=None), owner=None)
                    editor.runner = SimpleNamespace(cleanup=AsyncMock())
                    check = stage.check
                    def count_check():
                        if backend.active and (workspace/'handoff.blocked.json').is_file():checks.append('tick')
                        check()
                    stage.check = count_check
                    try:
                        await editor.handoff(1, 'Reconstruct the scene.', workspace/'handoff.json')
                    finally:
                        await editor.close()
                    self.fail('blocked recon continued')

                self.assertFalse(await asyncio.wait_for(self.pipeline.stage('recon', operation), 1))
                self.assertEqual(checks, ['tick'])
                self.assertEqual(calls, ['send', 'close'] if completed else ['send', 'interrupt', 'close'])
                summary = read(self.pipeline.summary_path)
                self.assertEqual(summary['stages']['recon']['state'], 'failed')
                failure = summary['failures'][-1]
                self.assertEqual(failure['required_environment_changes'], blocked['required_environment_changes'])
                self.assertEqual(failure['remaining_dependencies'], blocked['remaining_dependencies'])
                if completed:self.assertEqual(failure['reason'], blocked['reason'])
                else:self.assertIn('recon blocked', failure['reason'])

    async def test_summary_shape_and_failure_log(self):
        async def operation(run, stage):
            stage.outcomes.append(dict(outcome=dict(state='failed'), run_dir='episode'))
            raise RuntimeError('scripted failure')
        await self.pipeline.stage('recon', operation)
        summary = read(self.pipeline.summary_path)
        self.assertEqual(summary['schema'], 'ars.pipeline-summary.v1')
        self.assertEqual(set(summary['stages']), {'recon','seal','episodes','review','assemble'})
        self.assertEqual(summary['outcomes'][0]['outcome']['state'], 'failed')
        stage = summary['stages']['recon']
        self.assertGreaterEqual(stage['finished_at'], stage['started_at'])
        self.assertEqual(set(stage['usage']), {'wall_s','outage_s','outages','tokens','turns','input','cached_input','output'})
        self.assertEqual(summary['failures'][0]['stage'], 'recon')
        self.assertIn('scripted failure', Path(summary['failures'][0]['log_path']).read_text())
        self.assertIn('scorecard_path', summary)


    async def test_failure_log_keeps_the_failing_frame(self):
        def journal_row():
            return {}['after']

        async def operation(run, stage):
            return journal_row()
        await self.pipeline.stage('recon', operation)
        text = Path(read(self.pipeline.summary_path)['failures'][0]['log_path']).read_text()
        self.assertIn('journal_row', text)
        self.assertIn("KeyError: 'after'", text)

    async def test_finalization_preserves_physical_identity_across_evidence_commits(self):
        from ars.base.project.scene_repo import SceneRepo, _run
        for physical_change in (False, True):
            with self.subTest(physical_change=physical_change):
                workspace = self.root/str(physical_change)
                scene = workspace/'scene'
                scene.mkdir(parents=True)
                write(scene/'scene.json', {'objects': [{'name': 'item', 'position': [0, 0, 0]}]})
                _run(scene, 'init', '-q')
                repo = SceneRepo.open(scene/'scene.json')
                repo.commit('initial', {})
                initial = repo.head()
                write(workspace/'task.json', dict(name='fixture', max_steps=1,
                    goal=dict(kind='body_axis', subject='item', index=2, lower=0, upper=1)))
                stage = SimpleNamespace(check=lambda: None, caps={'tokens': 20_000_000},
                    usage=lambda: {'tokens': 0}, command=AsyncMock())
                editor = SimpleNamespace(lease_ready=asyncio.Event(), ready=AsyncMock(),
                    startup=SimpleNamespace(reloader=SimpleNamespace(
                        reload=AsyncMock(return_value={'status': 'RELOADED'}))))

                async def rollout(task, **options):
                    write(workspace/'f1-task.json', task)
                    write(workspace/'f1-outcome.json', {'state': 'succeeded'})
                    return dict(task_path=str(workspace/'f1-task.json'),
                        outcome_path=str(workspace/'f1-outcome.json'), outcome={'state': 'succeeded'})

                async def handoff(session, prompt, path, **request):
                    (scene/'evidence').mkdir()
                    write(scene/'evidence/video.json', {'frames': [], 'comparisons': []})
                    repo.commit('video evidence', {})
                    write(scene/'evidence/item.json', {'object': 'item',
                        'params': {'geom.size': {'level': 'inferred'}}, 'limitations': ['occluded']})
                    repo.commit('parameter evidence', {})
                    data = read(scene/'scene.json')  # designated cameras may change after the trial
                    data['camera_rig'] = {'schema': 'ars.camera-rig.v1', 'cameras': []}
                    write(scene/'scene.json', data)
                    repo.commit('cameras', {})
                    if physical_change:
                        data = read(scene/'scene.json')
                        data['objects'][0]['position'][2] = 1
                        write(scene/'scene.json', data)
                        repo.commit('physical change', {})
                    return {'plan_id': 'final-plan'}

                editor.rollout, editor.handoff = rollout, handoff
                with patch.dict(os.environ), patch.object(driver_trial, 'trial_start', AsyncMock(return_value=([], {}))):
                    if physical_change:
                        with self.assertRaisesRegex(RuntimeError, 'finalization changed the successful trial scene'):
                            await driver_trial.agent_trials(self.pipeline, stage, editor, 7, workspace, scene,
                                workspace/'store', {'plan_id': 'draft-plan', 'start':'cold'})
                        stage.command.assert_not_awaited()
                    else:
                        _, _, accepted = await driver_trial.agent_trials(self.pipeline, stage, editor, 7, workspace, scene,
                            workspace/'store', {'plan_id': 'draft-plan', 'start':'cold'})
                        self.assertEqual(accepted, {'plan_id': 'final-plan'})
                        stage.command.assert_awaited_once()
                self.assertNotEqual(repo.head(), initial)

    async def test_recon_uses_one_session_across_failed_revision_and_success(self):
        await self.failed_revision_then_success()

    async def test_trial_step_limit_goes_back_to_the_agent(self):
        await self.failed_revision_then_success(dict(state='budget', reason='budget:sim_steps'))
        self.assertIn('ran to its task max_steps', self.revision_prompt)

    async def test_other_trial_budgets_still_stop_the_stage(self):
        with self.assertRaisesRegex(BudgetLimit, '^budget:tokens'):
            await self.failed_revision_then_success(dict(state='budget', reason='budget:tokens: used=9 cap=9'))

    async def failed_revision_then_success(self, first=None):
        first = first or dict(state='failed', reason='requested revision')
        stage=SimpleNamespace(root=self.root/'recon',caps={'tokens': 20_000_000},usage=lambda:{'wall_s':0.,'tokens':0,'turns':0},check=lambda:None)
        stage.root.mkdir()
        workspace=stage.root/'workspace'
        self.pipeline.candidate='0'*40
        revision=['first']
        repo=SimpleNamespace(prepare_agent_dir=lambda:None,head=lambda:revision[0],require_clean=lambda:None,
            root=workspace/'scene',commit=lambda *args:dict(commit=revision[0],tree='tree',patch=b''),
            record_event=lambda *args:None)
        identity_patch=patch.object(self.pipeline.ports, 'evidence_identity', return_value='physical')
        identity_patch.start();self.addCleanup(identity_patch.stop)
        self.pipeline.ports.SceneRepo=SimpleNamespace(open=lambda path:repo)
        class Validated(Exception):pass
        async def command(*args):
            if args[0]=='-c':raise Validated()
            scene=workspace/'scene'
            scene.mkdir(exist_ok=True)
            (scene/'scene.json').write_text(revision[0])
        stage.command=command
        sessions=[];trials=[]
        fake=SimpleNamespace(directory=self.root/'editor',lease_ready=asyncio.Event(),ready=AsyncMock())
        fake.directory.mkdir()
        fake.start=AsyncMock(return_value=7)
        fake.startup=SimpleNamespace(reloader=SimpleNamespace(reload=AsyncMock(return_value={'status':'RELOADED'})))
        async def handoff(session,prompt,path,**request):
            sessions.append(session)
            if path.name=='handoff.json':
                write(workspace/'task.json',{'goal':{'kind':'test'}})
                return {'plan_id':'first-plan','start':'cold'}
            if path.name=='accepted.json':return {'plan_id':'final-plan'}
            self.revision_prompt=str(prompt)
            revision[0]='second'
            (workspace/'scene/scene.json').write_text('second')
            return {'plan_id':'second-plan','start':'cold'}
        fake.handoff=handoff
        fake.build_handoff=handoff
        async def rollout(task,*,session,trial_prompt,before_prompt):
            sessions.append(session)
            self.assertEqual(os.environ['ARS_AGENT_PLAN_ID'],task['plan_id'])
            number=len(trials)
            task_path=fake.directory/f'task-{number}.json'
            outcome_path=fake.directory/f'outcome-{number}.json'
            write(task_path,task)
            outcome=dict(first) if number==0 else {'state':'succeeded','reason':'success'}
            write(outcome_path,outcome)
            trial=dict(outcome=outcome,task_path=str(task_path),outcome_path=str(outcome_path),run_dir=str(fake.directory))
            trials.append(trial)
            return trial
        fake.rollout=rollout
        opened=[]
        @asynccontextmanager
        async def editor(*args,**kwargs):
            opened.append(kwargs)
            yield fake
        with patch.object(r2s_flow,'open_editor',editor), patch.dict(os.environ), patch.object(driver_trial,'trial_start',AsyncMock(return_value=([],{}))):
            with self.assertRaises(Validated):await r2s_flow.recon(self.pipeline,stage)
        fake.start.assert_awaited_once_with(1)
        self.assertEqual(sessions,[7,7,7,7,7])
        self.assertEqual(len(opened),1)
        # Each trial reloads to its candidate before the cold start and back to the committed start state after it.
        self.assertEqual(fake.startup.reloader.reload.await_count,4)
        self.assertEqual([c.args[1] for c in fake.startup.reloader.reload.await_args_list],[{'carry':'none'}]*4)
        # Both may reset the running worker in place (SceneReloader.reuse_refusal decides).
        self.assertEqual([c.kwargs.get('reuse') for c in fake.startup.reloader.reload.await_args_list],[True]*4)
        self.assertEqual(read(workspace/'candidate-0000.json')['commit'],'first')
        self.assertEqual(read(workspace/'candidate-0001.json')['commit'],'second')
        self.assertEqual(read(trials[0]['outcome_path'])['state'],first['state'])
        self.assertEqual(read(trials[1]['task_path'])['plan_id'],'second-plan')


class ContinuousRollout(unittest.IsolatedAsyncioTestCase):
    async def test_existing_session_receives_trial_and_finalization_without_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            stage=SimpleNamespace(check=lambda:None,outcomes=[],caps={'tokens':1_000_000},usage=lambda:{'tokens':250_000})
            from ars.world.physics.core.execution.health import grade_records
            from ars.base.records.samples import write_samples
            pipeline=SimpleNamespace(task_text='Move the robot.\nRobots: fixture robot.', ports=SimpleNamespace(grade_records=grade_records))
            editor=Editor(pipeline,stage,root/'scene.json',root)
            editor.directory=root/'run'
            editor.directory.mkdir()
            editor.lease_ready.set()
            backend=SimpleNamespace(thread='original-thread',turn=None)
            episode=SimpleNamespace(id='trial-one',active=False,revision_reason=None,REVISION_REASON_CHARS=1000,marks=[])
            async def start(task,**options):
                self.assertEqual(options,{'preserve_sessions':(7,)})
                self.assertEqual(task['budgets']['tokens'],750_000)  # the remaining recon tokens (restart path), above the 500k default
                episode.active=True
                write(editor.directory/'episode-trial-one-task.json',task)
                write(editor.directory/'episode-trial-one-outcome.json',dict(state='succeeded'))
                write_samples(editor.directory/'episode-trial-one-samples.npz', [dict(run_health=dict(step=0, time_s=0.))])
                episode.runner=asyncio.create_task(asyncio.sleep(0))
            episode.start=start
            prompts=[]
            async def send(prompt,session):
                self.assertEqual(session,7)
                if prompt.startswith('Finalize'):self.assertIsNone(backend.turn)
                prompts.append(prompt)
                if prompt.startswith('Trial'):
                    backend.turn='interrupted-turn'
                    async def settle():
                        await asyncio.sleep(.01)
                        backend.turn=None
                    episode.runner=asyncio.create_task(settle())
                episode.active=False
                editor.completed.add(session)
            editor.service=SimpleNamespace(sessions={7:SimpleNamespace(backend=backend)},send=send)
            editor.start=AsyncMock(side_effect=AssertionError('must retain original session'))
            editor.startup=SimpleNamespace(episode=episode)
            await editor.turn(7,'Build the scene and plan.')
            result=await editor.rollout({'budgets':{'tokens':1_000_000}},session=7,trial_prompt=lambda identity:'Trial '+identity)
            await editor.turn(7,'Finalize the successful evidence.')
            self.assertEqual(result['outcome']['state'],'succeeded')
            self.assertEqual(backend.thread,'original-thread')
            self.assertEqual(len(prompts),3)
            self.assertIn(str(root/'episode-trial-one-revision-request.json'),prompts[1])
            editor.start.assert_not_awaited()

    async def test_trial_scene_writes_are_refused(self):
        from ars.front.agent_terminal.tools.core import ArsTools
        from ars.front.agent_terminal.backend import tags
        bridge=SimpleNamespace(startup=SimpleNamespace(episode=SimpleNamespace(active=True,preserve_sessions=(7,))))
        tools=ArsTools(bridge,None)
        for name in ('ars_undo','ars_redo','ars_scene_set_robots'):
            text,failed=await tools.call(name,{},tags.access(1))
            self.assertTrue(failed)
            self.assertIn('End the physical trial',text)
        # Robot control (a controller module included) and sim time are the trial: never refused as a scene change.
        for name in ('ars_run_controller','ars_actuators','ars_robot_motion','ars_play'):
            try:text,failed=await tools.call(name,{},tags.access(1))
            except AttributeError:continue  # past the trial gate, into the tool on this bare bridge
            self.assertNotIn('End the physical trial',text)

    async def test_failed_done_stops_handoff_but_interrupted_done_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            stage=SimpleNamespace(check=lambda:None,sample=lambda *args:None,outages=Outages())
            editor=Editor(SimpleNamespace(),stage,root/'scene.json',root)
            editor.lease_ready.set()
            async def send(prompt,session):
                editor.event(dict(kind='done',session=session,status=status,error='model failed' if status=='failed' else None))
            editor.service=SimpleNamespace(send=send)
            status='failed'
            with self.assertRaisesRegex(RuntimeError,'model failed'):
                await editor.handoff(7,'build',root/'absent.json')
            editor.events.clear()
            status='interrupted'
            await editor.turn(7,'continue')
            self.assertFalse(editor.events)


class AutoFinalize(unittest.IsolatedAsyncioTestCase):
    BUDGET = 'budget:tokens: used=20000000 cap=20000000'

    async def run_case(self, *, succeeded=True, later=None, identity='trial', rows=(), reasons=()):
        root = Path(tempfile.mkdtemp(prefix='pipeline-autounit-', dir=os.environ['ARS_TEST_TMP']))
        (root/'inputs').mkdir()
        (root/'inputs/task.md').write_text('Move the robot.\nRobots: fixture robot.', encoding='utf-8')
        pipeline = Pipeline(root/'inputs', root/'run', ports=pipeline_ports())
        pipeline.profile = dict(pipeline.profile, trial='agent')
        async def operation(run, stage):
            workspace = stage.root/'workspace'
            workspace.mkdir()
            write(workspace/'task.json', {'goal': 'g'})
            trial = dict(outcome=dict(state='succeeded' if succeeded else 'failed', episode_id='ep'), outcome_path='a.json')
            write(workspace/'trial-0000.json', trial)
            if later:write(workspace/'trial-0001.json', dict(outcome=dict(state='failed', episode_id='ep2'), outcome_path='b.json'))
            if succeeded:
                stage.success = dict(raw={'goal': 'g'}, trial=trial, identity='trial', binding=dict(plan_id='p'), scene_sha256='s')
            stage.reason = self.BUDGET
            raise BudgetLimit(stage.reason)
        cards = [dict(id=i, target=None, verdict='unknown', reason='no checker verdict', actor='framework') for i in rows]
        gate = dict(commit='c', card='card.json', rows=[], cards=cards, warnings=[], reported=[], reasons=list(reasons))
        ports = SimpleNamespace(SceneRepo=SimpleNamespace(open=lambda path: SimpleNamespace(head=lambda: 'head')),
                                evidence_identity=lambda *args, **kwargs: identity)
        mocks = dict(bind_trial=AsyncMock(), seal_gate=AsyncMock(return_value=gate), recon_result=AsyncMock(return_value={}))
        with patch.object(pipeline, 'ports', ports), patch('ars.agent_workflows_verified.driver.seal.log_note') as log, \
                patch.multiple(driver_seal, **mocks):
            finished = await pipeline.stage('recon', operation)
        return finished, read(pipeline.out/'stages/recon.json'), log, mocks

    async def test_success_on_the_committed_scene_is_auto_finalized(self):
        finished, marker, log, mocks = await self.run_case(rows=('GEN-07', 'VIS-09'))
        self.assertTrue(finished)
        self.assertEqual(marker['state'], 'succeeded')
        auto = marker['result']['auto_finalized']
        self.assertEqual((auto['reason'], auto['trial'], auto['episode_id']), (self.BUDGET, 1, 'ep'))
        self.assertEqual([w['id'] for w in auto['warnings']], ['GEN-07', 'VIS-09'])
        self.assertTrue(all(w['reason'].startswith('auto-finalized by the driver (budget): ') for w in auto['warnings']))
        self.assertIn('auto-finalized by the driver (budget): '+self.BUDGET, log.call_args.args[1])
        self.assertEqual(mocks['bind_trial'].call_args.args[5], dict(plan_id='p'))

    async def test_failed_trial_stops_on_budget_as_before(self):
        finished, marker, log, mocks = await self.run_case(succeeded=False)
        self.assertFalse(finished)
        self.assertEqual((marker['state'], marker['reason']), ('budget', self.BUDGET))
        log.assert_not_called()
        mocks['seal_gate'].assert_not_called()

    async def test_no_success_on_the_current_scene_stops_on_budget(self):
        for case, reason in ((dict(identity='edited'), 'the committed scene is not the one the trial succeeded on'),
                             (dict(later=True), 'a later trial did not succeed')):
            with self.subTest(reason):
                finished, marker, log, mocks = await self.run_case(**case)
                self.assertFalse(finished)
                self.assertEqual((marker['state'], marker['reason']), ('budget', self.BUDGET+'; not auto-finalized: '+reason))
                mocks['seal_gate'].assert_not_called()

    async def test_warning_cards_never_block_and_preconditions_still_stop(self):
        finished, marker, log, mocks = await self.run_case(rows=('GEN-07', 'PHY-09'))  # rubric v2: warnings only
        self.assertTrue(finished)
        self.assertEqual([w['id'] for w in marker['result']['auto_finalized']['warnings']], ['GEN-07', 'PHY-09'])
        finished, marker, log, mocks = await self.run_case(reasons=['scene reference missing.obj: not in the commit'])
        self.assertFalse(finished)
        self.assertEqual(marker['state'], 'budget')
        self.assertEqual(marker['reason'], 'seal blocked: scene reference missing.obj: not in the commit; see card.json; '+self.BUDGET)
        mocks['recon_result'].assert_not_called()


class Reseal(unittest.IsolatedAsyncioTestCase):

    EARLIER = 'seal blocked: GEN-07: unknown: no checker verdict'

    async def run_case(self, *, state='succeeded', identity='trial', reasons=()):
        root = Path(tempfile.mkdtemp(prefix='pipeline-reseal-', dir=os.environ['ARS_TEST_TMP']))
        (root/'inputs').mkdir()
        (root/'inputs/task.md').write_text('Move the robot.\nRobots: fixture robot.', encoding='utf-8')
        pipeline = Pipeline(root/'inputs', root/'run', ports=pipeline_ports())
        pipeline.profile = dict(pipeline.profile, trial='agent')
        pipeline.summary['failures'] = [dict(stage='recon', state='failed', reason=self.EARLIER)]  # the earlier seal attempt
        workspace = root/'run/recon/attempt/workspace'
        workspace.mkdir(parents=True)
        write(workspace/'task.json', {'goal': 'g'})
        for name in ('task', 'outcome'):write(workspace/f'{name}.json', {name: 1})
        write(workspace/'candidate-0000.json', dict(plan_id='trial-plan', physical_identity='trial', task=dict(scene_sha256='s')))
        write(workspace/'accepted.json', dict(plan_id='stale'))  # an earlier finalization: older than the trial
        write(workspace/'trial-0000.json', dict(candidate=str(workspace/'candidate-0000.json'), run_dir=str(root/'editor'),
              outcome=dict(state='failed', episode_id='ep0'), task_path=str(workspace/'task.json'),
              outcome_path=str(workspace/'outcome.json')))
        write(workspace/'trial-0001.json', dict(candidate=str(workspace/'candidate-0000.json'), run_dir=str(root/'editor'),
              outcome=dict(state=state, episode_id='ep'), task_path=str(workspace/'task.json'),
              outcome_path=str(workspace/'outcome.json')))
        write(workspace/'accepted-0001.json', dict(plan_id='final'))
        write(workspace/'trial-plan.json', dict(plan_id='draft'))  # the driver's plan selection: no trial record
        os.utime(workspace/'accepted.json', (1, 1))
        write(pipeline.out/'stages/recon.json', dict(schema='ars.pipeline-stage.v1', state='failed', caps={}, result={},
              log_dir=str(workspace.parent), dependencies={}, reason='seal blocked: GEN-07: unknown: no checker verdict'))
        gate = dict(commit='c', card='card.json', rows=[], cards=[], warnings=[], reported=[], reasons=list(reasons))
        ports = SimpleNamespace(SceneRepo=SimpleNamespace(open=lambda path: SimpleNamespace(head=lambda: 'head')),
                                evidence_identity=lambda *args, **kwargs: identity)
        mocks = dict(checkout=AsyncMock(), run=AsyncMock(return_value='continued'))
        functions = dict(bind_trial=AsyncMock(), seal_gate=AsyncMock(return_value=gate),
                         recon_result=AsyncMock(return_value={'scene': 'scene.json'}))
        with patch.object(pipeline, 'ports', ports), patch('ars.agent_workflows_verified.driver.run.log_note') as log, \
                patch.multiple(Pipeline, **mocks), patch.multiple(driver_run, **functions):
            try:
                outcome = await pipeline.reseal()
            except RuntimeError as error:
                outcome = error
        self.summary = pipeline.summary
        return outcome, read(pipeline.out/'stages/recon.json'), log, mocks | functions

    async def test_the_last_successful_trial_is_sealed_and_the_run_continues(self):
        outcome, marker, log, mocks = await self.run_case()
        self.assertEqual(outcome, 'continued')
        self.assertEqual(marker['state'], 'succeeded')
        self.assertNotIn('reason', marker)
        self.assertEqual((marker['result']['resealed']['trial'], marker['result']['resealed']['episode_id']), (2, 'ep'))
        self.assertIn('resealed by the driver', log.call_args.args[1])
        _, stage, _, _, _, accepted, success = mocks['bind_trial'].call_args.args
        self.assertEqual(accepted, dict(plan_id='final'))
        self.assertEqual((success['binding']['plan_id'], success['identity'], success['scene_sha256']), ('trial-plan', 'trial', 's'))
        self.assertNotIn('candidate', success['trial'])
        self.assertEqual(stage.run_dirs, [str(Path(marker['log_dir']).parents[2]/'editor')])
        self.assertEqual(self.summary['failures'], [])  # the earlier seal attempt's failure is gone

    async def test_a_blocked_reseal_reports_its_own_rows_only(self):
        outcome, marker, _, _ = await self.run_case(reasons=['task precondition: lid'])
        self.assertEqual(str(outcome), 'seal blocked: task precondition: lid')
        self.assertEqual((marker['state'], marker['reason']), ('failed', str(outcome)))
        self.assertEqual(self.summary['failures'], [dict(stage='recon', state='failed', reason=str(outcome))])
        self.assertEqual(read(Path(marker['log_dir']).parents[1]/'summary.json')['failures'], self.summary['failures'])

    async def test_refusals_leave_the_stage_as_it_was(self):
        for case, reason in ((dict(state='failed'), 'is no final success'),
                             (dict(identity='edited'), 'the committed scene is not the one the trial succeeded on'),
                             (dict(reasons=['task precondition: lid']), 'task precondition')):
            with self.subTest(reason):
                outcome, marker, log, mocks = await self.run_case(**case)
                self.assertIsInstance(outcome, RuntimeError)
                self.assertIn(reason, str(outcome))
                self.assertEqual(marker['state'], 'failed')
                mocks['recon_result'].assert_not_called()
                mocks['run'].assert_not_called()


class TrialRecords(unittest.TestCase):

    def test_the_plan_selection_is_no_trial(self):
        from ars.agent_workflows_verified.driver.seal import trial_attempts
        from ars.agent_workflows_verified.scene_tools.final_video import _last_success
        workspace = Path(tempfile.mkdtemp(prefix='pipeline-trials-', dir=os.environ.get('ARS_TEST_TMP')))
        write(workspace/'trial-0000.json', dict(outcome=dict(state='failed', episode_id='e1')))
        write(workspace/'trial-0001.json', dict(outcome=dict(state='succeeded', episode_id='e2')))
        write(workspace/'trial-plan.json', dict(plan_id='draft'))
        self.assertEqual([(a['trial'], a['state']) for a in trial_attempts(workspace)], [(1, 'failed'), (2, 'succeeded')])
        self.assertEqual(_last_success(workspace)['outcome']['episode_id'], 'e2')


class RunSettings(unittest.TestCase):
    def test_one_kernel_cache_for_the_run_unless_the_caller_chose(self):
        from ars.agent_workflows_verified.driver.run import run_settings
        out = Path(tempfile.gettempdir())/'run'
        for given, expected in ((None, '1'), ('', '1'), ('0', '0'), ('1', '1')):
            env = {k: v for k, v in os.environ.items() if k != 'ARS_SHARED_KERNEL_CACHE'}
            if given is not None:
                env['ARS_SHARED_KERNEL_CACHE'] = given
            with self.subTest(given=given), patch.dict(os.environ, env, clear=True):
                settings = run_settings(out, Path('repo'))
                self.assertEqual(settings['ARS_SHARED_KERNEL_CACHE'], expected)
                self.assertEqual(settings['ARS_CACHE_ROOT'], str(out/'cache'))

    def test_run_settings_keep_the_machine_kernel_cache_root(self):
        from ars.agent_workflows_verified.driver.run import run_settings
        base, out = Path(tempfile.gettempdir()), Path(tempfile.gettempdir())/'run'
        env = {k: v for k, v in os.environ.items() if k not in ('ARS_KERNEL_CACHE_ROOT', 'ARS_ARTIFACT_ROOT')}
        for extra, expected in ((dict(ARS_KERNEL_CACHE_ROOT=str(base/'kc')), str(base/'kc')),
                                (dict(ARS_ARTIFACT_ROOT=str(base/'machine')), str(base/'machine'/'kernel-cache'))):
            with self.subTest(extra=extra), patch.dict(os.environ, {**env, **extra}, clear=True):
                settings = run_settings(out, Path('repo'))
                self.assertEqual(settings['ARS_KERNEL_CACHE_ROOT'], expected)
                self.assertEqual(settings['ARS_ARTIFACT_ROOT'], str(out/'artifacts'))



class AgentSandbox(unittest.TestCase):
    def test_roots_the_agent_writes_are_in_its_sandbox(self):
        """bug-audit-h2s-1128 #1: the agent's shell (Codex workspace-write: its cwd and the writable roots of thread/start)
        wrote the run's cache root and the shared kernel cache, outside its sandbox. Every root it writes is now inside;
        the shared kernel cache (the seed), a shared knowledge index and the run's data root stay outside, read only."""
        from ars.front.agent_terminal.backend.codex import CodexAppServer
        from ars.front.agent_terminal.session.config import read_config
        from ars.agent_workflows_verified.driver.editor import agent_sandbox
        from ars.agent_workflows_verified.driver.run import run_settings
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            base = Path(folder)
            out, cwd = base/'run', base/'run'/'recon'/'h'/'workspace'
            cwd.mkdir(parents=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith(('ARS_KERNEL', 'ARS_SHARED', 'ARS_ARTIFACT', 'ARS_OVRTX'))}
            env.update(ARS_KERNEL_CACHE_ROOT=str(base/'kernels'), ARS_KNOWLEDGE_INDEX=str(base/'index.sqlite'))
            for deny in ('', str(base/'tree')):
                with self.subTest(deny_read=bool(deny)), patch.dict(os.environ, env, clear=True):
                    run = {k: v for k, v in run_settings(out, Path('repo')).items() if v is not None}
                    with patch.dict(os.environ, run):
                        editor, agent = agent_sandbox()
                    config = read_config({'ARS_AGENT_TERMINAL': '1', 'ARS_AGENT_TERMINAL_CWD': str(cwd),
                                          'ARS_AGENT_TERMINAL_SANDBOX': 'workspace-write', 'ARS_AGENT_TERMINAL_DENY_READ': deny, **editor})
                    backend = CodexAppServer(config, ['codex'], lambda *a, **k: None)
                    backend.version, backend._request = 'test', AsyncMock(return_value={'thread': {'id': 't'}})
                    asyncio.run(backend._start_thread())
                    thread = backend._request.call_args[0][1]['config']
                    roots = ([p for p, rule in thread['permissions']['ars']['filesystem'].items() if rule == 'write'] if deny
                             else thread['sandbox_workspace_write.writable_roots'])
                    inside = lambda path: any(Path(path).resolve().is_relative_to(Path(r).resolve()) for r in [cwd, *roots])
                    shell = {**run, **agent}
                    for key in ('ARS_CACHE_ROOT', 'ARS_KERNEL_CACHE_ROOT', 'ARS_OVRTX_CACHE_ROOT'):
                        self.assertTrue(inside(shell[key]), key)
                    for path in (shell['ARS_KERNEL_CACHE_SEED'], shell['ARS_OVRTX_CACHE_SEED'], env['ARS_KNOWLEDGE_INDEX'],
                                 shell['ARS_DATA_ROOT']):
                        self.assertFalse(inside(path), path)
                    self.assertEqual(shell['ARS_KERNEL_CACHE_SEED'], str(base/'kernels'))
                    # The host's OVRTX shader cache (beside the shared kernel cache) is the agent's read-only seed.
                    self.assertEqual(shell['ARS_OVRTX_CACHE_SEED'], str(base/'ovrtx-cache'))

if __name__ == '__main__':unittest.main()
