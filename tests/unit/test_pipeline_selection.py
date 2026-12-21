"""Stage prefixes use the existing driver, markers and budget accounting."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import re
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from ars.agent_workflows_verified.driver.run import SCENE_STAGES, STAGES, Pipeline, select_stages
from ars.agent_workflows_verified.driver.stage import read, write
from ars.base.contracts.agent import budgets
from ars.front.cli.main import main
from ars.world.robots.parts.provision import provision
from ars.agent_workflows_verified.driver import editor as driver_editor
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow
from ars.agent_workflows_verified.flows.real2sim import replay as r2s_replay
from ars.agent_workflows_verified.driver import seal as driver_seal
from ars.agent_workflows_verified.driver import stage as driver_stage
from driver_support import set_stages


class PipelineSelection(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='pipeline-selection-', dir=os.environ.get('ARS_TEST_TMP')))
        self.inputs = self.root/'inputs'
        self.inputs.mkdir()
        (self.root/'content/knowledge').mkdir(parents=True)  # the tree a real2sim agent is denied
        (self.inputs/'task.md').write_text('Perform the specified task.\nRobots: fixture robot.', encoding='utf-8')
        self.calls = []
        proc = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(
            (str(self.root)+'\n'+'a'*40+'\n').encode(), b'')))
        self.git = patch('ars.agent_workflows_verified.driver.stage.asyncio.create_subprocess_exec', return_value=proc)
        self.git.start()
        self.addCleanup(self.git.stop)

    def pipeline(self, stages=None):
        pipeline = Pipeline(self.inputs, self.root/'run', ports=SimpleNamespace(), stages=stages)
        async def operation(run, stage):
            self.assertEqual(os.environ['ARS_CATALOGUE_ROOT'], str(self.root))
            self.calls.append(stage.name)
            stage.tokens['fixture'] = 2 if stage.name == 'recon' else 0
            if stage.name == 'recon':
                stage.outcomes.append(dict(outcome=dict(state='succeeded'), run_dir='fixture'))
            return dict(artifact=stage.name)
        set_stages(self, pipeline, **dict.fromkeys(STAGES, operation))
        return pipeline

    async def test_recon_only_resume_extend_and_narrow(self):
        pipeline = self.pipeline('recon')
        summary = await pipeline.run()
        self.assertEqual(self.calls, ['recon'])
        self.assertEqual(summary['requested_stages'], ['recon'])
        self.assertEqual((summary['state'], summary['selection_state'], summary['pipeline_complete']),
                         ('partial', 'succeeded', False))
        self.assertEqual(summary['state_reason'], 'seal left out by --stages')
        self.assertEqual([summary['stages'][n]['state'] for n in STAGES[1:]], ['not_requested']*4)
        self.assertEqual(summary['usage']['tokens'], 2)
        self.assertEqual(len(summary['outcomes']), 1)
        marker = (pipeline.out/'stages/recon.json').read_bytes()
        resumed = await self.pipeline('recon').run()
        self.assertEqual(self.calls, ['recon'])
        self.assertEqual(resumed['usage'], summary['usage'])
        self.assertEqual(resumed['outcomes'], summary['outcomes'])
        self.assertEqual((pipeline.out/'stages/recon.json').read_bytes(), marker)
        sealed = await self.pipeline().run()  # the default ends at the seal and is complete
        self.assertEqual(self.calls, ['recon', 'seal'])
        self.assertEqual((sealed['state'], sealed['pipeline_complete'], sealed['state_reason']), ('succeeded', True, None))
        full = await self.pipeline(STAGES).run()
        self.assertEqual(self.calls, list(STAGES))
        self.assertEqual((full['state'], full['selection_state'], full['pipeline_complete']),
                         ('succeeded', 'succeeded', True))
        self.assertIsNone(full['state_reason'])
        sealed_marker = (pipeline.out/'stages/seal.json').read_bytes()
        narrowed = await self.pipeline('recon').run()
        self.assertEqual(self.calls, list(STAGES))
        self.assertEqual(narrowed['stages']['seal'], dict(state='not_requested'))
        self.assertFalse(narrowed['pipeline_complete'])
        self.assertEqual((pipeline.out/'stages/seal.json').read_bytes(), sealed_marker)
        self.assertEqual(read(pipeline.summary_path), narrowed)

    async def test_failed_selection_keeps_budget_outcome_and_pending(self):
        pipeline = self.pipeline('recon,seal')
        (pipeline.out/'budget.json').write_text(json.dumps(dict(stages=dict(recon=dict(tokens=1)))))
        pipeline.limits = budgets.resolve(pipeline.out/'budget.json')
        async def operation(run, stage):
            self.calls.append(stage.name)
            stage.outcomes.append(dict(outcome=dict(state='budget', reason='fixture cap')))
            stage.tokens['fixture'] = 1
            return {}
        set_stages(self, pipeline, recon=operation)
        summary = await pipeline.run()
        self.assertEqual(self.calls, ['recon'])
        self.assertEqual((summary['state'], summary['selection_state']), ('budget', 'budget'))
        self.assertRegex(summary['state_reason'], r'^recon budget: .+; seal not reached$')
        self.assertEqual(summary['stages']['seal']['state'], 'pending')
        self.assertEqual(summary['stages']['episodes']['state'], 'not_requested')
        self.assertEqual(summary['outcomes'][0]['outcome']['reason'], 'fixture cap')
        self.assertEqual(summary['usage']['tokens'], 1)
        self.assertEqual(summary['stages']['recon']['caps']['tokens'], 1)
        self.assertFalse(summary['pipeline_complete'])

    async def test_a_stage_the_flow_does_not_have_leaves_the_run_complete(self):
        pipeline = self.pipeline(STAGES)
        del pipeline.flow.STAGES['review']  # as human2sim; set_stages restores it
        with redirect_stderr(io.StringIO()) as err:
            summary = await pipeline.run()
        self.assertEqual(self.calls, ['recon', 'seal', 'episodes', 'assemble'])
        self.assertEqual(summary['stages']['review']['state'], 'skipped')
        self.assertEqual((summary['state'], summary['selection_state'], summary['pipeline_complete']),
                         ('succeeded', 'succeeded', True))
        self.assertRegex(summary['state_reason'], r'^review not in the \w+ flow \(by design\)$')
        self.assertIn('pipeline run succeeded: review not in', err.getvalue())

    async def test_a_stage_that_could_not_run_makes_the_run_partial(self):
        pipeline = self.pipeline(STAGES)
        async def unavailable(run, stage):
            return dict(stage_state='skipped', reason='intervention review tools unavailable')
        set_stages(self, pipeline, review=unavailable)
        summary = await pipeline.run()
        self.assertEqual((summary['state'], summary['selection_state'], summary['pipeline_complete']),
                         ('partial', 'partial', False))
        self.assertEqual(summary['state_reason'], 'review skipped: intervention review tools unavailable')

    async def test_changed_dependency_retries_selected_downstream(self):
        pipeline = self.pipeline('recon,seal')
        await pipeline.run()
        marker = pipeline.out/'stages/recon.json'
        record = read(marker)
        record['result']['artifact'] = 'new revision'
        write(marker, record)
        await self.pipeline('recon,seal').run()
        self.assertEqual(self.calls, ['recon', 'seal', 'seal'])

    async def test_selected_episodes_still_require_successful_outcomes(self):
        pipeline = self.pipeline('recon,seal,episodes')
        async def episodes(run, stage):
            result = dict(outcome=dict(state='failed', reason='fixture failure'))
            stage.outcomes.append(result)
            return dict(episodes=[result])
        async def seal(run, stage):
            return dict(scene='/run/scene.arsscene')
        set_stages(self, pipeline, seal=seal, episodes=episodes)
        with redirect_stderr(io.StringIO()) as err:
            summary = await pipeline.run()
        self.assertIn('sealed scene: /run/scene.arsscene', err.getvalue())
        self.assertEqual(summary['stages']['episodes']['state'], 'succeeded')
        self.assertEqual((summary['state'], summary['selection_state']), ('failed', 'failed'))
        self.assertIn('1 of 1 episodes did not succeed (failed)', summary['state_reason'])
        self.assertEqual(summary['stages']['review']['state'], 'not_requested')
        self.assertFalse(summary['pipeline_complete'])

    def test_prepared_robot_and_compact_input_prompts(self):
        text = 'Put the object away.\nRobots: 1 Franka Panda with Robotiq 2F-85 (DROID).'
        (self.inputs/'task.md').write_text(text)
        write(self.inputs/'recording.json', dict(control=dict(t_s=[0, .1]),
            initial=dict(joint_positions=[0]*7), world_frame='robot base; metres; Z-up',
            cameras=dict(cam=dict(video='cam.mp4', timestamps='timestamps/cam.json')),
            actions=dict(joint_position=[[0]*7, [.1]*7], gripper_position=[0, 1])))
        write(self.inputs/'timestamps/cam.json', dict(t_s=[0, 1, 2]))
        for name in ('cam.mp4', 'plain.mp4'):(self.inputs/name).write_bytes(b'fixture')
        probe = patch('ars.agent_workflows_verified.driver.input_summary.video_info',
                      return_value=dict(fps=60, frames=3, duration_s=.05, resolution=[32, 24]))
        probe.start()
        self.addCleanup(probe.stop)
        for i in range(80):(self.inputs/f'frame-{i}.txt').write_text('fixture')
        pipeline = Pipeline(self.inputs, self.root/'run', ports=SimpleNamespace(provision_robots=provision))
        workspace = pipeline.out/'workspace'
        workspace.mkdir()
        robots, summary = driver_stage.prepare_inputs(pipeline, workspace, r2s_flow.recorded_robots)
        item = robots['robots'][0]
        self.assertEqual(item['scene']['position'], [0, 0, 0])
        self.assertEqual(item['scene']['initial_joints'], {f'joint{i}': 0 for i in range(1, 8)})
        self.assertEqual(item['gripper']['map'], [[0, 0], [1, 255]])
        self.assertEqual(item['tcp'], dict(site='assembly_tcp'))
        stamp = Path(item['scene']['pack']).stat().st_mtime_ns
        driver_stage.prepare_inputs(pipeline, workspace, r2s_flow.recorded_robots)
        self.assertEqual(Path(item['scene']['pack']).stat().st_mtime_ns, stamp)
        self.assertLess(len(summary.encode()), 1024)
        self.assertIn('80 txt', summary)
        self.assertNotIn('frame-0.txt', summary)
        self.assertIn('3 frames, 2.00 s by timestamps (container 60 fps)', summary)
        self.assertIn('3 frames, 0.05 s, 60 fps (container)', summary)
        self.assertEqual(read(workspace/'inputs_summary.json')['recording']['samples'], 2)
        values = dict(robot_spec=robots, inputs_summary=summary, task_text=text,
            inputs_dir=self.inputs, manifest='manifest.json', scene_root='scene', output_root='checks',
            env_config='env.json', budgets={})
        from ars.agent_workflows_verified.profiles import load
        for name in ('video-task', 'video-replay', 'video-scene'):
            prompt = driver_stage.recon_prompt(pipeline, load(name), values, self.root, self.root/'store', self.root/'handoff.json',
                r2s_flow.camera_values)
            self.assertNotIn('{{', prompt)
            self.assertIn(summary, prompt)
            if name != 'video-scene':self.assertIn(item['scene']['pack'], prompt)
            # Verified text: package-relative links (refs/, flows/) that resolve in the assembled docs dir.
            from ars.agent_workflows_verified import blocks
            self.assertNotIn(blocks.ROOT.as_posix(), prompt)
            if name != 'video-scene':self.assertIn('](refs/motion.md)', prompt)
            for target in re.findall(r'\]\(((?:refs|flows)/[^)#]+)', prompt):
                self.assertTrue((self.root/'agent'/target).exists(), target)

    def test_recon_docs_name_only_real_tools(self):
        """real2sim's verified flow text and the refs name only registered tools."""
        import re
        from ars.front.agent_terminal.tools.core import TOOLS
        from ars.agent_workflows_verified import blocks
        joints = {'ars_base_x'}  # virtual base joint names, not tools
        for path in [*blocks.ROOT.glob('flows/real2sim/*.md'), *blocks.ROOT.glob('refs/*.md')]:
            for name, prefix in re.findall(r'(?<![\w./{-])(ars_[a-z0-9_]+)(\*?)', path.read_text(encoding='utf-8')):
                known = any(tool.startswith(name) for tool in TOOLS) if prefix else name in TOOLS or name in joints
                self.assertTrue(known, f'{path.name} names unregistered tool {name}{prefix}')

    def test_prefix_validation_and_cli_before_ports(self):
        for length in range(1, len(STAGES)+1):
            self.assertEqual(select_stages(','.join(STAGES[:length])), STAGES[:length])
        self.assertEqual(select_stages('recon,seal,episodes,assemble'), ('recon', 'seal', 'episodes', 'assemble'))
        for invalid in ('', 'unknown', 'seal', 'recon,episodes', 'recon,seal,assemble', 'seal,recon', 'recon,recon', 'recon,'):
            with self.subTest(stages=invalid):
                with self.assertRaisesRegex(ValueError, 'ordered prefix'):
                    Pipeline(self.root/'missing', self.root/'unused', ports=None, stages=invalid)
                with patch('ars.front.cli.main.pipeline_ports') as ports, patch('ars.agent_workflows_verified.driver.run.run') as run, \
                        redirect_stderr(io.StringIO()):
                    self.assertEqual(main(['pipeline', 'run', '--input', str(self.inputs),
                        '--out', str(self.root/'unused'), '--stages', invalid]), 2)
                    ports.assert_not_called()
                    run.assert_not_called()
        self.assertFalse((self.root/'unused').exists())

    def test_cli_selection_default_and_exit(self):
        for args, stages, state in [([], SCENE_STAGES, 'succeeded'), (['--stages', 'recon'], ('recon',), 'succeeded'),
                                    (['--stages', 'recon'], ('recon',), 'budget')]:
            with patch('ars.front.cli.main.pipeline_ports', return_value=None), \
                    patch('ars.agent_workflows_verified.driver.run.run', return_value=dict(state='partial', selection_state=state)) as run, \
                    redirect_stdout(io.StringIO()):
                code = main(['pipeline', 'run', '--input', str(self.inputs), '--out', str(self.root/'run'), *args])
            self.assertEqual(code, 0 if state == 'succeeded' else 1)
            self.assertEqual(run.call_args.kwargs['stages'], stages)


class ProfileSelection(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='profiles-', dir=os.environ.get('ARS_TEST_TMP')))
        probe = patch('ars.agent_workflows_verified.driver.input_summary.video_info',
                      return_value=dict(fps=30, frames=3, duration_s=.1, resolution=[32, 24]))
        probe.start()
        self.addCleanup(probe.stop)

    def inputs(self, name, video=False, scan=False, recording=False, text='Reconstruct the scene.'):
        path = self.root/name
        path.mkdir()
        (path/'task.md').write_text(text, encoding='utf-8')
        if video:(path/'source.mp4').write_bytes(b'fixture')
        if scan:write(path/'cameras.json', dict(source_scan_mesh=dict(file='scan.ply')))
        if recording:write(path/'recording.json', dict(control=dict(t_s=[0, .1]),
            actions=dict(joint_position=[[0], [.1]], gripper_position=[0, 1])))
        return path

    def test_routing_table(self):
        from ars.agent_workflows_verified.profiles import route, load, IDS
        rows = [(True, False, False, False, {'video-replay'}),
                (False, True, False, True, {'video-task'}),
                (False, True, False, False, {'video-scene'}),
                (False, False, True, False, {'scan-scene'}),
                (False, True, True, False, {'video-scene', 'scan-scene'}),
                (False, True, True, True, {'video-task'})]
        for i, (recording, video, scan, robot, expected) in enumerate(rows):
            text = 'Robots: supplied arm' if robot else 'Reconstruct the scene.'
            path = self.inputs(str(i), video, scan, recording, text)
            self.assertEqual(route(path, text), (expected, None))
        for name in IDS:self.assertEqual(load(name)['id'], name)

    def test_scene_profiles_get_the_scene_lines(self):
        spec = dict(status='provisioned', reason='fixture', robots=[])
        for name in ('video-scene', 'scan-scene'):
            with self.subTest(profile=name):
                path = self.inputs(name, video=name == 'video-scene', scan=name == 'scan-scene')
                pipeline = Pipeline(path, self.root/(name+'-run'), ports=None)
                values = dict(task_text='t', inputs_dir=path, manifest='m', scene_root=str(self.root/'s'), output_root='o',
                              env_config=str(self.root/'env.json'), robot_spec=spec, inputs_summary='{}', budgets={'tokens': 1})
                prompt = driver_stage.recon_prompt(pipeline, pipeline.profile, values, self.root, self.root/'store', self.root/'handoff.json',
                r2s_flow.camera_values)
                # FLOW.md goes first, resident; then the run values and the scene-only lines.
                self.assertTrue(prompt.startswith('# real2sim flow\n'))
                self.assertIn(f'- Profile: `{name}`', prompt)
                self.assertIn(f'- Inputs (read-only): `{path}` | Manifest: `m`', prompt)
                self.assertIn('let the driver seal `.arsscene` without a plan', prompt)
                goal = prompt.split('## Goal\n', 1)[1].split('\n## ', 1)[0]
                self.assertEqual([l for l in goal.splitlines() if l.startswith('- **')][0][:16], '- **Scene only**')
                for absent in ('- Robots: ', 'reserve room for trials'):
                    self.assertNotIn(absent, prompt)
                self.assertIn('write `'+str(self.root/'handoff.json')+'` as `{}`; the driver checks and packs', prompt)

    def test_start_texts_have_flow_resident_and_no_forced_reads(self):
        import re
        from ars.base.contracts.agent import docs_index
        path = self.inputs('video-scene', video=True)
        pipeline = Pipeline(path, self.root/'guides-run', ports=None)
        spec = dict(status='provisioned', reason='fixture', robots=[dict(scene=dict(name='robot_1', pack='packs/x'))])
        values = dict(task_text='t', inputs_dir=path, manifest='m', scene_root='s', output_root='o',
                      env_config=str(self.root/'env.json'), robot_spec=spec, inputs_summary='{}', budgets={'tokens': 1})
        refs = [f'refs/{r}.md' for r in ('look', 'motion', 'scene', 'trial')]
        docs = self.root/'agent'
        from ars.agent_workflows_verified.profiles import load
        for name in ('scan-scene', 'scan-task', 'video-replay', 'video-scene', 'video-task'):
            with self.subTest(profile=name):
                prompt = driver_stage.recon_prompt(pipeline, load(name), values, self.root, self.root/'store', self.root/'handoff.json',
                r2s_flow.camera_values)
                self.assertTrue(prompt.startswith('# real2sim flow\n'))
                self.assertNotIn('In this turn, before other work', prompt)
                self.assertLessEqual({*refs, 'flows/real2sim/FLOW.md'}, set(docs_index.indexed(docs)))
                self.assertNotIn('{{', prompt)
        for doc in docs.rglob('*.md'):
            self.assertIsNone(re.search(r'<!-- !?\w+ -->', doc.read_text(encoding='utf-8')), doc)

    def test_invalid_override_warns_and_is_recorded(self):
        from ars.agent_workflows_verified.profiles import route
        text = 'profile: scan-task\nReconstruct the scene.'
        path = self.inputs('invalid', video=True, text=text)
        with self.assertWarnsRegex(UserWarning, 'ignored'):
            self.assertEqual(route(path, text), ({'video-scene'}, None))
        pipeline = Pipeline(path, self.root/'run', ports=None)
        pipeline.save()
        self.assertIn('ignored', read(pipeline.summary_path)['warnings'][0])
        self.assertEqual(pipeline.route_source, 'only')

    async def test_first_turn_falls_back_and_continues(self):
        from ars.agent_workflows_verified.profiles import pin
        path = self.inputs('ambiguous', video=True, scan=True)
        pipeline = Pipeline(path, self.root/'run', ports=None)
        workspace = self.root/'workspace'
        workspace.mkdir()
        write(workspace/'workspace.json', {})
        choices = {name: dict(pin=pin(name), result=dict(prompt=dict(text=name))) for name in pipeline.allowed}
        write(workspace/'route-config.json', dict(choices=choices, workspace_path=str(workspace/'workspace.json')))
        editor = SimpleNamespace(turn=AsyncMock())
        prompt = await r2s_flow.route_turn(pipeline, editor, 1, workspace)
        self.assertEqual(prompt, 'video-scene')
        self.assertEqual(pipeline.stages, ('recon', 'seal'))
        self.assertEqual(read(workspace/'route.json')['route_source'], 'fallback')
        self.assertEqual(read(workspace/'workspace.json')['profile'], pin('video-scene'))
        self.assertEqual(read(pipeline.summary_path)['route_source'], 'fallback')
        editor.turn.assert_awaited_once()

    async def scene_pipeline(self, replay=False, status=None, rest=None):
        from contextlib import asynccontextmanager
        from ars.agent_workflows_verified.driver.stage import Stage
        path = self.inputs('replay' if replay else 'scene', video=True, recording=replay)
        repo = SimpleNamespace(prepare_agent_dir=lambda: None, head=lambda: 'a'*40)
        ports = SimpleNamespace(provision_robots=provision, SceneRepo=SimpleNamespace(open=lambda path: repo),
            canonical=lambda value: b'fixture', read_scene_manifest=lambda path: {}, read_scene_plan_id=lambda path: None,
            read_scene_rest=lambda path: rest)
        pipeline = Pipeline(path, self.root/'run', ports=ports)
        pipeline.candidate = 'a'*40
        calls = []
        async def command(stage, *args):
            calls.append(args)
            if 'init' in args:
                scene = stage.root/'workspace/scene'
                scene.mkdir(parents=True)
                (scene/'scene.json').write_text('{}')
            if 'ars.agent_workflows_verified.checks.run' in args:
                for name in pipeline.agent.seal_modules():
                    rows = [dict(id='GEN-07', verdict='pass')] if name == 'final' else []
                    write(self.root/'checks/verdicts'/f'{name}.json', dict(verdicts=rows))
        fake = SimpleNamespace(directory=self.root/'editor', start=AsyncMock(return_value=1), build_handoff=AsyncMock(return_value={}))
        @asynccontextmanager
        async def editor(*args, **kwargs):yield fake
        ws = SimpleNamespace(run_dir=lambda commit: self.root/'checks')
        with patch('ars.base.process.stability.StabilityWatch.for_repo') as watch, \
             patch.object(Stage, 'command', command), patch.object(r2s_flow, 'open_editor', editor), \
             patch('ars.agent_workflows_verified.scene_tools.workspace.Workspace', return_value=ws):
            watch.return_value.wait.return_value = status or dict(failure=None)
            success = await pipeline.stage('recon', pipeline.flow.STAGES['recon'])
            if success:await pipeline.stage('seal', pipeline.flow.STAGES['seal'])
        return pipeline, calls, fake

    async def test_video_scene_seals_without_plan(self):
        pipeline, calls, fake = await self.scene_pipeline()
        self.assertEqual(pipeline.stages, ('recon', 'seal'))
        self.assertEqual(pipeline.summary['stages']['seal']['state'], 'succeeded')
        seal = next(args for args in calls if 'seal' in args)
        self.assertNotIn('--plan', seal)
        self.assertIn('--profile', calls[0])
        fake.build_handoff.assert_awaited_once()
        self.assertFalse(any(args[0] == '-c' for args in calls))

    async def test_summary_shows_the_rest_answer_of_the_sealed_scene(self):
        reason = 'cup tips over near (0.00, 0.00, 0.10): unstable contact on tray. It turned 5 deg (limit 2 deg).'
        found = dict(verdict='fail', reason=reason, horizon_s=10., findings=[dict(object='cup', action='tips over', measures=[
            dict(quantity='turned', value=5., limit=2., unit='deg')])])
        short = dict(verdict='incomplete', reason='rest check incomplete: 1.00 of 10.00 simulated seconds', findings=[], horizon_s=1.)
        clean = dict(verdict='pass', reason=None, findings=[], horizon_s=10.)
        for i, rest in enumerate((found, short, clean)):
            with self.subTest(verdict=rest['verdict']):
                self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
                pipeline, _, _ = await self.scene_pipeline(rest=rest)
                summary = read(pipeline.summary_path)
                self.assertEqual(summary['stages']['seal']['state'], 'succeeded')
                self.assertEqual(summary['stages']['seal']['result']['rest'], rest)
                self.assertEqual([w for w in summary['warnings'] if 'rest check' in w],
                                 [] if rest is clean else [f"Sealed scene, rest check {rest['verdict']}: {rest['reason']}"])

    async def test_gate_stops_diverged_physics_only(self):
        for status, reasons in ((dict(failure='cup tips over near (0.00, 0.00, 0.10).'), []),
                                (dict(failure='cup has a non-finite pose', invalid='cup has a non-finite pose'),
                                 ['physics diverges at rest: cup has a non-finite pose'])):
            with self.subTest(status=status):
                self.root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
                gates = []

                async def until(run, stage, editor, session, workspace, scene, store, built, raw, trial, accepted, **_):
                    gates.append(await driver_seal.seal_gate(run, stage, workspace, scene, store, trial, accepted, built))
                    raise RuntimeError('gate read')
                with patch.object(r2s_flow, 'until_sealable', until):
                    await self.scene_pipeline(status=status)
                self.assertEqual(gates[0]['reasons'], reasons)
                self.assertEqual([r['id'] for r in gates[0]['rows']], ['PHY-02b'] * len(reasons))

    async def test_video_replay_dispatches_and_fails_cleanly(self):
        with patch.object(r2s_flow, 'replay_trials', new=AsyncMock(side_effect=RuntimeError('fixture replay failed'))) as replay:
            pipeline, calls, fake = await self.scene_pipeline(replay=True)
        replay.assert_awaited_once()
        self.assertEqual(pipeline.summary['stages']['recon']['state'], 'failed')
        self.assertEqual(pipeline.summary['failures'][-1]['reason'], 'fixture replay failed')
        self.assertFalse(any('seal' in args for args in calls))
        fake.build_handoff.assert_awaited_once()


if __name__ == '__main__':unittest.main()
