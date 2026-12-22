from ars.front.cli.main import pipeline_ports
"""Scripted agents, real editor/worker, a one-joint robot and the production pipeline."""
import asyncio
import ast
from contextlib import suppress
import hashlib
from io import BytesIO
import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid

import aiohttp
import av
from PIL import Image, ImageDraw
import warp as wp

from ars.front.agent_terminal.backend.select import AgentBackend
from ars.agent_workflows_verified.driver.base import CHECKS_CLI
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage, read, write
from ars.agent_workflows_verified.scene_tools.workspace import Workspace
from ars.base.project.store import ProjectStore
from ars.base.project.sealed_scene import read_scene_plan_id
from ars.base.project.plan import save_plan
from ars.base.project.scene_repo import SceneRepo
from ars.base.project.media import Video
from test_worker_lifecycle import NoWorkerLeft

# Rows only the agent's own evidence can pass (main's driver.seal.AGENT_WRITTEN, removed by rubric v2): the scripted
# seal gate fails them so the auto-finalize warnings are known.
AGENT_WRITTEN = frozenset({'GEN-07', 'VIS-09', 'VIS-10'})


def reference_video(path):
    video = Video(path, (160, 96), fps=100)
    for offset in (0, 0, 5):
        frame = Image.new('RGB', (160, 96), 'gray')
        draw = ImageDraw.Draw(frame)
        draw.rectangle((23+offset, 39, 65+offset, 57), fill='steelblue')
        draw.rectangle((67+offset, 39, 109+offset, 57), fill='coral')
        video.write(frame)
    video.close()


def fixture(root):
    model = root/'arm'
    model.mkdir()
    (model/'model.xml').write_text('''<mujoco model="arm"><compiler angle="radian"/>
      <worldbody><body name="base" pos="0 0 .4"><body name="link">
      <joint name="hinge" type="slide" axis="1 0 0" range="0 .2" damping="5"/>
      <geom name="shape" rgba=".2 .5 .8 1" type="box" size=".05 .02 .02" density="500"/><site name="tool"/>
      </body></body></worldbody><actuator><position name="drive" joint="hinge" kp="1000" ctrlrange="0 .2"/>
      </actuator><keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>''')
    pack = root/'packs/arm'
    pack.mkdir(parents=True)
    write(pack/'semantics.json', dict(home='home', joint_groups=dict(arm=['hinge']),
        tcp_frames=dict(default=dict(site='tool', joints=['hinge'], actuators=['drive']))))
    write(pack/'manifest.json', dict(schema_version=2, id='arm', source='fixture', entry='arm/model.xml',
        semantics='semantics.json', semantics_sha256=hashlib.sha256((pack/'semantics.json').read_bytes()).hexdigest()))
    target = root/'target'
    target.mkdir()
    (target/'model.xml').write_text('''<mujoco model="target"><compiler angle="radian"/>
      <worldbody><body name="target" pos=".101 0 .4"><joint name="slide" type="slide" axis="1 0 0"
      range="0 .08" damping="1"/><geom rgba=".9 .4 .3 1" name="shape" type="box" size=".05 .02 .02" density="500"/>
      </body></worldbody></mujoco>''')
    target_pack = root/'packs/target'
    target_pack.mkdir()
    write(target_pack/'semantics.json', {})
    write(target_pack/'manifest.json', dict(schema_version=2, id='target', source='fixture', entry='target/model.xml',
        semantics='semantics.json', semantics_sha256=hashlib.sha256((target_pack/'semantics.json').read_bytes()).hexdigest()))
    camera = dict(id='fixed', model='pinhole', width=160, height=96,
        intrinsics=dict(fx=160, fy=160, cx=80, cy=48),
        mount=dict(kind='world', position=[.08, 0, .78], quaternion=[1, 0, 0, 0]))
    write(root/'scene.json', dict(camera_rig=dict(schema='ars.camera-rig.v1', cameras=[camera]), schema_version=1, solver='mujoco', control_hz=100, substeps=2,
        bodies=[], robots=[dict(name='arm', pack='packs/arm/manifest.json',
        source_root='.',
        position=[0,0,0], quaternion=[0,0,0,1])], objects=[dict(name='target', pack='packs/target/manifest.json',
        pack_sha256=hashlib.sha256((target_pack/'manifest.json').read_bytes()).hexdigest(), source_root='.',
        position=[0,0,0], quaternion=[0,0,0,1])], rules=[]))
    repo = SceneRepo.open(root/'scene.json')
    repo.ensure_gitignore()
    (root/'log.md').write_text('## Understanding\nThe arm pushes a sliding target.\n\n'
                               '## Build 1\nAdded the robot, target and fixed camera.\n')
    repo.commit('scripted robot fixture', {})


TRIAL_SUCCEEDED = 'Trial succeeded. Finalize from `'  # agent_workflows_verified/events/trial-succeeded.md


class ScriptedAgent(AgentBackend):
    name, label = 'codex', 'Scripted agent (no model)'
    started = []
    initial_student_inputs = []
    student_catalogues = []
    first_joint_values = []
    teacher_plans = []

    @classmethod
    def locate(cls, environ):return ['scripted'], None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.thread, self.turn = uuid.uuid4().hex, None
        self.usage = dict(input=0, output=0)
        self.info, self.tasks, self.recorder = {}, [], None
        self.n = 0

    async def start(self):
        self.started.append((self.thread, self.config.tier))
        self.emit('session', state='idle', backend=self.name)

    def diagnostics(self):return {}

    async def request(self, method, params):
        async with aiohttp.ClientSession() as http:
            async with http.post(self.ars['url'], headers={'Authorization':'Bearer '+self.ars['token']},
                json=dict(jsonrpc='2.0', id=uuid.uuid4().hex, method=method, params=params)) as response:
                result = await response.json()
        if 'error' in result:raise RuntimeError(str(result['error']))
        return result['result']

    async def call(self, name, **arguments):
        result = await self.request('tools/call', dict(name=name, arguments=arguments))
        if result['isError']:raise RuntimeError(str(result['content']))
        return json.loads(next(block['text'] for block in result['content'] if block['type']=='text'))

    async def send(self, text, image=None):
        self.n += 1
        self.turn = str(self.n)
        self.emit('session', state='busy', backend=self.name)
        self.emit('message', id='user-'+str(self.n), role='user', text=text, final=True)
        task = asyncio.create_task(self.work(text))
        self.tasks.append(task)

    async def work(self, text):
        try:
            await self.script(text)
            usage = self.usage or dict(input=0, output=0)  # the service clears usage on a new policy thread
            self.usage = dict(input=usage['input']+20, output=usage['output']+10)
            turn, self.turn = self.turn, None
            self.emit('done', turn=turn, status='completed', usage=self.usage)
            self.emit('session', state='idle', backend=self.name)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.emit('error', code='SCRIPT_FAILED', message=str(exc))

    async def script(self, text):
        root = self.config.cwd
        if text.startswith('# ') and 'Handoff: write `' in text:  # sessions/build.md
            fixture(root/'scene')
            goal = dict(kind='object_joint', subject='target/target/worldbody/target/slide', lower=.005, upper=.3)
            write(root/'task.json', dict(schema='ars.task.v2', name='move-arm', goal=goal, max_steps=200,
                budgets=dict(wall_s=90), instructions=['Move the arm.'], text='Move the arm.', roles=[dict(role='student', tier=3)]))
            store = ProjectStore.open(root/'plan-store')
            source = Path(Workspace(root/'scene').config['inputs']['root'])/'video.mp4'
            with av.open(str(source)) as video:
                frame = BytesIO()
                next(video.decode(video=0)).to_image().save(frame, format='PNG')
            plan = dict(schema='ars.recon-plan.v1', task='Move the arm.', video=dict(sha256=store.put_bytes(source.read_bytes()), fps=100),
                steps=[dict(id='move', text='Move the arm.', keyframes=[dict(t_s=0, frame=0, sha256=store.put_bytes(frame.getvalue()), camera='fixed')],
                sim_shots=[], done_when=goal,
                key_poses=[], evidence={})])
            identity = save_plan(store, plan)
            write(root/'plan.json', plan)
            write(root/'handoff.json', dict(plan_id=identity, start='cold'))
        elif text.startswith('Trial ') and ' is running on candidate ' in text:  # trial-start event
            await self.call('ars_step', count=1)  # record the starting pose before the push
            await self.call('ars_actuators', instance='arm', values={'drive':.05})
            while True:
                await self.call('ars_step', count=1)
                await asyncio.sleep(.025)
        elif text.startswith(TRIAL_SUCCEEDED):  # trial-succeeded event
            # Missing geometric evidence is unknown; the real F1 Outcome remains the acceptance gate.
            trial = ast.literal_eval(text.removeprefix(TRIAL_SUCCEEDED).split('` (', 1)[0])
            shot = await self.final_records(root/'scene', trial)
            store = ProjectStore.open(root/'plan-store')
            plan = read(root/'plan.json')
            plan['steps'][0]['sim_shots'] = [dict(sha256=store.put_bytes(shot.read_bytes()), camera='fixed', state='start')]
            plan['trial_binding'] = dict(plan_id=read(trial['task_path'])['plan_id'],
                task_sha256=hashlib.sha256(Path(trial['task_path']).read_bytes()).hexdigest(),
                outcome_sha256=hashlib.sha256(Path(trial['outcome_path']).read_bytes()).hexdigest())
            plan['review'] = dict(flags=['Observed successful trial '+trial['outcome']['episode_id']])
            identity = save_plan(store, plan)
            write(Path(text.rsplit('Write `', 1)[1].split('`', 1)[0]), dict(plan_id=identity, start='cold'))
        elif text.startswith('Post-episode semantic leak review'):  # teacher_student sessions/semantic-review.md
            episode_id, run_dir = re.search(r'^Episode: `([^`]+)` \| `run_dir`: `([^`]+)`', text, re.M).groups()
            listed = await self.call('ars_interventions', run_dir=run_dir)
            intervention = listed['interventions'][0]
            flag = await self.call('ars_flag_intervention', intervention_id=intervention['intervention_id'],
                                   reason='scripted review finding', severity='info', run_dir=run_dir)
            write(root/('review-'+episode_id+'.json'), dict(episode_id=episode_id, findings=[flag['flag']]))
        elif self.config.tier == 2:
            # The episodes stage runs the S1 rollout: its first teacher prompt starts with 'Task:', later inputs are
            # JSON event notices; the episode closes when the teacher ends it after the successful attempt.
            if text.startswith('Task:'):
                self.teacher_plans.append(await self.call('ars_plan_read', text_only=True))
                await self.call('ars_student_policy_write', policy=dict(schema='ars.agent-policy.v1', robot='arm',
                    action_space='joint', joint=dict(mode='absolute', max_delta_rad=.2)))
                await self.call('ars_student_send', text='Move your arm a little.')
                return
            if text.startswith('{'):
                notice = json.loads(text)
                if notice.get('event') == 'attempt_ended' and notice['outcome']['state'] == 'succeeded':
                    await self.call('ars_episode_end', reason='scripted: the attempt succeeded')
                return
            await asyncio.Event().wait()
        elif self.config.tier == 3:
            names = {tool['name'] for tool in (await self.request('tools/list', {}))['tools']}
            self.student_catalogues.append(names)
            if len(self.initial_student_inputs) == 0:self.initial_student_inputs.append(text)
            # The policy refresh and teacher hint are separate inputs for the same movement.
            if 'Move your arm a little.' not in text or 'ars_act' not in names:return
            state = await self.call('ars_robot_state', robot='arm')
            self.first_joint_values.append(state)
            await self.call('ars_act', robot='arm', actuators={'drive':.05})
            # Playback uses individual owner steps; the trial explicitly uses count=1.
            await self.call('ars_play')
            await asyncio.Event().wait()

    async def final_records(self, scene, trial):
        stage = scene/'.agent'
        render = await self.call('ars_recording_render', renderer='nyx_fast', samples=trial['samples_path'],
            out=trial['outcome']['episode_id']+'.mp4', cameras=['fixed'], stills=[0, .01, .02],
            width=160, height=96, fps=100)
        while render.get('status') == 'RUNNING':  # a background render: its result comes on a later reply
            await asyncio.sleep(.2)
            reply = await self.call('ars_scene_revisions', limit=1)
            done = reply.get('finished_calls', {}).get(render['call_id'])
            if done is not None:
                if 'error' in done:
                    raise RuntimeError(done['error'])
                render = done['result']
        files = {}

        def record(name):
            destination = 'evidence/final/'+Path(name).name
            files[destination] = name
            return destination

        rows = []
        source = Path(Workspace(scene).config['inputs']['root'])/'video.mp4'
        with av.open(str(source)) as video:
            for frame, still in zip(video.decode(video=0), render['stills'], strict=True):
                real = frame.to_image()
                with Image.open(stage/still['path']) as sim:
                    pair = Image.new('RGB', (real.width+sim.width, real.height))
                    pair.paste(real)
                    pair.paste(sim, (real.width, 0))
                index = len(rows)
                name = f'comparison-{index}.png'
                pair.save(stage/name)
                rows.append(dict(frame=index, camera=still['view'], still=record(still['path']), side_by_side=record(name)))
        write(stage/'final_render.json', dict(schema='ars.recon-final-render.v1', renders=[record(render['summary'])],
            comparisons=rows))  # the final video is the seal stage's (agent_workflows_verified/scene_tools/final_video.py)
        sample_file = Path(trial['samples_path'])
        shutil.copyfile(sample_file, stage/sample_file.name)
        record(sample_file.name)
        record('final_render.json')
        log = (scene/'log.md').read_text(encoding='utf-8')
        (stage/'log.md').write_text(log+'The arm pushed the sliding target into the requested joint interval.\n'
            '\n## Understanding\nThe fixed camera shows a sliding arm pushing the adjacent target along its rail.\n'
            '\n## Appearance 1\nThe three overhead views show both blocks beside each other. The reference uses flat '
            'colors while the rendered blocks have shading.\n', encoding='utf-8')
        await self.call('ars_scene_write_records', files={**files, 'log.md':'log.md'})
        return stage/render['stills'][0]['path']

    async def new_thread(self, instructions):
        self.thread = uuid.uuid4().hex
        self.usage = dict(input=0, output=0)

    async def steer(self, text, images=None, *, client_id):
        return dict(state='queued', reason='scripted backend does not steer')

    async def interrupt(self):
        turn=self.turn
        for task in self.tasks:
            task.cancel()
            with suppress(asyncio.CancelledError):await task
        self.turn = None
        if turn is not None:
            self.emit('done',turn=turn,status='interrupted',usage=self.usage)
            self.emit('session',state='idle',backend=self.name)

    async def close(self):
        await self.interrupt()
        self.emit('session', state='closed', backend=self.name)


class SealRepairAgent(ScriptedAgent):
    repairs = []
    mode = 'physics'

    async def script(self, text):
        root = self.config.cwd
        if text.startswith('Seal check done.'):  # events/seal-warnings.md
            self.repairs.append(text)
            if self.mode == 'plan':
                plan = read(root/'plan.json')
                plan['steps'][0]['done_when']['upper'] -= .01
                identity = save_plan(ProjectStore.open(root/'plan-store'), plan)
                write(root/'plan.json', plan)
                write(root/'seal-plan.json', dict(plan_id=identity, start='cold'))
                return
            if self.mode == 'evidence':
                write(root/'scene/evidence/target.json', dict(object='target', limitations=['scripted evidence repair']))
            else:
                scene = read(root/'scene/scene.json')
                scene['objects'][0]['position'][1] = .001
                write(root/'scene/scene.json', scene)
            SceneRepo.open(root/'scene/scene.json').commit('Repair seal blocker', {})
        elif 'let the driver seal `.arsscene` without a plan' in text:  # sessions/build.md, scene-only
            fixture(root/'scene')
            write(root/'handoff.json', {})
        else:
            await super().script(text)


@unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable: the final renders are drawn with Nyx')
class PipelineIntegration(NoWorkerLeft, unittest.IsolatedAsyncioTestCase):
    async def test_seal_repair_in_same_session_with_and_without_trial(self):
        for mode in ('physics', 'plan', 'evidence', 'none'):
            with self.subTest(mode=mode):
                trial = mode != 'none'
                root = Path(tempfile.mkdtemp(prefix='pipeline-seal-', dir=os.environ['ARS_TEST_TMP']))
                inputs = root/'inputs'
                inputs.mkdir()
                (inputs/'task.md').write_text('Move the arm.\nRobots: fixture arm.' if trial else 'Reconstruct the scene.')
                reference_video(inputs/'video.mp4')
                SealRepairAgent.started.clear()
                SealRepairAgent.repairs.clear()
                SealRepairAgent.mode = mode
                pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon')
                pipeline.device = 'cpu'
                calls = []
                original = Stage.command
                async def command(stage, *args):
                    if CHECKS_CLI not in args or 'pre-trial' in args:  # stub only the seal-gate check run
                        return await original(stage, *args)
                    calls.append(args)
                    scene = Path(args[args.index('--scene')+1])
                    directory = Workspace(scene).run_dir(SceneRepo.open(scene/'scene.json').head())
                    if trial:
                        binding = read(directory/'inputs/task.json')['driver_trial']
                        self.assertEqual(binding['commit'], SceneRepo.open(scene/'scene.json').head())
                        self.assertEqual(binding['scene_sha256'], hashlib.sha256((scene/'scene.json').read_bytes()).hexdigest())
                        self.assertEqual(binding['physical_identity'], pipeline.ports.evidence_identity(
                            SceneRepo.open(scene/'scene.json'), binding['commit'], root/f'identity-{len(calls)}', live_sources=True))
                    from ars.agent_workflows_verified.checks import MODULE_ITEMS
                    for name in pipeline.agent.seal_modules():
                        rows = [dict(id=item, verdict='pass') for item in MODULE_ITEMS[name]]
                        if len(calls) == 1:
                            for row in rows:
                                if row['id'] == ('PHY-09' if trial else 'COL-01'):
                                    row.update(verdict='fail', target='target', reason='scripted seal mismatch')
                        write(directory/'verdicts'/f'{name}.json', dict(verdicts=rows))
                with patch('ars.front.agent_terminal.session.service.BACKENDS', [SealRepairAgent]), patch.object(Stage, 'command', command):
                    summary = await pipeline.run()
                self.assertEqual(summary['stages']['recon']['state'], 'succeeded', summary)
                self.assertEqual(len(calls), 2)
                self.assertEqual(len(SealRepairAgent.started), 1)
                self.assertEqual(len(SealRepairAgent.repairs), 1)
                self.assertIn('scripted seal mismatch', SealRepairAgent.repairs[0])
                self.assertIn(summary['scorecard_path'], SealRepairAgent.repairs[0])
                count = {'physics': 2, 'plan': 2, 'evidence': 1, 'none': 0}[mode]
                self.assertEqual([o['outcome']['state'] for o in summary['outcomes']], ['succeeded']*count)
                if mode == 'plan':
                    self.assertNotEqual(*[read(o['task_path'])['plan_id'] for o in summary['outcomes']])
                if mode == 'physics':
                    self.assertNotEqual(*[read(o['task_path'])['scene_sha256'] for o in summary['outcomes']])

    async def test_scripted_recon_trial_and_student_succeed(self):
        root = Path(tempfile.mkdtemp(prefix='pipeline-chain-', dir=os.environ['ARS_TEST_TMP']))
        inputs = root/'inputs'
        inputs.mkdir()
        (inputs/'task.md').write_text('Move the arm.\nRobots: fixture arm.', encoding='utf-8')
        reference_video(inputs/'video.mp4')
        for field in ('started','initial_student_inputs','student_catalogues','first_joint_values','teacher_plans'):
            getattr(ScriptedAgent, field).clear()
        pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon,seal,episodes,review,assemble')
        pipeline.device = 'cpu'
        from ars.front.agent_terminal.tools import calls  # the proof render goes on in the background (finished_calls)
        with patch('ars.front.agent_terminal.session.service.BACKENDS', [ScriptedAgent]), patch.object(calls, 'BACKGROUND_S', 0):
            summary = await pipeline.run()
        self.assertIn(summary['state'], ('succeeded','partial'), summary)
        self.assertEqual(summary['stages']['recon']['state'], 'succeeded', summary)
        self.assertEqual([o['outcome']['state'] for o in summary['outcomes']], ['succeeded','succeeded'])
        sealed = summary['stages']['seal']['result']
        self.assertTrue(Path(sealed['scene']).is_file())
        self.assertEqual(read_scene_plan_id(sealed['scene']), sealed['plan_id'])
        self.assertEqual(ScriptedAgent.teacher_plans[0]['plan_id'], sealed['plan_id'])
        self.assertTrue(all('ars_plan_read' not in names for names in ScriptedAgent.student_catalogues))
        # The task card statement, not task.md: once, in the first turn, whether the hint or the driver starts it.
        notice, *first = ScriptedAgent.initial_student_inputs[0].split('\n\n')
        self.assertTrue(notice.startswith('[ARS notice]'), notice)
        self.assertIn(first, (['Task: Move the arm.', 'Move your arm a little.'], ['Move the arm.']))
        self.assertEqual(ScriptedAgent.first_joint_values[0]['step'], 0)
        self.assertTrue(all(abs(joint['q']) < 1e-7 for joint in ScriptedAgent.first_joint_values[0]['proprio']['joints'].values()))
        self.assertEqual([tier for _, tier in ScriptedAgent.started], [1,2,3,1])
        self.assertEqual(summary['stages']['review']['state'], 'succeeded', summary)
        trial, episode = summary['outcomes']
        from ars.base.project.plan import read_plan
        recon = summary['stages']['recon']['result']
        plan = read_plan(ProjectStore.open(Path(recon['cwd'])/'plan-store'), sealed['plan_id'])
        initial_id = read(trial['task_path'])['plan_id']
        self.assertNotEqual(initial_id, sealed['plan_id'])
        self.assertEqual(plan['trial_binding']['plan_id'], initial_id)
        self.assertEqual(plan['trial_binding']['task_sha256'], hashlib.sha256(Path(trial['task_path']).read_bytes()).hexdigest())
        self.assertEqual(plan['trial_binding']['outcome_sha256'], hashlib.sha256(Path(trial['outcome_path']).read_bytes()).hexdigest())
        self.assertNotEqual(trial['outcome']['coord']['worker_session_id'], episode['outcome']['coord']['worker_session_id'])
        self.assertTrue(Path(summary['scorecard_path']).is_file())
        self.assertEqual(read(pipeline.summary_path), summary)
        if importlib.util.find_spec('ars.base.project.exec_file'):
            from ars.base.project.exec_file import read_exec_manifest
            path = summary['stages']['assemble']['result']['exec_file']
            self.assertTrue(Path(path).is_file())
            manifest = read_exec_manifest(path)
            self.assertEqual(manifest['scene_file_id'], sealed['scene_file_id'])
            self.assertEqual(manifest['plan_id'], sealed['plan_id'])
            self.assertEqual(len(manifest['episodes']), 1)
            self.assertEqual(manifest['episodes'][0]['outcome'], episode['outcome'])
            self.assertEqual(manifest['episodes'][0]['leak_flags'][0]['reason'], 'scripted review finding')
            self.assertTrue(manifest['episodes'][0]['journals'])
            self.assertNotIn('operations.sqlite', manifest['episodes'][0]['absent'])


class BudgetAgent(ScriptedAgent):
    """Runs out of tokens in the finalize turn after a successful trial and never writes its finalize records."""
    async def script(self, text):
        if text.startswith(TRIAL_SUCCEEDED):
            self.usage = dict(input=0, output=25_000_000)  # only output tokens count toward the recon limit
            await asyncio.Event().wait()
        await super().script(text)


class AutoFinalizeIntegration(NoWorkerLeft, unittest.IsolatedAsyncioTestCase):
    async def test_budget_after_successful_trial_is_auto_finalized(self):
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                root = Path(tempfile.mkdtemp(prefix='pipeline-auto-', dir=os.environ['ARS_TEST_TMP']))
                inputs = root/'inputs'
                inputs.mkdir()
                (inputs/'task.md').write_text('Move the arm.\nRobots: fixture arm.', encoding='utf-8')
                reference_video(inputs/'video.mp4')
                pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports(), stages='recon,seal')
                pipeline.device = 'cpu'
                original = Stage.command
                async def command(stage, *args):
                    if CHECKS_CLI not in args or 'pre-trial' in args:  # stub only the seal-gate check run
                        return await original(stage, *args)
                    scene = Path(args[args.index('--scene')+1])
                    repo = SceneRepo.open(scene/'scene.json')
                    directory = Workspace(scene).run_dir(repo.head())
                    self.assertEqual(read(directory/'inputs/task.json')['driver_trial']['commit'], repo.head())
                    from ars.agent_workflows_verified.checks import MODULE_ITEMS
                    for name in pipeline.agent.seal_modules():
                        rows = [dict(id=item, verdict='fail' if item in AGENT_WRITTEN or blocked and item == 'PHY-09'
                                     else 'pass', target='target',
                                     reason=f'scripted: no agent {item} evidence' if item in AGENT_WRITTEN
                                     else 'scripted penetration')
                                for item in MODULE_ITEMS[name]]
                        write(directory/'verdicts'/f'{name}.json', dict(verdicts=rows))
                with patch('ars.front.agent_terminal.session.service.BACKENDS', [BudgetAgent]), patch.object(Stage, 'command', command):
                    summary = await pipeline.run()
                recon = summary['stages']['recon']
                trial = summary['outcomes'][0]
                self.assertEqual(trial['outcome']['state'], 'succeeded')
                # rubric v2: a fail never blocks; the budget auto-finalize seals and records every warning card.
                self.assertEqual(recon['state'], 'succeeded', summary)
                auto = recon['result']['auto_finalized']
                self.assertTrue(auto['reason'].startswith('budget:tokens: '), auto)
                self.assertEqual((auto['trial'], auto['episode_id']), (1, trial['outcome']['episode_id']))
                self.assertTrue(auto['warnings'])
                self.assertLessEqual({w['id'] for w in auto['warnings']}, AGENT_WRITTEN | ({'PHY-09'} if blocked else set()))
                self.assertEqual('PHY-09' in {w['id'] for w in auto['warnings']}, blocked)
                log = (Path(recon['result']['scene']).parent/'log.md').read_text(encoding='utf-8')
                self.assertIn('> driver: auto-finalized by the driver (budget): budget:tokens: ', log)
                self.assertEqual(summary['stages']['seal']['state'], 'succeeded', summary)
                sealed = summary['stages']['seal']['result']
                self.assertEqual(read_scene_plan_id(sealed['scene']), read(trial['task_path'])['plan_id'])


if __name__ == '__main__':unittest.main()
