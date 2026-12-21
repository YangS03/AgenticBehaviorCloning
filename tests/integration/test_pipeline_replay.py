"""Replay pipeline with a scripted backend; checks are isolated from reconstruction quality."""
from types import SimpleNamespace
import os
import re
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
from ars.agent_workflows_verified.driver.base import CHECKS_CLI
from ars.agent_workflows_verified.driver.run import Pipeline
from ars.agent_workflows_verified.driver.stage import Stage, read, write
from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified.scene_tools.workspace import Workspace
from ars.base.project.scene_repo import SceneRepo
from ars.base.project.sealed_scene import read_scene_plan_id
from ars.front.cli.main import pipeline_ports
from ars.base.contracts.agent import budgets
from test_pipeline import ScriptedAgent
from test_replay import fixture
from test_worker_lifecycle import NoWorkerLeft


class ReplayAgent(ScriptedAgent):
    mode = 'revise'
    reviews = []
    repairs = []
    prompts = []

    async def script(self, text):
        root = self.config.cwd
        if text.startswith('# ') and 'Handoff: write `' in text:  # sessions/build.md
            recording, mapping = fixture(root/'scene')
            scene = read(root/'scene/scene.json')  # resting on the ground: TRIAL_START refuses a falling body (PHY-02b)
            scene['bodies'][0]['position'][2] = scene['ground_height'] + scene['bodies'][0]['half_extents'][2]
            write(root/'scene/scene.json', scene)
            SceneRepo.open(root/'scene/scene.json').commit('Rest the item on the ground', {})
            write(root/'task.json', dict(schema='ars.task.v2', name='replay', max_steps=1 if self.mode == 'short' else 100,
                goal=dict(kind='body_axis', subject='item', index=0, lower=.49, upper=.51), replay=mapping))
            if self.mode == 'goal-tolerance':
                task = read(root/'task.json')
                task['goal'].update(lower=.5-.031, upper=.5+.031)
                write(root/'task.json', task)
            if self.mode == 'goal-subject':  # recon5 g1: a Goal subject the scene does not have
                task = read(root/'task.json')
                task['goal']['subject'] = 'ghost'
                write(root/'task.json', task)
            if self.mode == 'uncalibrated':
                cameras = read(root.parents[3]/'inputs/cameras.json')
                cameras.update(calibration='inferred', method='scripted fixture camera',
                               provenance=dict(source='inputs/cameras.json'))
                for frame in cameras['frames']:
                    frame.update(intrinsic_matrix=[[30,0,16],[0,30,12],[0,0,1]],
                        camera_to_world_opencv=[[1,0,0,0],[0,-1,0,0],[0,0,-1,2],[0,0,0,1]],
                        status='inferred', extrinsics_verified=False)
                write(root/'cameras.inferred.json', cameras)
            write(root/'handoff.json', {})
        elif text.startswith('The replay did not start because task.json does not load as the episode task.'):
            self.repairs.append(text)
            task = read(root/'task.json')
            task['goal']['subject'] = 'item'
            write(root/'task.json', task)
        elif text.startswith('Seal check done.'):  # events/seal-warnings.md
            self.repairs.append(text)
            if self.mode == 'seal-stall':return
            if self.mode == 'seal-physics':
                scene = read(root/'scene/scene.json')
                scene['bodies'][0]['position'][0] = .501
                write(root/'scene/scene.json', scene)
            else:
                write(root/'scene/evidence/item.json', dict(object='item', limitations=['scripted evidence repair']))
            SceneRepo.open(root/'scene/scene.json').commit('Repair seal blocker', {})
        elif text.startswith(('Open-loop replay succeeded', 'Open-loop replay failed')):  # replay-* events
            evidence = read(root/f'trial-{len(self.reviews):04d}.json')
            self.reviews.append(evidence)
            self.prompts.append(text)
            if self.mode == 'plateau' and len(self.reviews) > PLATEAU_TRIALS - 1:
                return  # the plateau never stops the loop: stop writing reviews so the stall rule ends it
            if evidence['outcome']['state'] == 'failed':
                if self.mode == 'tamper':
                    path = root.parents[3]/'inputs/recording.json'
                    value = read(path)
                    value['actions']['joint_position'][0][0] += .5
                    write(path, value)
                elif self.mode == 'uncalibrated':
                    cameras = read(root/'cameras.inferred.json')
                    cameras['frames'][0]['camera_to_world_opencv'][0][3] += .1
                    write(root/'cameras.inferred.json', cameras)
                else:
                    # A real scene tool first: it refuses writes unless the editor runs the repository HEAD (once:
                    # a second identical rules write changes nothing and is refused). reload: true, since the git commit
                    # below may not follow a deferred batch (only records-only commits may).
                    if len(self.reviews) == 1:await self.call('ars_scene_set_rules', constraints=[], rules=[], reload=True)
                    scene = read(root/'scene/scene.json')
                    # plateau: a new edit every review that never reaches the Goal interval (x in [.49, .51])
                    scene['bodies'][0]['position'][0] = .3 + .01*len(self.reviews) if self.mode == 'plateau' else .5
                    write(root/'scene/scene.json', scene)
                    SceneRepo.open(root/'scene/scene.json').commit('Revise object pose', {})
            request = Path(re.findall('[Ww]rite `([^`]+)` atomically', text)[-1])  # events/replay-*.md
            write(request, dict(episode_id=evidence['outcome']['episode_id'], action='accept', reason='scripted visual review'))


PLATEAU_TRIALS = 6  # plateau mode: trials before the scripted agent stops answering


class ReplayPipelineTests(NoWorkerLeft, unittest.IsolatedAsyncioTestCase):
    async def test_revision_success_budget_and_immutable_actions(self):
        for mode in ('revise', 'short', 'budget', 'tamper', 'seal-physics', 'seal-evidence', 'seal-stall', 'goal-tolerance',
                     'goal-subject', 'uncalibrated', 'plateau'):
            with self.subTest(mode=mode):
                root = Path(tempfile.mkdtemp(prefix='replay-pipeline-', dir=os.environ['ARS_TEST_TMP']))
                inputs = root/'inputs'
                inputs.mkdir()
                (inputs/'task.md').write_text('Replay fixture.\nRobots: fixture.')
                recording, _ = fixture(root/'source-scene')
                write(inputs/'recording.json', recording)
                Image.new('RGB',(32,24),'gray').save(inputs/'frame.png')
                write(inputs/'cameras.json', dict(frames=[dict(frame_id=i, file='frame.png', width=32,height=24,
                    intrinsic_matrix=[[30,0,16],[0,30,12],[0,0,1]],
                    camera_to_world_opencv=[[1,0,0,0],[0,-1,0,0],[0,0,-1,2],[0,0,0,1]],
                    camera='exterior',t_s=t) for i,t in enumerate(recording['control']['t_s'])]))
                if mode == 'uncalibrated':
                    cameras = read(inputs/'cameras.json')
                    cameras['calibration'] = 'unknown'
                    for frame in cameras['frames']:
                        frame.update(intrinsic_matrix=None, camera_to_world_opencv=None)
                    write(inputs/'cameras.json', cameras)
                ReplayAgent.started.clear()
                ReplayAgent.reviews.clear()
                ReplayAgent.repairs.clear()
                ReplayAgent.prompts.clear()
                ReplayAgent.mode = mode
                with patch.object(Pipeline, 'robot_named', lambda self: None):  # the fixture robot is no library entry
                    pipeline = Pipeline(inputs, root/'run', ports=pipeline_ports())
                pipeline.device = 'cpu'
                if mode == 'budget':
                    write(root/'budget.json', {'episode': {'sim_steps': 2}})
                    pipeline.limits = budgets.resolve(root/'budget.json', pipeline.profile['id'])
                calls = []
                original = Stage.command
                async def command(stage, *args):
                    # 'revise' runs the real trial-start (pre-trial) check run end to end; the other modes test the
                    # driver around it, so their pre-trial runs pass by stub. The seal-gate check run is stubbed in all.
                    if CHECKS_CLI not in args or ('pre-trial' in args and mode == 'revise'):
                        return await original(stage, *args)
                    scene = Path(args[args.index('--scene')+1])
                    ws = Workspace(scene)
                    directory = ws.run_dir(SceneRepo.open(scene/'scene.json').head())
                    from ars.agent_workflows_verified.checks import MODULE_ITEMS
                    if 'pre-trial' in args:
                        for name in args[args.index('--only')+1].split(','):
                            write(directory/'verdicts'/f'{name}.pre-trial.json',
                                  dict(verdicts=[dict(id=item, verdict='pass') for item in MODULE_ITEMS[name]]))
                        return
                    calls.append(args)
                    from ars.agent_workflows_verified.checks.task import replay_check
                    from ars.agent_workflows_verified.checks.video import frame_index
                    ctx = SimpleNamespace(ws=ws, th=lambda item,key:Rubric().thresholds[item][key])
                    frame_index(ctx, read(scene/'evidence/video.json'))
                    verdict = replay_check(ctx, read(directory/'inputs/task.json'))
                    self.assertEqual(verdict[0]['verdict'], 'pass')
                    for name in pipeline.profile['checks']:
                        rows = [dict(id=item, verdict='pass') for item in MODULE_ITEMS[name] if item != 'TSK-01']
                        if mode.startswith('seal-') and (len(calls) == 1 or mode == 'seal-stall'):
                            for row in rows:
                                if row['id'] == 'COL-01':row.update(verdict='fail', target='item', measure={'error_m': .01})
                        write(directory/'verdicts'/f'{name}.json', dict(verdicts=rows + (verdict if name == 'task' else [])))
                with (patch('ars.front.agent_terminal.session.service.BACKENDS', [ReplayAgent]), patch.object(Stage,'command',command)):
                    summary = await pipeline.run()
                self.assertEqual(len(ReplayAgent.started), 1, summary)
                if mode.startswith('seal-'):
                    self.assertEqual(summary['stages']['recon']['state'], 'succeeded', summary)
                    self.assertEqual(len(calls), 2)
                    self.assertEqual(len(ReplayAgent.repairs), 1)
                    for prompt in ReplayAgent.repairs:
                        self.assertIn('COL-01', prompt)
                        self.assertIn('"target": "item"', prompt)
                        self.assertIn('error_m', prompt)
                        self.assertIn(summary['scorecard_path'], prompt)
                    self.assertEqual(len(ReplayAgent.reviews), 3 if mode == 'seal-physics' else 2)
                    self.assertEqual(summary['state'], 'succeeded', summary)
                    failed = {v['id'] for check in read(summary['scorecard_path'])['checks'] for v in check['verdicts']
                              if v['verdict'] != 'pass'}
                    self.assertEqual(failed, {'COL-01'} if mode == 'seal-stall' else set(), summary['scorecard_path'])
                elif mode in ('revise', 'short', 'goal-tolerance', 'goal-subject'):  # short: an agent max_steps below the recording length must not end the replay
                    self.assertEqual(summary['state'], 'succeeded', summary)
                    self.assertEqual([r['outcome']['state'] for r in ReplayAgent.reviews], ['failed','succeeded'])
                    self.assertEqual(len(calls), 1)
                    if mode == 'goal-tolerance':
                        self.assertEqual(ReplayAgent.repairs, [])
                    if mode == 'goal-subject':  # the episode load error goes back to the agent, naming leaf, subject and rule
                        self.assertEqual(len(ReplayAgent.repairs), 1)
                        for text in ("unknown goal body 'ghost' at goal.subject", "a top-level scene body name",
                                     "scene bodies ['item'"):
                            self.assertIn(text, ReplayAgent.repairs[0])
                    if mode == 'revise':  # generic trial diagnostics: written per trial, contacts sampled, review points to it
                        first = ReplayAgent.reviews[0]
                        result = read(first['diagnostics']['path'])
                        self.assertEqual((result['schema'], result['summary']), ('ars.trial-diagnostics.v1',
                                                                                 first['diagnostics']['summary']))
                        self.assertEqual((result['goals']['unmet'], result['contacts']['sampled']), (['goal'], True))
                        report = read(first['replay_path'])  # contact aggregates only; per-sample records stay in memory
                        contacts, samples = report['contacts'], len(report['samples']['t_s'])
                        self.assertEqual((contacts['reason'], contacts['every'], contacts['sampled'], 'records' in contacts),
                                         (None, 1, samples-1, False))
                        self.assertTrue(all(len(pair) == 4 for pair in contacts['pairs']), contacts)
                        self.assertIn("The driver's diagnostics of this trial ("+first['diagnostics']['path'],
                                      ReplayAgent.prompts[0])
                    self.assertEqual(calls[0][calls[0].index('--phase')+1], 'all')
                    self.assertIsNone(read_scene_plan_id(summary['stages']['seal']['result']['scene']))
                    recon = summary['stages']['recon']['result']['recon']
                    self.assertTrue(Path(recon).is_file())
                    from ars.base.project.bundle import unpack_recon
                    restored = unpack_recon(recon, root/'restored')
                    self.assertEqual(len(list(restored.parent.glob('.recon/replays-*/episode-*-replay.json'))), 2)
                elif mode == 'plateau':
                    trials = PLATEAU_TRIALS
                    self.assertEqual(summary['stages']['recon']['state'], 'failed', summary)
                    reason = summary['failures'][-1]['reason']
                    self.assertIn('stalled', reason)
                    self.assertNotIn('plateau', reason)
                    self.assertEqual(len(ReplayAgent.reviews), trials)
                    self.assertEqual([r['score'] for r in ReplayAgent.reviews], [0.]*trials)
                    gaps = [r['gap'] for r in ReplayAgent.reviews]
                    self.assertLessEqual(gaps[1], .8*gaps[0], gaps)
                    status = ReplayAgent.reviews[-1]['plateau']
                    self.assertEqual({k: status[k] for k in ('trial', 'score', 'best_score', 'best_trial', 'trials_since_best')},
                                     dict(trial=trials, score=0., best_score=0., best_trial=2, trials_since_best=trials-2))
                    self.assertNotIn('limit', status)
                    self.assertIn(f'{trials-2} trials since the last progress', ReplayAgent.prompts[-1])
                    self.assertFalse(calls)
                elif mode == 'budget':
                    self.assertEqual(summary['state'], 'budget', summary)
                    self.assertFalse(calls)
                else:
                    self.assertEqual(summary['state'], 'failed', summary)
                    self.assertIn('replay inputs changed', summary['failures'][-1]['reason'])
                    self.assertFalse(calls)
                    if mode == 'uncalibrated':
                        self.assertEqual(len(ReplayAgent.reviews), 1)
                        trial = ReplayAgent.reviews[0]
                        cameras = trial['cameras']
                        inferred = Path(cameras['path'])
                        self.assertEqual(inferred.name, 'cameras.inferred.json')
                        self.assertEqual(cameras['status'], 'inferred')
                        self.assertEqual(read(trial['replay_path'])['cameras'], cameras)
                        evidence = read(inferred.parent/'scene/evidence/video.json')
                        self.assertEqual(evidence['cameras'], dict(path='evidence/final/replay-inputs/cameras.json', sha256=cameras['sha256']))
                        from ars.agent_workflows_verified.checks.video import frame_index
                        frame_index(SimpleNamespace(ws=Workspace(inferred.parent/'scene')), evidence)
                        rows = read(trial['comparisons_path'])
                        self.assertTrue(rows)
                        self.assertTrue(all(Path(row['source']) == inputs/'frame.png' and Path(row['beside']).is_file()
                                            for row in rows))
