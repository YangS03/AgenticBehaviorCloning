"""A settled Goal inside one robot action resumes in a fresh FBA trial."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import uuid

from ars.agent_workflows_verified.driver import segment
from ars.agent_workflows_verified.driver.stage import read, write
from ars.app.runtime.session.process import WorkerProcess
from ars.app.runtime.session.segments import restore_segment, save_segment
from ars.base.project.revisions import prepare_revision
from ars.base.records.artifacts import RunContext
from ars.base.records.samples import read_samples
from ars.front.editor.episode import Episode
from test_fba_native import scene
from test_fba_robot import HEAD, neutral_assets


class GoalCheckpointRestore(unittest.IsolatedAsyncioTestCase):
    async def test_robot_motion_capture_and_restore(self):
        ctx = RunContext.create(task_id='goal-checkpoint-restore', candidate_commit=HEAD)
        folder = ctx.temporary
        source, pack = neutral_assets(ctx)
        data = scene(boundaries=True)
        data.update(solver='mujoco', fba_coupling=dict(direction='two_way'),
                    robots=[dict(name='press', pack=str(pack), source_root=str(source), position=[.7,0,.2])],
                    bodies=[dict(name='support', position=[0,0,.05], half_extents=[.3,.3,.05], density=1000, friction=.5)])
        data['cloths'][0].update(position=[-.2,-.2,.106], quaternion=[0,0,0,1])
        definition = folder/'scene.json'
        write(definition,data)
        revision = prepare_revision(definition,ctx,0)
        touch = dict(kind='contact_time',subject='support')
        goal = dict(kind='all',of=[dict(kind='once',of=[dict(touch,lower=.04,upper=.14)]),
                                   dict(kind='hold_for',seconds=8,of=[dict(kind='contact_force',subject='support',lower=.01)]),
                                   dict(touch,lower=.4)])
        task = dict(schema='ars.task.v2', name='press', scene=str(definition), instructions=['Maintain contact'],
                    goal=goal, max_steps=900, scene_sha256=hashlib.sha256(definition.read_bytes()).hexdigest(),
                    text='Maintain contact', roles=[dict(role='recon',tier=1)])
        n = 80
        for index in range(2):
            worker = WorkerProcess(Path(sys.executable),revision,ctx,index=index,
                                   device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),use_cuda_graph=False,checkpoints='boundaries')
            try:
                owner = SimpleNamespace(access=worker.ready['access_file'])
                startup = SimpleNamespace(owner=owner,status='READY',context=ctx,config=definition)
                async def restore(path):
                    return await asyncio.to_thread(restore_segment,worker.client,path)
                ep = Episode(startup,pause=lambda _:asyncio.sleep(0),broadcast=lambda _:asyncio.sleep(0),restore=restore)
                ep.rollout = SimpleNamespace(report=lambda event:None)
                await ep.start(task,preserve_sessions=(1,))
                if index == 0:
                    cmd = dict(name='robot_motion', generation=0,
                               payload=dict(instance='press',targets={'arm':{'drive':.001}},steps=n,max_step_delta=.0002))
                else:
                    resumed = await segment.resume(ep,prepared)
                    self.assertEqual(resumed['kept_step'],save['step'])
                    cmd = dict(name='step', generation=1,
                               payload=dict(count=n-save['step']))
                cmd.update(schema='ars.command.v1',request_id=uuid.uuid4().hex)
                while True:
                    receipt = await asyncio.to_thread(worker.client.exchange,'command',cmd,timeout=None)
                    if receipt['status'] != 'RUNNING':break
                self.assertEqual(receipt['status'],'APPLIED',receipt)
                self.assertEqual(receipt['after']['step'],n)
                cloth = await asyncio.to_thread(worker.command,'cloth_state',generation=cmd['generation'],
                                                payload=dict(name='neutral_sheet',sets=[],leaves=[]))
                self.assertTrue(any(c['body']=='support' and c['normal_N']>0 for c in cloth['data']['contacts']))
                ep.request_revision(ep.id,'collect trial')
                await ep.runner
                outcome = ctx.path/f'episode-{ep.id}-outcome.json'
                trial = dict(outcome=read(outcome),outcome_path=str(outcome),task_path=str(ctx.path/f'episode-{ep.id}-task.json'),
                             samples_path=str(ctx.path/f'episode-{ep.id}-samples.npz'))
                self.assertNotIn('finalization_errors',trial['outcome'])
                metrics = trial['outcome']['goal_results']
                self.assertTrue(metrics['goal.0.latched'])
                self.assertFalse(metrics['goal.0.holding_now'])
                if index == 0:
                    baseline = metrics
                    trial['saves'] = segment.saves(trial)
                    rows = trial['outcome']['checkpoints']
                    save = next(r for r in rows if 'goal.2' in r['label'])
                    self.assertEqual(save['requested_step'],save['step'])
                    self.assertLess(0,save['step'])
                    self.assertLess(save['step'],n)
                    write(folder/'trial-0000.json',trial)
                    choice = dict(at_checkpoint=save['label'])
                    self.assertIn(choice,segment.available_starts(trial,read(segment.journal_path(trial))))
                    prepared = segment.prepare(folder,dict(from_trial=1,**choice),goal,{},None)
                    self.assertEqual(prepared['commands'][-1]['replay_steps'],save['step'])
                else:
                    with self.assertRaisesRegex(ValueError,f'requested checkpoint at step {save["step"]}; worker is at step {n}'):
                        await asyncio.to_thread(save_segment,worker.client,generation=1,label='late',expected_step=save['step'])
                    samples = read_samples(trial['samples_path'])
                    first = next(s for s in samples if s['step']>save['step'] and s['generation']==1)
                    self.assertEqual(first['step'],save['step']+1)
                    self.assertTrue(first['contact_pairs']['valid'])
                    self.assertTrue(any('support' in pair[:2] and pair[-1]>0 for pair in first['contact_pairs']['pairs']))
                    for key in ('goal.1.held_s','goal.2.value'):
                        self.assertAlmostEqual(metrics[key],baseline[key])
                        self.assertGreater(metrics[key],(n-save['step'])/data['control_hz'])
            finally:
                await ep.close()
                worker.close()
