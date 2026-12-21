"""Exercise the installed distribution through existing product owners."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from test_fba_native import scene

HEAD='a' * 40


class FBAProductTests(unittest.TestCase):
    def context(self):
        return RunContext.create(task_id='fba-product',candidate_commit=HEAD)

    def data(self):
        d=scene(boundaries=True)
        d.update(solver='mujoco',fba_coupling={'direction':'two_way'})
        d['bodies']=[dict(name='support',position=[0,0,.05],half_extents=[.3,.3,.05],density=1000,friction=.5)]
        d['cloths'][0].update(position=[0,0,.106],quaternion=[0,0,0,1])
        return d

    def test_isolated_cli_run_and_record(self):
        from ars.base.records.coupling import validate_measurement
        ctx=self.context();path=ctx.temporary/'scene.json';path.write_text(json.dumps(self.data()))
        for mode in ('run','record'):
            command=[sys.executable,'-I','-B','-m','ars',mode,str(path),'--steps','3','--device',
                     os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),'--candidate',HEAD,'--eager','--checkpoints',
                     '--output-root',str(ctx.path.parents[2]),'--cache-root',str(ctx.cache)]
            if mode=='record':command+=['--every','1']
            result=subprocess.run(command,cwd=ctx.temporary,capture_output=True,text=True,timeout=300)
            (ctx.path/(mode+'.stdout.log')).write_text(result.stdout,encoding='utf-8')
            (ctx.path/(mode+'.stderr.log')).write_text(result.stderr,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            lines=result.stdout.splitlines();first=next(i for i,line in enumerate(lines) if line=='{')
            report=json.loads('\n'.join(lines[first:]))
            measurements=list(Path(report['artifact_path']).rglob('*coupling*.json'))
            self.assertTrue(measurements)
            for file in measurements:validate_measurement(json.loads(file.read_text()))

    def test_real_worker_boundary_undo_query_export(self):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess
        ctx=self.context();path=ctx.temporary/'scene.json';path.write_text(json.dumps(self.data()))
        revision=prepare_revision(path,ctx,0)
        worker=WorkerProcess(Path(sys.executable),revision,ctx,device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),
                             index=0,use_cuda_graph=False,checkpoints=True,visual_publication=True)
        self.addCleanup(worker.close)
        generation=0
        def call(name,payload=None):
            nonlocal generation
            receipt=worker.command(name,generation=generation,payload=payload)
            generation=receipt.get('generation',generation)
            return receipt.get('data',receipt)
        self.assertTrue(call('checkpoint_capabilities')['enabled'])
        call('step',{'count':3})
        action=dict(name='pin_particles',payload=dict(entity='neutral_sheet',set='tip'))
        ready=call('interaction_begin',dict(transaction_id='pin',action=action))
        call('interaction_update',dict(transaction_id='pin',sequence=0,action=action))
        call('interaction_end',dict(transaction_id='pin'))
        self.assertTrue(call('particle_boundary',action['payload'])['active'])
        call('step',{'count':2})
        history=call('history')
        undo=call('undo',dict(expected_version=history['version']))
        generation=worker.command('status',generation=generation)['data']['generation']
        self.assertFalse(call('particle_boundary',action['payload'])['active'])
        self.assertEqual(call('snapshot')['step'],3)
        page=call('checkpoint_query',dict(branch=None,limit=100,cursor=None,start_step=0,end_step=None))
        self.assertTrue(page['items'])
        exported=call('checkpoint_export',dict(branch=None,start_step=0,end_step=None))
        self.assertTrue(Path(exported['path'],'manifest.json').is_file())
        self.assertTrue(Path(ready['path']).exists())
        closed=worker.close();self.assertEqual(closed['status'],'CLOSED',closed)

    def test_evaluation_episode_and_goal_restore(self):
        from ars.base.tasks.definition import Task,Goal
        from ars.app.evaluation.env import Env
        from ars.app.evaluation.actions import Action
        ctx=self.context();config=SceneConfig.from_dict(self.data())
        goal=Goal('hold_for',(Goal('body_axis',subject='support',index=2,lower=-10,upper=10),),seconds=.1)
        task=Task('fba-evaluation',config,goal,100,False,42,('hold the support',),'a'*64,'b'*64)
        env=Env(task,device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),cache=ctx.cache,
                use_cuda_graph=False,checkpoints=True,context=ctx)
        self.addCleanup(env.close);env.reset(2);env.step(Action());point=env.capture_checkpoint()
        expected=env.step(Action());q=env.execution.state_0.particle_q.numpy().copy()
        env.reset(5);env.restore_checkpoint(point)
        actual=env.step(Action())
        self.assertEqual(actual[1:],expected[1:]);self.assertEqual(actual[0]['episode_id'],2)
        np.testing.assert_array_equal(env.execution.state_0.particle_q.numpy(),q)
