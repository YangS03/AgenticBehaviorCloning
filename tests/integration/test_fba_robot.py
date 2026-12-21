"""Model-neutral imported actuators, shared cloth, and full robot restore."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import unittest
import numpy as np
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from test_fba_native import scene

HEAD='a' * 40


def neutral_assets(ctx):
    source=ctx.temporary/'neutral-source';folder=source/'neutral';folder.mkdir(parents=True)
    (folder/'LICENSE').write_text('Generated ARS test fixture. SPDX-License-Identifier: Apache-2.0\n')
    (folder/'model.xml').write_text('''<mujoco model="neutral"><option timestep="0.005"/>
      <worldbody><body name="plate" pos="0 0 .05"><joint name="slide" type="slide" axis="0 0 1" range="-.02 .02" damping="20"/>
      <geom name="pad" type="box" size=".1 .22 .05" mass="1" friction=".8 .01 .001"/>
      <site name="tip" pos="0 0 .05"/></body></worldbody>
      <actuator><position name="drive" joint="slide" kp="10000" ctrlrange="-.02 .02"/></actuator>
      <keyframe><key name="home" qpos="0" ctrl="0"/></keyframe></mujoco>''')
    from ars.base.contracts.scene.repo import git_command
    def git(*args):subprocess.run([*git_command(source),*args],check=True,capture_output=True)
    git('init','--initial-branch=main');git('add','neutral')
    git('-c','user.name=ARS fixture','-c','user.email=fixture@invalid','commit','-m','Pin generated neutral fixture')
    semantics=dict(home='home',joint_groups={'arm':['slide']},channels={'arm':dict(actuators=['drive'],meaning='joint position in metres')},tcp={'site':'tip'})
    path=ctx.temporary/'semantics.json';path.write_text(json.dumps(semantics))
    pack=ctx.temporary/'manifest.json';pack.write_text(json.dumps(dict(schema_version=2,id='neutral',source='mujoco_menagerie',
        entry='neutral/model.xml',semantics=path.name,semantics_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),overrides=[])))
    return source,pack


class FBARobotTests(unittest.TestCase):
    def context(self):return RunContext.create(task_id='fba-neutral-robot',candidate_commit=HEAD)

    def build(self,config,ctx):
        e=compile_scene(config,device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),use_cuda_graph=False,cache=ctx.cache,checkpoints=True)
        self.addCleanup(e.close);return e,CommandService(e,ctx)

    def test_two_imported_actuators_share_cloth_and_restore(self):
        ctx=self.context();source,pack=neutral_assets(ctx);d=scene()
        d.update(solver='mujoco',fba_coupling={'direction':'two_way'},solver_iterations=100)
        d['cloths'][0].update(position=[-.2,-.2,.104],quaternion=[0,0,0,1])
        d['robots']=[dict(name=n,pack=str(pack),source_root=str(source),position=[x,0,0]) for n,x in (('left',-.1),('right',.1))]
        path=ctx.temporary/'scene.json';path.write_text(json.dumps(d));config=load_project(path)[0]
        e,service=self.build(config,ctx);e.step(4)
        active={e.model.body_label[i].split('/')[0] for i,row in enumerate(e.solver.pending) if np.linalg.norm(row)>1e-10}
        self.assertEqual(active,{'left','right'})
        point=e.capture_checkpoint();e.step(3);expected=e.state_0.particle_q.numpy().copy();expected_body=e.state_0.body_q.numpy().copy()
        cold,_=self.build(config,self.context());cold.restore_checkpoint(point);cold.step(3)
        np.testing.assert_array_equal(cold.state_0.particle_q.numpy(),expected)
        np.testing.assert_array_equal(cold.state_0.body_q.numpy(),expected_body)
        action=dict(name='actuators',payload=dict(instance='left',values={'drive':.005}))
        for index,(name,payload) in enumerate((('interaction_begin',dict(transaction_id='raise',action=action)),
            ('interaction_update',dict(transaction_id='raise',sequence=0,action=action)),('interaction_end',dict(transaction_id='raise')))):
            receipt=service.execute(dict(schema='ars.command.v2',request_id='r'+str(index),generation=e.generation,name=name,payload=payload))
            self.assertEqual(receipt['status'],'APPLIED',receipt)
        e.step(3);self.assertEqual(e.snapshot()['model_robots'][0]['inputs']['drive'],float(np.float32(.005)))
        self.assertGreater(np.max(np.abs(e.state_0.body_q.numpy()-expected_body)),1e-6)

    def test_panda_control_checkpoint_context(self):
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.contracts.scene.fba import FBAConfig,FBACouplingConfig
        repo=Path(os.environ.get('ARS_FBA_ASSET_REPO') or Path(__file__).resolve().parents[2]);ctx=self.context()
        base=load_project(repo/'tests/fixtures/franka-panda.json')[0]
        cloth=SceneConfig.from_dict(scene()).cloths[0]
        config=replace(base,cloths=(replace(cloth,position=(.3,0,.005)),),ground_height=0.,substeps=4,
            fba=FBAConfig(contact_warmstart=True,friction_anchors=True),fba_coupling=FBACouplingConfig('two_way'))
        e,service=self.build(config,ctx);e.step(3);point=e.capture_checkpoint();e.step(3)
        expected=e.state_0.body_q.numpy().copy();e.restore_checkpoint(point);e.step(3)
        np.testing.assert_array_equal(e.state_0.body_q.numpy(),expected)
        self.assertEqual(len(e.model_bindings),1)
