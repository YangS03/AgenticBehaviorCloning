"""Whole-world clock and transaction safety on the installed or selected source."""
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import os,unittest
import numpy as np
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.contracts.checkpoint import Field,assess_configuration
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene
ROOT=Path(__file__).resolve().parents[2]
w=Path(os.environ['ARS_TEST_TMP']);w.mkdir(parents=True,exist_ok=True)
a=SimpleNamespace(device=os.environ.get('ARS_CHECKPOINT_DEVICE','cpu'),graph=os.environ.get('ARS_CHECKPOINT_GRAPH')=='1')
wp.config.enable_cuda=a.device!='cpu'

class Worlds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load_project(ROOT/'tests/fixtures/joints.json')[0]
        cls.e=cls.build();cls.e.step(20);cls.point=cls.e.capture_checkpoint()
        cls.s=CommandService(cls.e,RunContext.create(task_id='r19-world-guards',candidate_commit='a' * 40,repository=ROOT))
        cls.counter=0
    @classmethod
    def build(cls,enabled=True):return compile_scene(cls.config,device=a.device,use_cuda_graph=a.graph,cache=w/'cache',num_worlds=2,checkpoints=enabled)
    @classmethod
    def tearDownClass(cls):cls.e.close()
    def setUp(self):self.e.restore_checkpoint(self.point)
    def reject(self,point):
        before=self.e.capture_checkpoint();tokens=self.e.world_generations.copy()
        with self.assertRaises((ValueError,RuntimeError)):self.e.restore_checkpoint(point)
        self.assertEqual(self.e.capture_checkpoint(),before);self.assertEqual(self.e.world_generations,tokens)
    def command(self,name,payload):
        type(self).counter+=1
        r=self.s.execute(dict(schema='ars.command.v2',request_id=f'w-{self.counter}',generation=self.e.generation,name=name,payload=payload))
        self.assertEqual(r['status'],'APPLIED',r);return r
    def test_missing_world_clock(self):self.reject(replace(self.point,fields=tuple(f for f in self.point.fields if f.name!='world.steps')))
    def test_future_world_clock(self):
        f=Field('world.steps',(2,),'<i8',np.array([20,21],dtype='<i8').tobytes())
        self.reject(replace(self.point,fields=tuple(f if v.name==f.name else v for v in self.point.fields)))
    def test_negative_world_clock(self):
        f=Field('world.steps',(2,),'<i8',np.array([-1,20],dtype='<i8').tobytes())
        self.reject(replace(self.point,fields=tuple(f if v.name==f.name else v for v in self.point.fields)))
    def test_wrong_world_count(self):
        f=Field('world.steps',(1,),'<i8',np.array([20],dtype='<i8').tobytes())
        self.reject(replace(self.point,fields=tuple(f if v.name==f.name else v for v in self.point.fields)))
    def test_layout_replacement(self):
        original=self.e.layout;self.e.layout=replace(original,count=3)
        try:
            with self.assertRaisesRegex(ValueError,'layout changed'):self.e._checkpoints.validate(self.point)
        finally:self.e.layout=original
    def test_unknown_owner_field(self):
        self.e.unadapted_world_history={}
        try:
            with self.assertRaisesRegex(ValueError,'unadapted checkpoint owner'):self.e._checkpoints.validate(self.point)
        finally:del self.e.unadapted_world_history
    def test_control_requires_ready(self):
        before=self.e.control.joint_target_q.numpy().copy()
        with self.assertRaisesRegex(ValueError,'ready barrier'):self.e.robots.set_joint_targets('tool_blue',[.1],world_id=1)
        np.testing.assert_array_equal(before,self.e.control.joint_target_q.numpy())
    def test_public_action_and_stale_world_generation(self):
        old=self.e.world_generations[1];self.e.restore_checkpoint(self.point)
        tx=f'world-{self.counter}';action=dict(name='targets',payload=dict(effector_id='tool_blue',values=[.1]))
        self.command('interaction_begin',dict(transaction_id=tx,action=action))
        try:
            with self.e.checkpoint_action(self.s.history.active):
                with self.assertRaisesRegex(ValueError,'stale world generation'):
                    self.e.robots.set_joint_targets('tool_blue',[.1],world_id=1,generation=old)
                self.e.robots.set_joint_targets('tool_blue',[.1],world_id=1,generation=self.e.world_generations[1])
            self.command('interaction_update',dict(transaction_id=tx,sequence=0,action=action))
            self.e.step();self.assertEqual(self.e.world_steps,[21,21])
        finally:self.command('interaction_end',dict(transaction_id=tx))
    def test_partial_reset_rejected_before_write(self):
        before=self.e.capture_checkpoint()
        with self.assertRaisesRegex(ValueError,'whole-world reset'):self.e.reset([1])
        self.assertEqual(self.e.capture_checkpoint(),before)
    def test_full_reset_refreshes_all_tokens(self):
        tokens=self.e.world_generations.copy();self.e.reset()
        self.assertEqual(self.e.world_steps,[0,0]);self.assertEqual(self.e.step_count,0)
        self.assertEqual(self.e.world_generations,[v+1 for v in tokens])
    def test_disabled_mode_retains_partial_reset(self):
        e=self.build(False)
        try:
            e.step(3);before=e.snapshot(0);e.reset([1])
            self.assertEqual(e.snapshot(0),before);self.assertEqual(e.world_steps,[3,0])
        finally:e.close()
    def test_partial_copy_failure_rolls_back_clocks_and_tokens(self):
        self.e.step(4);before=self.e.capture_checkpoint();tokens=self.e.world_generations.copy()
        owner=self.e._checkpoints.worlds;original=owner.restore;calls=[]
        def fail_once(fields,step):
            original(fields,step);calls.append(1)
            if len(calls)==1:raise RuntimeError('injected world copy failure')
        owner.restore=fail_once
        try:
            with self.assertRaisesRegex(RuntimeError,'injected'):self.e.restore_checkpoint(self.point)
        finally:owner.restore=original
        self.assertEqual(len(calls),2);self.assertEqual(self.e.capture_checkpoint(),before)
        self.assertEqual(self.e.world_generations,tokens);self.e.step()
    def test_partial_batch_keeps_completed_world_clocks(self):
        for enabled in (False,True):
            with self.subTest(enabled=enabled):
                e=self.build(enabled);original=e._before_control;calls=[]
                def fail_third():
                    calls.append(1)
                    if len(calls)==3:raise RuntimeError('injected third-step failure')
                    original()
                e._before_control=fail_third
                try:
                    with self.assertRaisesRegex(RuntimeError,'third-step'):e.step(5)
                    self.assertEqual(e.step_count,2)
                    self.assertEqual(e.world_steps,[2,2])
                    with self.assertRaisesRegex(RuntimeError,'faulted'):e.step()
                finally:e.close()
    def test_invalid_batch_keeps_world_clock_owner(self):
        clocks=self.e.world_steps
        before=clocks.copy()
        for count in (-1,True,1.5):
            with self.assertRaises(ValueError):self.e.step(count)
        self.assertIs(self.e.world_steps,clocks)
        self.assertEqual(clocks,before)
        self.e.step(0)
        self.assertIs(self.e.world_steps,clocks)
        self.assertEqual(clocks,before)
    def test_z_protection_failure_freezes(self):
        owner=self.e._checkpoints.worlds;original=owner.restore
        def fail(fields,step):original(fields,step);raise RuntimeError('injected protection failure')
        owner.restore=fail
        try:
            with self.assertRaises(RuntimeError):self.e.restore_checkpoint(self.point)
        finally:owner.restore=original
        with self.assertRaisesRegex(RuntimeError,'faulted'):self.e.step()
        cap=self.e.checkpoint_capabilities();self.assertEqual(cap['state'],'BLOCKED')
        self.assertFalse(any(cap['scopes'].values()))

