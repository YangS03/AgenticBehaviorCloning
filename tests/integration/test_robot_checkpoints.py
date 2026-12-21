"""Imported CPU robot and Host restore: independent actions, assets and failures."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService
from ars.world.robots.tcp import descriptors, pose

ROOT=Path(__file__).resolve().parents[2]
HEAD='a' * 40


class RobotCheckpoints(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda=False
        self.ctx=RunContext.create(task_id='hc-robot-checkpoints',candidate_commit=HEAD,repository=ROOT)
        self.config=load_project(ROOT/'examples/soft-goods/panda-sponge/scene.json')[0]
        self.sequence=0

    def build(self, config=None, enabled=True):
        e=compile_scene(config or self.config,device='cpu',use_cuda_graph=False,cache=self.ctx.cache,checkpoints=enabled)
        self.addCleanup(e.close)
        context=RunContext.create(task_id='hc-robot-service',candidate_commit=HEAD,repository=ROOT)
        return e,CommandService(e,context)

    def call(self,s,name,payload):
        self.sequence+=1
        result=s.execute(dict(schema='ars.command.v2',request_id='request'+str(self.sequence),
            generation=s.execution.generation,name=name,payload=payload))
        self.assertEqual(result['status'],'APPLIED',result)
        return result['data']

    def action(self,s,action,tx):
        ready=self.call(s,'interaction_begin',dict(transaction_id=tx,action=action))
        self.call(s,'interaction_update',dict(transaction_id=tx,sequence=0,action=action))
        self.call(s,'interaction_end',dict(transaction_id=tx))
        return ready

    def physics(self,e):
        fields=[(name,value.numpy() if isinstance(value,wp.array) else value) for name,value in e._checkpoints.arrays()]
        fields.extend((f.name,np.frombuffer(f.data,dtype=f.dtype).reshape(f.shape)) for f in (*e._checkpoints.mujoco.capture(),*(e._checkpoints.superdex.capture() if e._checkpoints.superdex else ()))
                      if f.name not in ('superdex.measurement','superdex.native'))
        if effect(e, 'host') is not None:
            path=self.ctx.path/f'native-{id(e)}-{e.step_count}.json'
            effect(e, 'host').scene.capture_state_to_file(str(path))
            native=json.loads(path.read_text(encoding='utf-8'))
            fields.append(('superdex.native_semantics',np.frombuffer(json.dumps(native,sort_keys=True,separators=(',',':')).encode(),dtype=np.uint8)))
        return {name:value.copy() for name,value in fields}

    def test_mesh_cold_file_context_and_distinct_tcp_action_branches(self):
        from ars.base.records.checkpoint.store import read_checkpoint
        e,s=self.build();reference,rs=self.build()
        e.step(12);reference.step(12)
        d=descriptors(e)[0];start=pose(e,d)
        def tcp(x):return dict(name='tcp_target',payload=dict(instance=d['instance'],position=[start[0]+x,*start[1:3]],quaternion=start[3:]))
        baseline=e.capture_checkpoint()
        ready=self.action(s,tcp(.01),'A');e.step(10)
        self.assertTrue(s._tcp_goals);self.assertTrue(s._tcp_solvers)
        self.call(s,'checkpoint_restore',dict(path=ready['path']))
        self.assertFalse(s.running);self.assertFalse(s._tcp_solvers)
        self.assertEqual(e.capture_checkpoint(),baseline)
        self.assertEqual(s._tcp_goals,{})
        saved,_=read_checkpoint(ready['path'])
        fresh,fs=self.build();fresh.restore_checkpoint(saved)
        for service,tx in ((s,'B'),(rs,'reference-B'),(fs,'cold-B')):self.action(service,tcp(-.01),tx)
        traces=[]
        for _ in range(100):
            for candidate in (e,reference,fresh):candidate.step()
            expected=self.physics(reference)
            traces.append(reference.state_0.body_q.numpy().copy())
            for candidate in (e,fresh):
                for name,value in self.physics(candidate).items():
                    self.assertEqual(value.tobytes(),expected[name].tobytes(),name)
        np.savez(self.ctx.path/'tcp-branch-B.npz',body_q=np.stack(traces))
        self.ctx.write('result.json',dict(scope='same/cold/file TCP A-restore-B',steps=100,exact=True))

    def test_independent_native_serialization_baseline(self):
        e,_=self.build();other,_=self.build()
        raw_equal=[]
        for _ in range(10):
            e.step();other.step()
            native=lambda x:next(f for f in x._checkpoints.superdex.capture() if f.name=='superdex.native')
            raw_equal.append(native(e)==native(other))
            a,b=self.physics(e),self.physics(other)
            for name,value in a.items():self.assertEqual(value.tobytes(),b[name].tobytes(),name)
        self.ctx.write('native-encoding-baseline.json',dict(raw_equal=raw_equal,
            semantic_exact=True,scope='independent no-restore baseline; all official JSON fields and numerical buffers',
            limitation='opaque native encoding is not a cross-instance bitwise state oracle; hidden semantics remain unqualified'))

    def test_direct_actuator_writes_require_ready_and_controls_restore(self):
        e,s=self.build();d=descriptors(e)[0]
        gripper=d['channels']['gripper']['actuators'][0]
        before=e.capture_checkpoint()
        with self.assertRaisesRegex(ValueError,'ready'):e.robots.set_actuator_controls(d['instance'],{gripper:0.})
        self.assertEqual(e.capture_checkpoint(),before)
        action=dict(name='actuators',payload=dict(instance=d['instance'],values={gripper:0.}))
        ready=self.action(s,action,'close');e.step(5)
        self.call(s,'checkpoint_restore',dict(path=ready['path']))
        self.assertEqual(e.capture_checkpoint(),before)

    def test_relocated_manifest_with_same_content_is_compatible(self):
        e,s=self.build();e.step(3);point=e.capture_checkpoint()
        robot=self.config.model_robots[0];old=Path(robot.pack)
        target=self.ctx.path/'relocated-pack';shutil.copytree(old.parent,target)
        changed=replace(self.config,model_robots=(replace(robot,pack=str(target/old.name)),))
        self.assertNotEqual(changed.sha256,self.config.sha256)
        relocated,_=self.build(changed);relocated.restore_checkpoint(point)
        self.assertEqual(relocated.capture_checkpoint().fields,point.fields)
        manifest=target/old.name;manifest.write_bytes(manifest.read_bytes()+b' ')
        before=relocated.state_0.body_q.numpy().copy()
        with patch.object(relocated._checkpoints,'_copy',side_effect=AssertionError('must not write')):
            with self.assertRaisesRegex(ValueError,'hash mismatch'):relocated.restore_checkpoint(point)
        np.testing.assert_array_equal(before,relocated.state_0.body_q.numpy())

    def test_runtime_context_rolls_back_with_real_partial_copy_failure(self):
        e,s=self.build();point=e.capture_checkpoint();e.step(2)
        e._tcp_goals['arm']={'pose':[1,2,3,0,0,0,1]}
        protection=e.capture_checkpoint();owner=e._checkpoints;copy=owner._copy;count=0
        def fail_once(saved):
            nonlocal count
            count+=1;copy(saved)
            if count==1:raise OSError('after physics and context copy')
        with patch.object(owner,'_copy',fail_once):
            with self.assertRaises(OSError):e.restore_checkpoint(point)
        self.assertEqual(e.capture_checkpoint(),protection)
        self.assertEqual(s._tcp_goals,e._tcp_goals)

    def test_standalone_cpu_robot_uses_same_native_adapter(self):
        config=load_project(ROOT/'tests/fixtures/franka-panda.json')[0]
        e,_=self.build(config);e.step(4);point=e.capture_checkpoint();e.step(3)
        e.restore_checkpoint(point)
        fresh,_=self.build(config);fresh.restore_checkpoint(point)
        for _ in range(100):
            e.step();fresh.step()
            for name,value in self.physics(e).items():
                self.assertEqual(value.tobytes(),self.physics(fresh)[name].tobytes(),name)


if __name__=='__main__':unittest.main()
