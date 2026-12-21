"""Unregistered holdouts and actual-owner negative cases, using unchanged thresholds."""
from dataclasses import replace
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.contracts.checkpoint import assess_configuration
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


class CapabilityHoldouts(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda = False
        self.ctx = RunContext.create(task_id='hc-capability-holdouts', candidate_commit=HEAD, repository=ROOT)
        self.base = SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))

    def build(self, config=None, enabled=True):
        e = compile_scene(config or self.base, device='cpu', use_cuda_graph=False,
                          cache=self.ctx.cache, checkpoints=enabled)
        self.addCleanup(e.close)
        return e

    def test_unregistered_variants_independent_continuation_and_cold_instance(self):
        joint = load_project(ROOT/'tests/fixtures/joints.json')[0]
        variants = [
            replace(self.base, bodies=(replace(self.base.bodies[0], name='renamed', position=(.07,.03,1.2)),)),
            replace(self.base, bodies=(replace(self.base.bodies[0], density=713, friction=.31),)),
            replace(self.base, bodies=self.base.bodies+(Box('additional',(.6,0,1.2),(.08,.12,.09)),)),
            replace(joint, robots=joint.robots+(replace(joint.robots[0],name='extra',effector_id='extra',position=(2,0,1)),)),
        ]
        results = []
        for config in variants:
            with self.subTest(config=config.sha256):
                pre = assess_configuration(config,device='cpu',use_cuda_graph=False,num_worlds=None)
                self.assertFalse(pre['issues']);self.assertFalse(pre['complete'])
                e, reference = self.build(config), self.build(config,False)
                e.step(12);reference.step(12);point=e.capture_checkpoint()
                # A has a distinct physical future; restore C0 and execute B.
                e.step(9);e.restore_checkpoint(point)
                fresh=self.build(config);fresh.restore_checkpoint(point)
                if config.robots:
                    binding=e.bindings[0];values=[0.1]*len(binding.target_indices)
                    for candidate in (e,fresh):
                        candidate._checkpoint_permit=True
                        try:candidate.robots.set_joint_targets(binding.effector_id,values)
                        finally:candidate._checkpoint_permit=False
                    reference.robots.set_joint_targets(binding.effector_id,values)
                else:
                    body=config.bodies[0]
                    action=(body.name,[body.position[0]-.12,body.position[1],body.position[2]+.1],[0,0,0,1])
                    for candidate in (e,fresh):
                        candidate._checkpoint_permit=True
                        try:candidate.drag_rigid(*action)
                        finally:candidate._checkpoint_permit=False
                    reference.drag_rigid(*action)
                traces=[]
                for _ in range(100):
                    for candidate in (reference,e,fresh):candidate.step()
                    expected=reference.state_0.body_q.numpy()
                    self.assertTrue(np.isfinite(expected).all())
                    traces.append(expected.copy())
                    for candidate in (e,fresh):
                        for a,b in zip((reference.state_0,reference.state_1),(candidate.state_0,candidate.state_1)):
                            for name in ('body_q','body_qd','body_f','joint_q','joint_qd'):
                                self.assertEqual(getattr(a,name).numpy().tobytes(),getattr(b,name).numpy().tobytes())
                np.savez(self.ctx.path/(config.sha256+'.npz'),body_q=np.stack(traces))
                capability=e.checkpoint_capabilities()
                self.assertTrue(capability['complete'])
                self.assertEqual(capability['continuation'],'UNQUALIFIED')
                self.assertEqual(capability['qualification']['evidence'],[])
                results.append(dict(config=config.sha256,steps=100,maximum_restore_error=0,capability=capability))
        self.ctx.write('holdout-results.json',results)

    def test_cross_model_prevalidation_never_writes(self):
        e=self.build();point=e.capture_checkpoint()
        changed=self.build(replace(self.base,bodies=(replace(self.base.bodies[0],density=812),)))
        changed.step(5);before=changed.capture_checkpoint()
        with patch.object(changed._checkpoints,'_copy',side_effect=AssertionError('must not write')):
            with self.assertRaisesRegex(ValueError,'identity mismatch'):changed.restore_checkpoint(point)
        self.assertEqual(changed.capture_checkpoint(),before)

    def test_unknown_array_scalar_namespace_and_owner_are_blocked(self):
        for where,value in [('state',np.array([1.])),('state',3),('state',{'phase':1}),('solver',1),('execution',{'task':1})]:
            with self.subTest(where=where,value=type(value).__name__):
                e=self.build();point=e.capture_checkpoint()
                obj={'state':e.state_0,'solver':e.solver,'execution':e}[where]
                obj.unadapted_history=value
                result=e.checkpoint_capabilities()
                self.assertFalse(result['complete']);self.assertEqual(result['state'],'BLOCKED')
                self.assertIn('unadapted',str(result['issues']))
                with patch.object(e._checkpoints,'_copy',side_effect=AssertionError('must not write')):
                    with self.assertRaises(ValueError):e.restore_checkpoint(point)

    def test_model_parameters_configuration_and_resource_change_fail_closed(self):
        e=self.build();e.solver.iterations+=1
        self.assertFalse(e.checkpoint_capabilities()['complete'])
        e=self.build();e.config=replace(e.config,gravity=-8.7)
        self.assertFalse(e.checkpoint_capabilities()['complete'])
        e=self.build()
        with patch('ars.base.sim.checkpoint.composer.MAX_CHECKPOINT_BYTES',1):
            self.assertFalse(e.checkpoint_capabilities()['complete'])
        from ars.base.contracts.physics.effects import SELF_CONTACT
        e=self.build();e.effects+=(type('SelfContact',(),{'info':SELF_CONTACT})(),)
        self.assertFalse(e.checkpoint_capabilities()['complete'])

    def test_capability_command_is_v2_read_only_bound_to_current_run(self):
        e=self.build();service=CommandService(e,self.ctx);point=e.capture_checkpoint()
        request=dict(schema='ars.command.v2',request_id='capability',generation=0,name='checkpoint_capabilities',payload={})
        result=service.execute(request)
        self.assertEqual(result['status'],'APPLIED',result)
        self.assertEqual(result['data']['run'],self.ctx.identity())
        self.assertEqual(result['data']['session'],service.history.session)
        self.assertEqual(e.capture_checkpoint(),point)
        self.assertIsNone(service.history.active)
        from ars.base.contracts.protocol.commands import Command
        with self.assertRaises(ValueError):Command.from_dict({**request,'schema':'ars.command.v1'})
        off=self.build(enabled=False)
        self.assertFalse(off.checkpoint_capabilities()['complete'])
        self.assertFalse(off.checkpoint_capabilities()['enabled'])

    def test_curved_cuda_failure_is_not_name_or_sha_dependent(self):
        config=load_project(ROOT/'examples/soft-goods/deformables/prebend/scene.json')[0]
        renamed=replace(config,rods=(replace(config.rods[0],name='different',density=411),))
        self.assertNotEqual(config.sha256,renamed.sha256)
        for graph in (False,True):
            result=assess_configuration(renamed,device='cuda:0',use_cuda_graph=graph,num_worlds=None)
            self.assertIn('BLOCKED_BASELINE_NONDETERMINISM',[i['code'] for i in result['issues']])


if __name__=='__main__':unittest.main()
