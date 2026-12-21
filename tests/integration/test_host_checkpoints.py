"""Real fixed Host profile: whole-component rollback and semantic rejection."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT=Path(__file__).resolve().parents[2]


class HostCheckpointIntegration(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda=False
        self.ctx=RunContext.create(task_id='hc-host-integration',candidate_commit='a' * 40,repository=ROOT)
        config=load_project(ROOT/'examples/soft-goods/deformables/host/tet.json')[0]
        self.e=compile_scene(config,device='cpu',use_cuda_graph=False,cache=self.ctx.cache,checkpoints=True)
        self.addCleanup(self.e.close)
        self.e.step(10);self.point=self.e.capture_checkpoint();self.e.step(5)

    def test_every_field_prevalidates_before_writes(self):
        before=self.e.capture_checkpoint()
        for bad in (replace(self.point,fields=self.point.fields[:-1]),
                    replace(self.point,fields=tuple(replace(f,dtype='<f4') if f.name=='superdex.native' else f for f in self.point.fields))):
            with self.assertRaises(ValueError):self.e.restore_checkpoint(bad)
            self.assertEqual(self.e.capture_checkpoint(),before)

    def test_native_partial_copy_recovers_whole_protection(self):
        e=self.e;before=e.capture_checkpoint();native=type(effect(e, 'host').scene)
        original=native.restore_state_from_bytes;calls=[]
        def fail_once(scene,payload):
            original(scene,payload);calls.append(e.state_0.body_q.numpy().copy())
            if len(calls)==1:raise RuntimeError('injected failure after native copy')
        with patch.object(native,'restore_state_from_bytes',fail_once):
            with self.assertRaisesRegex(RuntimeError,'after native'):e.restore_checkpoint(self.point)
        self.assertEqual(len(calls),2)
        self.assertFalse(np.array_equal(calls[0],calls[1]))
        self.assertEqual(e.capture_checkpoint(),before)
        self.assertIsNone(e.fault);e.step()

    def test_failed_native_protection_freezes_execution(self):
        e=self.e;native=type(effect(e, 'host').scene);original=native.restore_state_from_bytes
        def fail(scene,payload):
            original(scene,payload)
            raise RuntimeError('injected persistent native failure')
        with patch.object(native,'restore_state_from_bytes',fail):
            with self.assertRaises(RuntimeError):e.restore_checkpoint(self.point)
        self.assertEqual(e.fault['stage'],'checkpoint_protection')
        with self.assertRaises(RuntimeError):e.step()
        with self.assertRaises(RuntimeError):e.snapshot()

    def test_fixed_semantics_reject_material_change(self):
        e=self.e;actor=effect(e, 'host').entry['actor'];material=actor.get_soft_material_params()
        original=actor.get_soft_material_params();material.neo_hookean.youngs_modulus*=2
        actor.set_soft_material_params(material)
        before=e.state_0.body_q.numpy().copy()
        try:
            with self.assertRaisesRegex(ValueError,'semantics'):e.restore_checkpoint(self.point)
            self.assertTrue(np.array_equal(before,e.state_0.body_q.numpy()))
        finally:actor.set_soft_material_params(original)

    def test_query_boundary_reset_and_topology_guards(self):
        e=self.e
        with self.assertRaises(ValueError):e.particle_boundary('pin','sponge','grip')
        e.restore_checkpoint(self.point)
        with self.assertRaisesRegex(ValueError,'next positive'):e.host_contacts('sponge')
        self.assertEqual(e.capture_checkpoint(),self.point)
        e.step();e.host_contacts('sponge')
        e.reset();self.assertEqual(e.capture_checkpoint(),e._initial_checkpoint)
        self.assertEqual(e.step_count,0)

    def test_actual_threads_and_feedback_parameters_are_fixed(self):
        e=self.e;before=e.state_0.body_q.numpy().copy()
        with patch.object(effect(e, 'host').physics,'get_num_threads',return_value=2):
            with self.assertRaisesRegex(ValueError,'actual single worker'):e.restore_checkpoint(self.point)
        self.assertTrue(np.array_equal(before,e.state_0.body_q.numpy()))
        alpha=effect(e, 'host').acc.alpha
        try:
            effect(e, 'host').acc.alpha=alpha/2
            with self.assertRaisesRegex(ValueError,'semantics'):e.restore_checkpoint(self.point)
            self.assertTrue(np.array_equal(before,e.state_0.body_q.numpy()))
        finally:effect(e, 'host').acc.alpha=alpha
        e.restore_checkpoint(self.point)
        self.assertEqual(e.capture_checkpoint(),self.point)
