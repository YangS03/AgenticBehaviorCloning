"""Permanent Host boundaries remain immutable through public checkpoint use."""
from pathlib import Path
import os
import json
import unittest
import uuid
import numpy as np
import warp as wp
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService

ROOT=Path(__file__).resolve().parents[2]


class HostPermanentCheckpoints(unittest.TestCase):
    def build(self, fixed='base', pure=False):
        device=os.environ.get('ARS_TEST_DEVICE','cpu');graph=os.environ.get('ARS_TEST_GRAPH','0')=='1'
        wp.config.enable_cuda=device!='cpu'
        context=RunContext.create(task_id='host-permanent-checkpoints',candidate_commit='a' * 40,repository=ROOT)
        data=json.loads((ROOT/'examples/soft-goods/deformables/host/tet.json').read_text(encoding='utf-8'))
        data['softs'][0]['sets']=list(data['softs'][0]['sets'])+[dict(name='base',axis=2,lower=-.001,upper=.001)]
        data['softs'][0]['fixed_sets']=[fixed]
        if pure:data['softs'][0]['sets']=[s for s in data['softs'][0]['sets'] if s['name']==fixed]
        e=compile_scene(SceneConfig.from_dict(data),device=device,use_cuda_graph=graph,cache=context.cache,checkpoints=True)
        self.addCleanup(e.close);self.assertEqual(e.captured,graph)
        if not hasattr(self,'services'):self.services={}
        self.services[id(e)]=CommandService(e,context)
        return e

    def command(self,e,name,payload):
        return self.services[id(e)].execute(dict(schema='ars.command.v2',request_id=uuid.uuid4().hex,
            generation=e.generation,name=name,payload=payload))

    def pin(self,e):
        tid=uuid.uuid4().hex;action=dict(name='pin_particles',payload=dict(entity='sponge',set='grip'))
        for name,payload in [('interaction_begin',dict(transaction_id=tid,action=action)),
                             ('interaction_update',dict(transaction_id=tid,sequence=0,action=action)),
                             ('interaction_end',dict(transaction_id=tid))]:
            result=self.command(e,name,payload);self.assertEqual(result['status'],'APPLIED',result)

    def assert_frozen(self,e):
        self.assertEqual(e.fault['stage'],'checkpoint_capture')
        before=(e.step_count,e.steps_replayed,e.steps_eager)
        with self.assertRaises(RuntimeError):e.step()
        self.assertEqual((e.step_count,e.steps_replayed,e.steps_eager),before)

    def test_pure_fixed_cold_restore_and_original_addresses(self):
        e=self.build(pure=True);e.step(5);point=e.capture_checkpoint();addresses=e._checkpoints._address_signature()
        e.step(3);e.restore_checkpoint(point)
        self.assertEqual(e.capture_checkpoint(),point);self.assertEqual(e._checkpoints._address_signature(),addresses)
        cold=self.build(pure=True);cold.restore_checkpoint(point);self.assertEqual(cold.capture_checkpoint(),point)
        self.assertIn('host.permanent_tet_boundaries.v1',cold._checkpoints.capabilities()['admission']['verified'])

    def test_temporary_release_and_reset_keep_permanent_entries(self):
        e=self.build();actor=effect(e, 'host').entry['actor']
        before=(np.asarray(actor.get_boundary_condition_dof_indices()).copy(),np.asarray(actor.get_boundary_condition_dof_values_world()).copy())
        self.pin(e);e.step(5);saved=e.capture_checkpoint()
        e.release_transient_particles();e.step(2);e.restore_checkpoint(saved)
        self.assertEqual(e.capture_checkpoint(),saved)
        e.reset();e.capture_checkpoint()
        np.testing.assert_array_equal(actor.get_boundary_condition_dof_indices(),before[0])
        np.testing.assert_array_equal(actor.get_boundary_condition_dof_values_world(),before[1])
        self.assertFalse(effect(e, 'host').pins)

    def test_permanent_region_cannot_be_released(self):
        e=self.build();before=e.capture_checkpoint()
        result=self.command(e,'interaction_begin',dict(transaction_id=uuid.uuid4().hex,action=dict(name='release_particles',payload=dict(entity='sponge',set='base'))))
        self.assertEqual(result['status'],'REJECTED',result)
        self.assertIn('fixed Host boundary',result['error'])
        self.assertEqual(e.capture_checkpoint(),before);self.assertIsNone(e.fault)

    def test_different_permanent_selection_rejected_before_writes(self):
        e=self.build();e.step(5);point=e.capture_checkpoint()
        other=self.build(fixed='grip');before=other.capture_checkpoint()
        with self.assertRaises(ValueError):other.restore_checkpoint(point)
        self.assertEqual(other.capture_checkpoint(),before);self.assertIsNone(other.fault)

    def test_permanent_native_mutation_freezes(self):
        for delta in (0.,.001):
            with self.subTest(delta=delta):
                e=self.build();boundary=e._checkpoints.superdex.permanent_boundaries
                values=np.asarray(boundary.values[:3]);values[0]+=delta
                effect(e, 'host').entry['actor'].add_boundary_condition_dofs_world_permanent(
                    dof_indices=np.asarray(boundary.dofs[:3],np.int32),dof_values_world=values)
                with self.assertRaises(ValueError):e.capture_checkpoint()
                self.assert_frozen(e)

    def test_declared_permanent_selection_mutation_freezes(self):
        e=self.build();selection=next(s for s in effect(e, 'host').sets if s['fixed'])
        selection['indices']=selection['indices'][1:]
        with self.assertRaises(ValueError):e.capture_checkpoint()
        self.assert_frozen(e)


if __name__=='__main__':unittest.main()
