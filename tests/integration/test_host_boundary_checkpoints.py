"""Host constraint state and partial-mutation regressions on real native owners."""
from dataclasses import replace
from pathlib import Path
import os
import unittest
import uuid
import numpy as np
import warp as wp
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.app.runtime.session.bus import SimBus
from ars.base.records.checkpoint.store import read_checkpoint
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.app.runtime.session.worker import _Connection, _Controller
from ars.world.scene.compiler import compile_scene

ROOT=Path(__file__).resolve().parents[2]


class HostBoundaryCheckpoints(unittest.TestCase):
    def build(self,initial_steps=2):
        device=os.environ.get('ARS_TEST_DEVICE','cpu')
        graph=os.environ.get('ARS_TEST_GRAPH','0')=='1'
        wp.config.enable_cuda=device!='cpu'
        context=RunContext.create(task_id='host-boundary-checkpoints',candidate_commit='a' * 40,repository=ROOT)
        config=load_project(ROOT/'examples/soft-goods/deformables/host/tet.json')[0]
        e=compile_scene(config,device=device,use_cuda_graph=graph,cache=context.cache,checkpoints=True)
        self.addCleanup(e.close)
        if initial_steps:e.step(initial_steps)
        self.assertEqual(e.captured,graph)
        self.assertEqual((e.steps_replayed,e.steps_eager),(initial_steps,0) if graph else (0,initial_steps))
        return e,CommandService(e,context)

    def call(self,s,name,payload):
        result=s.execute(dict(schema='ars.command.v2',request_id=uuid.uuid4().hex,generation=s.execution.generation,name=name,payload=payload))
        self.assertEqual(result['status'],'APPLIED',result)
        return result.get('data')

    def action(self,s,name,**payload):
        tid=uuid.uuid4().hex;action=dict(name=name,payload=dict(entity='sponge',set='grip',**payload))
        ready=self.call(s,'interaction_begin',dict(transaction_id=tid,action=action))
        self.call(s,'interaction_update',dict(transaction_id=tid,sequence=0,action=action))
        self.call(s,'interaction_end',dict(transaction_id=tid))
        return ready

    def assert_frozen(self,e,stage):
        before=(e.step_count,e.steps_replayed,e.steps_eager)
        self.assertEqual(e.fault['stage'],stage)
        with self.assertRaises(RuntimeError):e.step()
        self.assertEqual((e.step_count,e.steps_replayed,e.steps_eager),before)

    def test_moving_state_survives_release_and_cold_restore(self):
        e,s=self.build();self.action(s,'pin_particles')
        self.action(s,'move_particles',position=[0.,0.,.065],quaternion=[0.,0.,0.,1.],steps=20)
        e.step(5);saved=e.capture_checkpoint();address=e._checkpoints._address_signature()
        boundary=e.particle_boundary('inspect','sponge','grip')
        self.assertGreater(boundary['progress'][0],0)
        self.assertLess(*boundary['progress'])
        self.action(s,'release_particles');e.step(3);e.restore_checkpoint(saved)
        self.assertEqual(e.capture_checkpoint(),saved)
        self.assertEqual(e._checkpoints._address_signature(),address)
        self.assertEqual(e.particle_boundary('inspect','sponge','grip'),boundary)
        cold,_=self.build(initial_steps=0);cold.restore_checkpoint(saved)
        self.assertEqual(cold.capture_checkpoint(),saved)
        self.assertEqual(cold.particle_boundary('inspect','sponge','grip'),boundary)

    def test_riding_file_restores_binding_and_local_offsets(self):
        e,s=self.build();self.action(s,'pin_particles')
        local=[[x,y,-.095] for y in (-.04,0.,.04) for x in (-.06,0.,.06)]
        self.action(s,'ride_particles',body='plate',local=local);e.step(5)
        saved=e.capture_checkpoint();receipt=self.action(s,'release_particles')
        loaded,_=read_checkpoint(receipt['path']);self.assertEqual(loaded,saved)
        e.restore_checkpoint(loaded);pin=effect(e, 'host').pins[('sponge','grip')]
        self.assertEqual(e.model.body_label[pin['body']],'plate')
        np.testing.assert_array_equal(pin['local'],local)
        self.assertEqual(e.capture_checkpoint(),saved)

    def test_native_parameter_and_unknown_field_fail_closed(self):
        for mutation in ('unknown','parameter'):
            with self.subTest(mutation=mutation):
                e,s=self.build();self.action(s,'pin_particles');pin=effect(e, 'host').pins[('sponge','grip')]
                c=pin['constraints'][0];old=c.get_stiffness()
                if mutation=='unknown':pin['unowned']=1
                else:c.set_stiffness(old+1.)
                try:
                    with self.assertRaises(ValueError):e.capture_checkpoint()
                finally:
                    pin.pop('unowned',None);c.set_stiffness(old)
                # Public capture intentionally faults on invalid live state;
                # fixing the injected value must not clear that fault.
                self.assert_frozen(e,'checkpoint_capture')

    def test_nonfinite_saved_offsets_reject_before_any_write(self):
        e,s=self.build();self.action(s,'pin_particles');saved=e.capture_checkpoint()
        fields=[]
        for f in saved.fields:
            if f.name=='superdex.pins.local':
                value=np.frombuffer(f.data,dtype=f.dtype).copy();value[0]=np.nan;f=replace(f,data=value.tobytes())
            fields.append(f)
        with self.assertRaises(ValueError):e.restore_checkpoint(replace(saved,fields=tuple(fields)))
        self.assertEqual(e.capture_checkpoint(),saved)

    def test_partial_public_release_freezes(self):
        e,s=self.build();self.action(s,'pin_particles');pool=effect(e, 'host').checkpoint_pins
        tid=uuid.uuid4().hex;action=dict(name='release_particles',payload=dict(entity='sponge',set='grip'))
        self.call(s,'interaction_begin',dict(transaction_id=tid,action=action))
        def partial(key):
            pool.slots[key]['constraints'][0].set_stiffness(0.)
            raise RuntimeError('injected partial release')
        pool.deactivate=partial
        try:
            result=s.execute(dict(schema='ars.command.v2',request_id=uuid.uuid4().hex,generation=e.generation,
                name='interaction_update',payload=dict(transaction_id=tid,sequence=0,action=action)))
        finally:del pool.deactivate
        self.assertEqual(result['status'],'FAILED_UNKNOWN')
        self.assertEqual(pool.slots[('sponge','grip')]['constraints'][0].get_stiffness(),0.)
        self.assert_frozen(e,'host_boundary_mutation')

    def test_disconnect_partial_release_freezes_and_clears_lease(self):
        e,s=self.build();self.action(s,'pin_particles');pool=effect(e, 'host').checkpoint_pins
        bus=SimBus();self.addCleanup(bus.close);controller=_Controller(s,bus,uuid.uuid4().hex);connection=_Connection()
        bus.publish(s.publish_state());controller.dispatch(connection,dict(kind='acquire'))
        def partial(key):
            pool.slots[key]['constraints'][0].set_stiffness(0.)
            raise RuntimeError('injected partial disconnect')
        pool.deactivate=partial;connection.alive.clear()
        try:
            with self.assertRaisesRegex(RuntimeError,'partial disconnect'):controller.check_connection()
        finally:del pool.deactivate
        self.assertEqual(pool.slots[('sponge','grip')]['constraints'][0].get_stiffness(),0.)
        self.assert_frozen(e,'host_boundary_release')
        controller.check_connection();self.assertIsNone(controller.lease);self.assertFalse(s.running)

    def test_partial_restore_rolls_back_native_and_boundary_state(self):
        e,s=self.build();self.action(s,'pin_particles');saved=e.capture_checkpoint()
        self.action(s,'release_particles');e.step(3);before=e.capture_checkpoint()
        owner=e._checkpoints;original=owner._copy;calls=[]
        def fail_once(point):
            original(point);calls.append(1)
            if len(calls)==1:raise RuntimeError('injected after complete native/boundary copy')
        owner._copy=fail_once
        try:
            with self.assertRaisesRegex(RuntimeError,'after complete'):e.restore_checkpoint(saved)
        finally:del owner._copy
        self.assertEqual(len(calls),2)
        self.assertEqual(e.capture_checkpoint(),before)
        self.assertIsNone(e.fault)


if __name__=='__main__':unittest.main()
