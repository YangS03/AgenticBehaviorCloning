"""Real Host exchange owners, in-place restoration and transaction failures."""
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import argparse,json,os,sys,unittest
import numpy as np
from types import SimpleNamespace
w=Path(os.environ.get('ARS_TEST_TMP', Path(__file__).resolve().parents[2]))
ROOT=Path(os.environ.get('ARS_TEST_REPO', Path(__file__).resolve().parents[2]))
a=SimpleNamespace(device=os.environ.get('ARS_TEST_DEVICE','cpu'),graph=os.environ.get('ARS_TEST_GRAPH','0')=='1')
import warp as wp
wp.config.enable_cuda=a.device!='cpu'
from ars.base.contracts.physics.effects import effect
from ars.base.sim.checkpoint.composer import source_identity
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.base.contracts.checkpoint import assess_configuration

def config(feedback,exchange=None):
    c=load_project(ROOT/'examples/soft-goods/deformables/host/tet.json')[0]
    return replace(c,substeps=4 if exchange else c.substeps,
        host=replace(c.host,feedback=feedback,torque_max=.1,alpha=1. if exchange else c.host.alpha,exchange_substeps=exchange))

class Exchange(unittest.TestCase):
    feedback='contact_impulse';exchange=1
    @classmethod
    def setUpClass(cls):
        cls.e=compile_scene(config(cls.feedback,cls.exchange),device=a.device,use_cuda_graph=a.graph,cache=Path(os.environ.get('ARS_CACHE_ROOT',w/'cache')),checkpoints=True)
        cls.e.step(10);cls.point=cls.e.capture_checkpoint()
    @classmethod
    def tearDownClass(cls):cls.e.close()
    def setUp(self):self.e.restore_checkpoint(self.point)
    def test_round_trip_and_actual_mode(self):
        e=self.e;e.step(5);addresses=e._checkpoints._address_signature()
        if effect(e, 'host').impulse_feedback:effect(e, 'host').feed.applied_impulse.fill_(.125)
        e.restore_checkpoint(self.point)
        self.assertEqual(e.capture_checkpoint(),self.point)
        self.assertEqual(e._checkpoints._address_signature(),addresses)
        self.assertEqual(e.captured,a.graph)
        self.assertEqual(e.step_count,10)
        self.assertGreater(e.steps_replayed if a.graph else e.steps_eager,0)
        caps=e.checkpoint_capabilities();self.assertTrue(caps['complete'],caps['issues'])
        self.assertIn('host.contact_exchange_control_boundary.v1',caps['admission']['verified'])
        with self.assertRaisesRegex(ValueError,'next positive'):e.host_contacts('sponge')
        e.step();e.host_contacts('sponge')
    def test_handle_mapping_missing_or_wrong(self):
        h=effect(self.e, 'host');original=h.mirror_handles;key=next(iter(original))
        for mapping in ({k:v for k,v in original.items() if k!=key},dict(original,**{})):
            if len(mapping)==len(original):mapping[key]=dict(original[key])
            h.mirror_handles=mapping
            try:
                with self.assertRaisesRegex(ValueError,'handle mapping'):self.e.restore_checkpoint(self.point)
            finally:h.mirror_handles=original
        self.assertEqual(self.e.capture_checkpoint(),self.point)
    def test_actual_feedback_flags(self):
        h=effect(self.e, 'host')
        for owner,name in ((h,'impulse_feedback'),(h,'point_feedback'),(h.feed,'origin_mode')):
            value=getattr(owner,name);setattr(owner,name,not value)
            try:
                with self.assertRaisesRegex(ValueError,'ownership or mode'):self.e.restore_checkpoint(self.point)
            finally:setattr(owner,name,value)
    def test_model_owner(self):
        h=effect(self.e, 'host');value=h.feed.model;h.feed.model=object()
        try:
            with self.assertRaisesRegex(ValueError,'ownership or mode'):self.e.restore_checkpoint(self.point)
        finally:h.feed.model=value
    def test_impulse_buffer_identity(self):
        h=effect(self.e, 'host')
        if not h.impulse_feedback:return
        value=h.feed.applied_impulse;h.feed.applied_impulse=wp.zeros_like(value)
        try:
            with self.assertRaisesRegex(RuntimeError,'buffers replaced'):self.e.restore_checkpoint(self.point)
        finally:h.feed.applied_impulse=value
    def test_missing_impulse_payload(self):
        if not effect(self.e, 'host').impulse_feedback:return
        fields=tuple(f for f in self.point.fields if f.name!='superdex.applied_impulse')
        self.assertLess(len(fields),len(self.point.fields))
        with self.assertRaises(ValueError):self.e.restore_checkpoint(replace(self.point,fields=fields))
        for changes in (dict(dtype='<f8'),dict(shape=(999,6))):
            fields=tuple(replace(f,**changes) if f.name=='superdex.applied_impulse' else f for f in self.point.fields)
            with self.assertRaises(ValueError):self.e.restore_checkpoint(replace(self.point,fields=fields))
        self.assertEqual(self.e.capture_checkpoint(),self.point)
    def test_native_partial_failure_rolls_back_impulse(self):
        e=self.e;e.step(5)
        if effect(e, 'host').impulse_feedback:effect(e, 'host').feed.applied_impulse.fill_(.125)
        before=e.capture_checkpoint();native=type(effect(e, 'host').scene);original=native.restore_state_from_bytes;calls=[]
        def fail_once(scene,payload):
            original(scene,payload);calls.append(1)
            if len(calls)==1:raise RuntimeError('injected native failure')
        with patch.object(native,'restore_state_from_bytes',fail_once):
            with self.assertRaisesRegex(RuntimeError,'injected'):e.restore_checkpoint(self.point)
        self.assertEqual(len(calls),2);self.assertEqual(e.capture_checkpoint(),before);self.assertIsNone(e.fault)
    def test_graph_owner_replacement(self):
        e=self.e
        if not a.graph:return
        if e._exchange_graph_mode:
            key=next(iter(e._exchange_graphs));old=e._exchange_graphs[key];e._exchange_graphs[key]=object()
            try:
                with self.assertRaisesRegex(ValueError,'graph owner'):e.restore_checkpoint(self.point)
            finally:e._exchange_graphs[key]=old
        else:
            old=e._graph;e._graph=object()
            try:
                with self.assertRaisesRegex(ValueError,'graph owner'):e.restore_checkpoint(self.point)
            finally:e._graph=old
    def test_unknown_owner(self):
        h=effect(self.e, 'host');h.unhandled_history=1
        try:
            with self.assertRaisesRegex(ValueError,'unadapted Host owner'):self.e.restore_checkpoint(self.point)
        finally:del h.unhandled_history
    def test_output_state_bindings(self):
        e=self.e;h=effect(e, 'host');old=h.states
        for states in ((),(old[0],),(old[0],old[0]),(old[0],e.model.state())):
            h.states=states
            try:
                with self.assertRaisesRegex(ValueError,'output State bindings'):e.restore_checkpoint(self.point)
            finally:h.states=old
            self.assertEqual(e.capture_checkpoint(),self.point)
    def test_output_reader_binding(self):
        e=self.e;h=effect(e, 'host');old=h.entry['read']
        h.entry['read']=lambda: np.zeros_like(h.entry['rest'])
        try:
            with self.assertRaisesRegex(ValueError,'output reader binding'):e.restore_checkpoint(self.point)
        finally:h.entry['read']=old
        self.assertEqual(e.capture_checkpoint(),self.point)
    def test_output_entry_binding(self):
        e=self.e;h=effect(e, 'host');old=h.entry;h.entry=dict(old)
        try:
            with self.assertRaisesRegex(ValueError,'output reader binding'):e.restore_checkpoint(self.point)
        finally:h.entry=old
        self.assertEqual(e.capture_checkpoint(),self.point)
    def test_z_failed_protection_freezes(self):
        e=self.e;e.step(5);native=type(effect(e, 'host').scene);original=native.restore_state_from_bytes
        def fail(scene,payload):
            original(scene,payload)
            raise RuntimeError('injected persistent native failure')
        with patch.object(native,'restore_state_from_bytes',fail):
            with self.assertRaises(RuntimeError):e.restore_checkpoint(self.point)
        self.assertEqual(e.fault['stage'],'checkpoint_protection')
        with self.assertRaises(RuntimeError):e.step()
        with self.assertRaises(RuntimeError):e.snapshot()

class Preflight(unittest.TestCase):
    def test_unexecuted_graph_paths_blocked(self):
        for feedback,exchange in (('contact_impulse',None),):
            caps=assess_configuration(config(feedback,exchange),device='cuda:0',use_cuda_graph=True,num_worlds=None)
            self.assertEqual(caps['state'],'BLOCKED')
            self.assertTrue(any(i['field']=='exchange_graph' for i in caps['issues']))
        for feedback in ('contact_points','auto','off'):
            with self.assertRaises(ValueError):config(feedback,1)

def load_tests(loader, tests, pattern):
    suite=loader.loadTestsFromTestCase(Preflight)
    profiles=[('contact_points',None),('contact_impulse',1),('contact_impulse',2)]
    if not a.graph:profiles.append(('contact_impulse',None))
    for feedback,exchange in profiles:
        cls=type(feedback+str(exchange),(Exchange,),dict(feedback=feedback,exchange=exchange))
        suite.addTests(loader.loadTestsFromTestCase(cls))
    return suite

if __name__=="__main__":unittest.main()
