"""Production CUDA admission, device-state failures and publication contracts."""
from dataclasses import replace
import os
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.checkpoint import assess_configuration
from ars.base.sim.checkpoint.composer import SceneCheckpoints
from ars.world.scene.compiler import compile_scene

ROOT=Path(__file__).resolve().parents[2]

@unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
class CudaCheckpointAdapter(unittest.TestCase):
    def build(self, graph):
        ctx=RunContext.create(task_id='hc-cuda-negatives',candidate_commit='a' * 40)
        config=SceneConfig.from_dict({'schema_version':1,'solver':'mujoco','bodies':[{'name':'box','position':[0,0,.3],'half_extents':[.05,.05,.05]}]})
        e=compile_scene(config,device='cuda:0',use_cuda_graph=graph,cache=ctx.cache,checkpoints=True)
        self.addCleanup(e.close)
        owner=e._checkpoints
        self.assertTrue(e.checkpoints_enabled)
        return e,owner

    def test_partial_copy_rolls_back_and_failed_protection_freezes(self):
        for graph in (False,True):
            with self.subTest(graph=graph):
                e,owner=self.build(graph);e.step(20);point=owner.capture();e.step(3);protection=owner.capture()
                copy=owner._copy;calls=[]
                def partial(saved):
                    name,value=owner.arrays()[0];field=saved.fields[0]
                    self.assertEqual(name,field.name)
                    value.assign(np.frombuffer(field.data,dtype=field.dtype).reshape(field.shape))
                    wp.synchronize_device(e.model.device)
                    observed=owner.capture()
                    self.assertEqual(observed.fields[0],field)
                    self.assertEqual(observed.fields[1:],protection.fields[1:])
                    self.assertNotEqual(observed,protection)
                def fail_once(saved):
                    calls.append(saved)
                    if len(calls)==1:
                        partial(saved)
                        raise RuntimeError('injected after first device field')
                    copy(saved)
                with patch.object(owner,'_copy',fail_once):
                    with self.assertRaisesRegex(RuntimeError,'injected'):owner.restore(point)
                self.assertEqual(len(calls),2);self.assertEqual(owner.capture(),protection)
                def fail_always(saved):
                    name,value=owner.arrays()[0];field=saved.fields[0]
                    value.assign(np.frombuffer(field.data,dtype=field.dtype).reshape(field.shape))
                    wp.synchronize_device(e.model.device)
                    raise RuntimeError('injected protection failure')
                with patch.object(owner,'_copy',fail_always):
                    with self.assertRaises(RuntimeError):owner.restore(point)
                before=e.steps_replayed
                with self.assertRaises(RuntimeError):e.step()
                self.assertEqual(e.steps_replayed,before);self.assertEqual(e.fault['stage'],'checkpoint_protection')

    def test_bad_vector_and_identity_reject_before_write(self):
        e,owner=self.build(True);e.step(20);point=owner.capture()
        bad=[]
        for f in point.fields:
            if f.name=='mujoco.integration':
                values=np.frombuffer(f.data,dtype=f.dtype).copy();values[0]=np.nan
                bad.append(replace(point,fields=tuple(replace(x,data=values.tobytes()) if x is f else x for x in point.fields)))
        bad.extend([replace(point,identity='{}'),replace(point,fields=point.fields[:-1])])
        for value in bad:
            with self.assertRaises(ValueError):owner.restore(value)
            self.assertEqual(owner.capture(),point)

    def test_device_address_unknown_fields_and_capacity_reject(self):
        e,owner=self.build(False);d=e.solver.mjw_data
        old=d.qpos;d.qpos=wp.clone(old)
        with self.assertRaisesRegex(ValueError,'layout/address'):owner.capture()
        d.qpos=old;d.unadapted_state={'value':1}
        with self.assertRaisesRegex(ValueError,'unadapted'):owner.capture()
        del d.unadapted_state
        flags=d.overflow.numpy().copy();d.overflow.assign(np.ones_like(flags))
        with self.assertRaisesRegex(ValueError,'capacity overflow'):owner.capture()
        d.overflow.assign(flags)

    def test_preexisting_unknown_field_and_cpu_mode_toggle_reject(self):
        e,owner=self.build(False)
        e.solver.mjw_data.unadapted_scalar=1
        try:
            with self.assertRaisesRegex(ValueError,'unadapted'):
                SceneCheckpoints(e)
        finally:del e.solver.mjw_data.unadapted_scalar
        e.solver.use_mujoco_cpu=True
        try:
            with self.assertRaisesRegex(ValueError,'execution mode changed'):
                owner.capture()
        finally:e.solver.use_mujoco_cpu=False

    def test_nonempty_native_fields_restore_in_place(self):
        from ars.world.physics.backends.mujoco.cuda_codec import INTEGRATION_FIELDS, CONTINUATION_FIELDS
        e,owner=self.build(True);e.step(20);point=owner.capture();native=owner.mujoco.warp
        signature=native._signature();tested=[]
        for name in INTEGRATION_FIELDS + CONTINUATION_FIELDS:
            value=getattr(e.solver.mjw_data,name);old=value.numpy()
            if not old.size:continue
            changed=old.copy()
            changed.flat[0]=not bool(changed.flat[0]) if old.dtype.kind=='b' else float(changed.flat[0])+.125
            value.assign(changed);owner.restore(point)
            self.assertEqual(owner.capture(),point,name)
            self.assertEqual(native._signature(),signature,name);tested.append(name)
        self.assertIn('qacc_warmstart',tested);self.assertIn('qpos',tested)

    def test_publication_and_derived_query_validity(self):
        e,owner=self.build(True);e.step(20);point=owner.capture();before=e.snapshot()
        e.step(10);owner.restore(point);after=e.snapshot()
        self.assertEqual({k:v for k,v in before.items() if k!='generation'},
                         {k:v for k,v in after.items() if k!='generation'})
        capability=owner.capabilities()
        self.assertFalse(capability['derived_queries']['valid'])
        self.assertEqual(capability['derived_queries']['cpu_mirror'],'NOT_LIVE')
        self.assertGreater(capability['mode']['replay_count'],0)
        fields={r['field'] for r in capability['ledger']}
        self.assertIn('mujoco.warp.cvel',fields);self.assertIn('data.qpos',fields)
        self.assertTrue(all(q['status']=='UNQUALIFIED' for q in capability['scope_qualification'].values()))
        step=e.step_count;e.step()
        self.assertEqual(e.step_count,step+1)
        self.assertTrue(owner.capabilities()['derived_queries']['valid'])

    def test_public_admission_requires_built_owner(self):
        for graph in (False,True):
            e,owner=self.build(graph)
            preflight=assess_configuration(e.config,device=e.model.device,use_cuda_graph=graph,num_worlds=None)
            self.assertFalse(preflight['issues']);self.assertFalse(preflight['complete'])
            self.assertEqual(preflight['required_guards'],['mujoco_warp.integration_velocity_history.v1'])
            capability=e.checkpoint_capabilities()
            self.assertTrue(capability['complete'])
            self.assertEqual(capability['admission']['required'],capability['admission']['verified'])
            self.assertEqual(capability['mode']['actual_graph'],graph)
            with self.assertRaisesRegex(ValueError,'ready barrier'):e.drag_rigid('box',[0,0,.4],[0,0,0,1])

    def test_device_preflight_is_not_an_ordinal_allowlist(self):
        config=SceneConfig(solver='mujoco',bodies=(Box('box',(0,0,.3),(.05,.05,.05)),))
        for device in ('cuda','cuda:0','cuda:1','cuda:7','cuda:42'):
            for graph in (False,True):
                result=assess_configuration(config,device=device,use_cuda_graph=graph,num_worlds=None)
                self.assertFalse(result['issues'],(device,result))
                self.assertFalse(result['complete'])
                self.assertEqual(result['required_guards'],['mujoco_warp.integration_velocity_history.v1'])
        for device in ('cuda:','cuda:-1','cuda:abc','cuda:\uff11','cpu:0','vulkan:0'):
            self.assertTrue(assess_configuration(config,device=device,use_cuda_graph=False,num_worlds=None)['issues'])
        self.assertTrue(assess_configuration(config,device='cpu',use_cuda_graph=True,num_worlds=None)['issues'])
        from types import SimpleNamespace
        from ars.base.contracts.scene.solver import HostConfig
        config=SimpleNamespace(**{**vars(config),'host':HostConfig()})
        self.assertTrue(any(i['owner']=='host' for i in assess_configuration(config,device='cuda:1',use_cuda_graph=True,num_worlds=None)['issues']))



if __name__=='__main__':unittest.main()
