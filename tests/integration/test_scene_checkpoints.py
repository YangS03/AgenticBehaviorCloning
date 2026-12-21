"""Real CPU owner, immutable files, command barriers and failure recovery."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import warp as wp
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.geometry import Box
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from ars.app.runtime.session.commands import CommandService

ROOT=Path(__file__).resolve().parents[2]


class SceneCheckpointIntegration(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda=False
        self.context=RunContext.create(task_id='hc-integration',candidate_commit='a' * 40,repository=ROOT)
        self.config=SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))
        self.e=compile_scene(self.config,device='cpu',use_cuda_graph=False,cache=self.context.cache,checkpoints=True)
        self.addCleanup(self.e.close)
        self.s=CommandService(self.e,self.context)
        self.n=0

    def call(self,name,payload,*,rid=None,generation=None,schema='ars.command.v2'):
        self.n+=1
        return self.s.execute(dict(schema=schema,request_id=rid or f'r{self.n}',generation=self.e.generation if generation is None else generation,name=name,payload=payload))

    @staticmethod
    def action(x=.1):
        return dict(name='rigid_drag',payload=dict(body='box0',position=[x,0,1.1],quaternion=[0,0,0,1]))

    def begin(self,tx='operation',x=.1,**kwargs):
        return self.call('interaction_begin',dict(transaction_id=tx,action=self.action(x)),**kwargs)

    def test_exported_joint_definition_restores_after_archive_relocation(self):
        import shutil
        import numpy as np
        from ars.base.project.loading import load_project
        from ars.base.records.checkpoint.store import query_checkpoints, read_checkpoint
        self.e.close()
        self.config=load_project(ROOT/'tests/fixtures/joints.json')[0]
        self.context=RunContext.create(task_id='hc-joint-archive',candidate_commit='a' * 40,repository=ROOT)
        self.e=compile_scene(self.config,device='cpu',use_cuda_graph=False,cache=self.context.cache,checkpoints=True)
        self.addCleanup(self.e.close)
        self.s=CommandService(self.e,self.context)
        reference=compile_scene(self.config,device='cpu',use_cuda_graph=False,cache=self.context.cache)
        self.addCleanup(reference.close)
        for index,(name,target) in enumerate((('tool_blue',.25),('tool_amber',-.25))):
            action=dict(name='targets',payload=dict(effector_id=name,values=[target]))
            tx='target-'+str(index)
            for command,payload in [('interaction_begin',dict(transaction_id=tx,action=action)),
                                    ('interaction_update',dict(transaction_id=tx,sequence=0,action=action)),
                                    ('interaction_end',dict(transaction_id=tx))]:
                self.assertEqual(self.call(command,payload)['status'],'APPLIED')
            reference.robots.set_joint_targets(name,[target])
        self.e.step(15);reference.step(15)
        result=self.call('interaction_begin',dict(transaction_id='anchor',action=action))
        self.assertEqual(result['status'],'APPLIED');anchor=result['data']
        self.call('interaction_end',dict(transaction_id='anchor'))
        before=self.e.capture_checkpoint()
        exported=self.call('checkpoint_export',dict(branch=None,start_step=15,end_step=15))
        self.assertEqual(exported['status'],'APPLIED',exported)
        self.assertEqual(self.e.capture_checkpoint(),before)
        archive=self.context.path/'relocated'
        shutil.copytree(exported['data']['path'],archive)
        manifest=json.loads((archive/'manifest.json').read_text())
        self.assertEqual(manifest['selected'],[anchor['checkpoint_id']])
        self.assertEqual(manifest['coverage'],'PARTIAL_CHECKPOINTS_ONLY')
        definitions=json.loads((archive/'configs.json').read_text())
        config=SceneConfig.from_dict(definitions[self.config.sha256]['effective'])
        self.assertEqual(config.sha256,self.config.sha256)
        self.assertEqual(len(config.robots),2)
        row=next(row for row in query_checkpoints(archive,manifest['branch'])['items'] if row['checkpoint_id']==anchor['checkpoint_id'])
        saved,_=read_checkpoint(row['path']);self.assertEqual(saved,before)
        fresh=compile_scene(config,device='cpu',use_cuda_graph=False,cache=self.context.cache,checkpoints=True)
        self.addCleanup(fresh.close);fresh.restore_checkpoint(saved)
        traces={'reference':[],'restored':[]}
        for _ in range(100):
            reference.step();fresh.step()
            for label,e in (('reference',reference),('restored',fresh)):
                values=[getattr(state,name).numpy().copy().reshape(-1) for state in (e.state_0,e.state_1) for name in ('body_q','body_qd','body_f','joint_q','joint_qd')]
                values += [getattr(e.control,name).numpy().copy().reshape(-1) for name in ('joint_f','joint_target_q','joint_target_qd')]
                traces[label].append(np.concatenate(values))
            self.assertEqual(traces['reference'][-1].tobytes(),traces['restored'][-1].tobytes())
        with (self.context.path/'archive-continuation.npz').open('xb') as stream:np.savez(stream,**{k:np.stack(v) for k,v in traces.items()})

    def test_persistent_branch_query_export_does_not_change_live_state(self):
        first=self.begin('first')['data']
        self.call('interaction_end',dict(transaction_id='first'))
        self.e.step(3)
        future=self.begin('future')['data']
        self.call('interaction_end',dict(transaction_id='future'))
        restored=self.call('checkpoint_restore',dict(path=first['path']))
        self.assertEqual(restored['status'],'APPLIED')
        before=self.e.capture_checkpoint()
        payload=dict(branch=None,limit=100,cursor=None,start_step=0,end_step=None)
        page=self.call('checkpoint_query',payload)
        self.assertEqual(page['status'],'APPLIED')
        self.assertEqual([r['checkpoint_id'] for r in page['data']['items']],[first['checkpoint_id']])
        old=self.call('checkpoint_query',{**payload,'branch':future['branch']})
        self.assertEqual(len(old['data']['items']),2)
        exported=self.call('checkpoint_export',dict(branch=None,start_step=0,end_step=None))
        self.assertEqual(exported['status'],'APPLIED',exported)
        self.assertEqual(exported['data']['coverage'],'PARTIAL_CHECKPOINTS_ONLY')
        self.assertEqual(self.e.capture_checkpoint(),before)
        self.assertIsNone(self.s.history.active)

    def test_restore_publication_failure_freezes_steps_and_keeps_old_branch(self):
        first=self.begin()['data']
        self.call('interaction_end',dict(transaction_id='operation'))
        self.e.step(3)
        branch=self.s.checkpoints.branch
        with patch('ars.app.runtime.session.checkpoint.register_branch',side_effect=OSError('injected publication failure')):
            result=self.call('checkpoint_restore',dict(path=first['path']))
        self.assertEqual(result['status'],'FAILED_UNKNOWN')
        self.assertEqual(self.e.fault['stage'],'checkpoint_publication')
        self.assertEqual(self.s.checkpoints.branch,branch)
        self.assertFalse(self.s.running)
        with self.assertRaises(RuntimeError):self.e.step()

    def test_reset_starts_new_root_without_deleting_old_history(self):
        first=self.begin()['data']
        self.call('interaction_end',dict(transaction_id='operation'))
        self.assertEqual(self.call('reset',{})['status'],'APPLIED')
        payload=dict(branch=None,limit=10,cursor=None,start_step=0,end_step=None)
        page=self.call('checkpoint_query',payload)
        self.assertEqual(page['data']['items'],[])
        old=self.call('checkpoint_query',{**payload,'branch':first['branch']})
        self.assertEqual(len(old['data']['items']),1)

    def test_begin_is_read_only_delayed_action_and_retries(self):
        self.e.step(10);c0=self.e.capture_checkpoint()
        first=self.begin(rid='begin');self.assertEqual(first['status'],'APPLIED')
        self.assertEqual(self.e.capture_checkpoint(),c0)
        self.assertEqual(self.begin(rid='begin'),first)
        again=self.begin();self.assertEqual(again['data']['checkpoint_id'],first['data']['checkpoint_id'])
        self.assertEqual(self.begin(x=.2)['status'],'REJECTED')
        self.e.step(3)
        update=self.call('interaction_update',dict(transaction_id='operation',sequence=0,action=self.action()))
        self.assertEqual(update['status'],'APPLIED')
        self.assertEqual(self.s.history.active['checkpoint']['step'],10)
        self.assertEqual(len(list((self.context.path/'checkpoints'/'blobs').glob('*.npz'))),1)
        self.assertEqual(self.call('interaction_update',dict(transaction_id='operation',sequence=0,action=self.action()))['status'],'REJECTED')

    def test_missing_ready_and_legacy_protocol_do_not_apply(self):
        before=self.e.capture_checkpoint()
        self.assertEqual(self.call('rigid_drag',self.action()['payload'])['status'],'REJECTED')
        self.assertEqual(self.begin(schema='ars.command.v1')['status'],'REJECTED')
        self.assertEqual(self.call('interaction_update',dict(transaction_id='missing',sequence=0,action=self.action()))['status'],'REJECTED')
        with self.assertRaises(ValueError):self.e.drag_rigid('box0',[.1,0,1.1],[0,0,0,1])
        with self.assertRaises(ValueError):self.e.release_rigid()
        self.assertEqual(self.call('release_rigid',{'body':'box0'})['status'],'REJECTED')
        self.assertEqual(self.call('release_all_rigids',{})['status'],'REJECTED')
        self.assertEqual(self.e.capture_checkpoint(),before)

    def test_capture_and_durable_failure_never_open_barrier(self):
        before=self.e.capture_checkpoint()
        for target in ('ars.app.runtime.session.checkpoint.write_checkpoint',):
            self.s.running=True
            with patch(target,side_effect=OSError('injected failure')):
                self.assertEqual(self.begin()['status'],'FAILED_UNKNOWN')
            self.assertIsNone(self.s.history.active)
            self.assertFalse(self.s.running)
            self.assertEqual(self.e.capture_checkpoint(),before)
        from ars.base.records.checkpoint.store import write_receipt
        def fail_ready(context,kind,*args):
            if kind=='ready':raise OSError('disk full')
            return write_receipt(context,kind,*args)
        with patch('ars.app.runtime.session.checkpoint.write_receipt',fail_ready):
            self.assertEqual(self.begin()['status'],'FAILED_UNKNOWN')
        self.assertIsNone(self.s.history.active)
        self.assertEqual(self.e.capture_checkpoint(),before)

    def test_ready_retry_reuses_original_capture_after_disk_failure(self):
        self.e.step(8);before=self.e.capture_checkpoint()
        from ars.base.records.checkpoint.store import write_receipt
        def fail_ready(context,kind,*args):
            if kind=='ready':raise OSError('disk full')
            return write_receipt(context,kind,*args)
        with patch('ars.app.runtime.session.checkpoint.write_receipt',fail_ready):
            self.assertEqual(self.begin()['status'],'FAILED_UNKNOWN')
        self.e.step(2)
        with patch.object(type(self.e),'capture_checkpoint',side_effect=AssertionError('recaptured')):
            again=self.begin()
        self.assertEqual(again['status'],'APPLIED',again)
        self.assertEqual(again['data']['step'],8)
        from ars.base.records.checkpoint.store import read_checkpoint
        self.assertEqual(read_checkpoint(again['data']['path'])[0],before)
        self.assertEqual(len(list((self.context.path/'checkpoints'/'blobs').glob('*.npz'))),1)

    def test_whole_scene_file_restore_and_stale_epoch(self):
        self.e.step(10);c0=self.e.capture_checkpoint();ready=self.begin()['data']
        old=self.e.generation
        self.call('interaction_update',dict(transaction_id='operation',sequence=0,action=self.action()))
        self.e.step(10)
        result=self.call('checkpoint_restore',{'path':ready['path']})
        self.assertEqual(result['status'],'APPLIED');self.assertFalse(self.s.running)
        self.assertEqual(self.e.capture_checkpoint(),c0)
        self.assertGreater(self.e.generation,old)
        self.assertIsNone(self.s.history.active)
        self.assertEqual(self.call('interaction_update',dict(transaction_id='operation',sequence=1,action=self.action()),generation=old)['status'],'REJECTED')
        self.assertTrue(Path(ready['path']).exists())

    def test_prevalidation_and_verified_protection(self):
        from dataclasses import replace
        self.e.step(10);target=self.e.capture_checkpoint();self.e.step(7);before=self.e.capture_checkpoint()
        field=next(f for f in target.fields if f.name=='native.state.0.body_q')
        import struct
        corrupt=replace(field,data=struct.pack('<f',float('nan'))+field.data[4:])
        bad_nan=replace(target,fields=tuple(corrupt if f.name==field.name else f for f in target.fields))
        with self.assertRaises(ValueError):self.e.restore_checkpoint(bad_nan)
        self.assertEqual(self.e.capture_checkpoint(),before)
        bad=replace(target,fields=target.fields[:-1])
        with self.assertRaises(ValueError):self.e.restore_checkpoint(bad)
        self.assertEqual(self.e.capture_checkpoint(),before)
        owner=self.e._checkpoints;original=owner._copy;count=0
        def fail_once(snapshot):
            nonlocal count
            count+=1
            if count==1:
                import numpy as np
                name,value=owner.arrays()[0];field=snapshot.fields[0]
                self.assertEqual(name,'native.state.0.body_q')
                value.assign(np.frombuffer(field.data,dtype=field.dtype).reshape(field.shape))
                wp.synchronize_device(self.e.model.device)
                changed=self.e.capture_checkpoint()
                self.assertNotEqual(changed,before)
                self.assertEqual(changed.fields[0],field)
                self.assertEqual(changed.fields[1:],before.fields[1:])
                raise OSError('after first device field only')
            original(snapshot)
        with patch.object(owner,'_copy',fail_once):
            with self.assertRaises(OSError):self.e.restore_checkpoint(target)
        self.assertEqual(self.e.capture_checkpoint(),before)
        self.assertIsNone(self.e.fault)
        with patch.object(owner,'_copy',side_effect=OSError('permanent device failure')):
            with self.assertRaises(OSError):self.e.restore_checkpoint(target)
        self.assertIsNotNone(self.e.fault)
        with self.assertRaises(RuntimeError):self.e.step()

    def test_failed_live_capture_freezes_without_releasing_action(self):
        self.s.running=True
        with patch('ars.base.sim.checkpoint.composer.SceneCheckpoints.capture',side_effect=OSError('device read failed')):
            self.assertEqual(self.begin()['status'],'FAILED_UNKNOWN')
        self.assertFalse(self.s.running)
        self.assertIsNone(self.s.history.active)
        self.assertEqual(self.e.fault['stage'],'checkpoint_capture')
        with self.assertRaises(RuntimeError):self.e.step()
        self.assertFalse(self.s.publish_state()['health']['valid'])

    def test_reset_mode_is_fixed_and_initial_checkpoint_is_restored(self):
        initial=self.e.capture_checkpoint();self.e.step(10);generation=self.e.generation
        self.e.reset();self.assertEqual(self.e.capture_checkpoint(),initial)
        self.assertTrue(self.e.checkpoints_enabled);self.assertGreater(self.e.generation,generation)
        with self.assertRaises(AttributeError):self.e.checkpoints_enabled=False

    def test_different_action_branches_have_independent_references(self):
        import importlib.util
        validator_path=ROOT/'tools/dev/validate_scene_checkpoints.py'
        if not validator_path.is_file():
            self.skipTest('tools/dev/validate_scene_checkpoints.py is not shipped in this release')
        spec=importlib.util.spec_from_file_location('checkpoint_validator',validator_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.e.step(10);common=self.e.capture_checkpoint();traces=[];files=[]
        for name,x in [('A',.15),('B',-.15)]:
            reference=compile_scene(self.config,device='cpu',use_cuda_graph=False,cache=self.context.cache)
            try:
                reference.step(12);reference.drag_rigid(**self.action(x)['payload'])
                expected=module.trace(reference,100)
            finally:reference.close()
            ready=self.begin(tx=name,x=x)['data'];files.append(ready['path'])
            self.e.step(2)
            self.call('interaction_update',dict(transaction_id=name,sequence=0,action=self.action(x)))
            actual=module.trace(self.e,100);traces.append(actual)
            self.assertTrue(module.comparison(expected,actual)['pass_all'])
            module.save(self.context,name+'-reference',expected);module.save(self.context,name+'-branch',actual)
            self.call('interaction_end',{'transaction_id':name})
            self.assertEqual(self.call('checkpoint_restore',{'path':ready['path']})['status'],'APPLIED')
            self.assertEqual(self.e.capture_checkpoint(),common)
        self.assertFalse(module.comparison(*traces)['pass_all'])
        self.assertTrue(all(Path(p).exists() for p in files))


class VbdPatchIsolation(unittest.TestCase):
    def test_partial_install_rollback_and_poison(self):
        from ars.world.physics.backends.vbd import history_patch as adapter
        class Candidate:pass
        original_setattr=setattr
        def fail_second(obj,name,value):
            if name=='_ars_checkpoint_patch':raise RuntimeError('injected assignment failure')
            original_setattr(obj,name,value)
        with patch.object(adapter,'_installed',None),patch.object(adapter,'verify',return_value=(Candidate,{})),patch.object(adapter,'setattr',fail_second,create=True):
            with self.assertRaises(RuntimeError):adapter.install()
            self.assertNotIn('_ars_checkpoint_fields',vars(Candidate))
            with patch.object(adapter,'delattr',side_effect=RuntimeError('rollback failed'),create=True),patch.object(adapter,'_poisoned',False):
                with self.assertRaises(RuntimeError):adapter.install()
                self.assertTrue(adapter._poisoned)
                with self.assertRaisesRegex(RuntimeError,'poisoned'):adapter.install()


if __name__=='__main__':unittest.main()
