import unittest
from ars.base.contracts.checkpoint import CheckpointMode, SceneCheckpoint, Field, validate_profile
from ars.base.contracts.protocol.commands import Command


class CheckpointContracts(unittest.TestCase):
    def test_mode_is_frozen_and_strict(self):
        from dataclasses import FrozenInstanceError
        self.assertFalse(CheckpointMode().enabled)
        with self.assertRaises(FrozenInstanceError):CheckpointMode().enabled=True
        for value in (1,None,'true'):
            with self.assertRaises(ValueError):CheckpointMode(value)

    def test_explicit_protocol_does_not_extend_v1(self):
        value=dict(schema='ars.command.v2',request_id='restore',generation=0,
                   name='checkpoint_restore',payload={'path':'C:/evidence/checkpoint.npz'})
        self.assertEqual(Command.from_dict(value).to_dict(),value)
        value['schema']='ars.command.v1'
        with self.assertRaises(ValueError):Command.from_dict(value)

    def test_host_checkpoint_has_no_mutable_array_alias(self):
        from dataclasses import FrozenInstanceError
        from ars.base.contracts.checkpoint import ProviderEntry
        value=SceneCheckpoint('identity',12,(Field('native.q',(1,),'<f4',b'\0\0\0\0'),),(ProviderEntry('native','v3','0'*64),))
        self.assertEqual(value.nbytes,4)
        with self.assertRaises(FrozenInstanceError):value.step=13

    def test_array_io_exception_preserves_lightweight_boundary(self):
        import tempfile
        import os
        from pathlib import Path
        from ars.front.cli.dev import check_source
        with tempfile.TemporaryDirectory(dir=os.environ['ARS_TEST_TMP']) as root:
            path=Path(root)/'src/ars/base/records/checkpoint/store.py'
            path.parent.mkdir(parents=True)
            path.write_text('def read_checkpoint():\n    import numpy as np\n')
            self.assertEqual(check_source(root),[])
            for code in ('import numpy as np\n', 'def unrelated():\n    import numpy as np\n', 'def read_checkpoint():\n    import warp\n'):
                path.write_text(code)
                self.assertEqual(len(check_source(root)),1)

    def test_structural_admission_and_mode_fail_closed(self):
        from ars.base.contracts.scene.geometry import Box
        from ars.base.contracts.scene.config import SceneConfig
        known=SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))
        validate_profile(known,device='cpu',use_cuda_graph=False,num_worlds=None)
        for device in ('cuda','cuda:0','cuda:1','cuda:42'):
            for graph in (False,True):validate_profile(known,device=device,use_cuda_graph=graph,num_worlds=None)
        for device,graph,worlds in [('cuda:invalid',False,None),('cpu',True,None),('cpu',False,0)]:
            with self.assertRaises(ValueError):validate_profile(known,device=device,use_cuda_graph=graph,num_worlds=worlds)
        changed=SceneConfig(bodies=(Box('box0',(0,0,2),(.1,.1,.1)),))
        validate_profile(changed,device='cpu',use_cuda_graph=False,num_worlds=None)


    def test_xpbd_refuses_models_with_tendons(self):
        from types import SimpleNamespace
        from ars.world.physics.core.execution.checkpoint import NativeCheckpoint
        stub=SimpleNamespace(config=SimpleNamespace(solver='xpbd'),model=SimpleNamespace(tendon_count=1))
        with self.assertRaisesRegex(ValueError,'tendon'):NativeCheckpoint(stub,particles=False)


class CheckpointEntryPropagation(unittest.TestCase):
    def test_editor_retry_mode_is_frozen_value_and_default_off(self):
        from ars.front.editor.server import EditorStartup
        from dataclasses import FrozenInstanceError
        off=EditorStartup(None,None,None,'cpu',0)
        on=EditorStartup(None,None,None,'cpu',0,checkpoints=True)
        self.assertFalse(off.checkpoint_mode.enabled)
        self.assertTrue(on.checkpoint_mode.enabled)
        with self.assertRaises(FrozenInstanceError):on.checkpoint_mode.enabled=False

    def test_replacement_inherits_mode_and_failure_keeps_old_worker(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from ars.app.runtime.reload.replacement import EditorRevision
        old=SimpleNamespace(checkpoint_mode=CheckpointMode(True),use_cuda_graph=False)
        base={'index':0};revision={'index':1}
        owner=EditorRevision(old,base,None,'python','cpu')
        with patch('ars.app.runtime.reload.replacement.prepare_position_revision',return_value=revision),patch('ars.app.runtime.reload.replacement.WorkerProcess',side_effect=ValueError('unqualified model')) as build:
            with self.assertRaisesRegex(ValueError,'unqualified'):owner.prepare({})
        self.assertTrue(build.call_args.kwargs['checkpoints'])
        self.assertFalse(build.call_args.kwargs['use_cuda_graph'])
        self.assertIs(owner.worker,old);self.assertIs(owner.revision,base)


class ImmutableCheckpointValues(unittest.TestCase):
    def test_mutable_or_ambiguous_values_are_rejected(self):
        for shape,data in (((1,),bytearray(4)),([1],bytes(4)),((True,),bytes(4))):
            with self.assertRaises(ValueError):Field('q',shape,'<f4',data)
        from ars.base.contracts.checkpoint import ProviderEntry
        f=Field('native.q',(1,),'<f4',bytes(4));native=(ProviderEntry('native','v3','0'*64),)
        for fields in ([f],(f,f)):
            with self.assertRaises(ValueError):SceneCheckpoint('identity',0,fields,native)
        with self.assertRaises(ValueError):SceneCheckpoint('identity',True,(f,),native)
        with self.assertRaises(ValueError):SceneCheckpoint('identity',0,(f,),native*2)


class CudaQualificationGate(unittest.TestCase):
    def test_xpbd_world_preflight_requires_built_guard(self):
        from ars.base.contracts.scene.geometry import Box
        from ars.base.contracts.scene.robots import JointLink, RobotDefinition, JointControl, RobotInstance
        from ars.base.contracts.scene.config import SceneConfig
        box=SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))
        links=(JointLink('hinge','revolute',(0,1,0),(.04,.04,.15),-1.5,1.5,home=.2,child_position=(0,0,-.15)),
               JointLink('slide','prismatic',(1,0,0),(.05,.05,.05),-.1,.2,home=.03,parent_position=(0,0,.3)))
        joint=SceneConfig(bodies=(),robots=(RobotInstance('chain','chain',RobotDefinition('neutral',links),JointControl((100,100),(10,10)),(0,0,1)),))
        validate_profile(joint,device='cpu',use_cuda_graph=False,num_worlds=None)
        for graph in (False,True):
            validate_profile(box,device='cuda:0',use_cuda_graph=graph,num_worlds=None)
            validate_profile(joint,device='cuda:0',use_cuda_graph=graph,num_worlds=None)
            validate_profile(box,device='cuda:0',use_cuda_graph=graph,num_worlds=1)
            from ars.base.contracts.checkpoint import assess_configuration
            result=assess_configuration(box,device='cuda:0',use_cuda_graph=graph,num_worlds=2)
            self.assertIn('xpbd.whole_world_clocks.v1',result['required_guards'])
            self.assertFalse(result['complete'])

    def test_multi_entity_capabilities_are_device_scoped(self):
        from dataclasses import replace
        from pathlib import Path
        from ars.base.project.loading import load_project
        root = Path(__file__).resolve().parents[2]
        for name in ('drop', 'joints'):
            config = load_project(root / 'tests/fixtures' / (name + '.json'))[0]
            for device, graph in (('cpu', False), ('cuda:0', False), ('cuda:0', True), ('cuda:1', True)):
                validate_profile(config, device=device, use_cuda_graph=graph, num_worlds=None)
            for device, graph, worlds in (('cpu', True, None), ('cuda:invalid', False, None), ('cpu', False, 0)):
                with self.assertRaises(ValueError):
                    validate_profile(config, device=device, use_cuda_graph=graph, num_worlds=worlds)
            validate_profile(replace(config, gravity=config.gravity - .1), device='cpu', use_cuda_graph=False, num_worlds=None)

    def test_prebend_fails_before_construction(self):
        # Every VBD checkpoint is refused on Newton 1.9 (KG-PHY-009); CUDA also fails the curved-rod baseline.
        from pathlib import Path
        from ars.base.project.loading import load_project
        root=Path(__file__).resolve().parents[2]
        config=load_project(root/'examples/soft-goods/deformables/prebend/scene.json')[0]
        with self.assertRaisesRegex(ValueError,'KG-PHY-009'):
            validate_profile(config,device='cpu',use_cuda_graph=False,num_worlds=None)
        for graph in (False,True):
            with self.assertRaisesRegex(ValueError,'BLOCKED_BASELINE_NONDETERMINISM'):
                validate_profile(config,device='cuda:0',use_cuda_graph=graph,num_worlds=None)


class PersistentCheckpointHistory(unittest.TestCase):
    def setUp(self):
        import os
        from pathlib import Path
        from ars.base.records.artifacts import RunContext
        from ars.base.contracts.scene.geometry import Box
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.records.checkpoint.store import register_branch, write_config
        self.context=RunContext.create(task_id='hc-history-unit',candidate_commit='a' * 40,
            root=Path(os.environ['ARS_TEST_TMP'])/'history',cache=Path(os.environ['ARS_TEST_TMP'])/'cache')
        self.config=SceneConfig(bodies=(Box('box0',(0,0,1),(.1,.1,.1)),))
        write_config(self.context,self.config)
        register_branch(self.context,'main')
        self.a=self.write('main',None,10)
        self.b=self.write('main',self.a['checkpoint_id'],20)
        register_branch(self.context,'child',parent_path=self.a['path'])
        self.c=self.write('child',self.a['checkpoint_id'],10)
        self.d=self.write('child',self.c['checkpoint_id'],15)

    def write(self,branch,parent,step):
        import json
        from ars.base.records.checkpoint.store import write_checkpoint
        from ars.base.contracts.checkpoint import ProviderEntry
        checkpoint=SceneCheckpoint(json.dumps({'config':self.config.sha256}),step,(Field('native.q',(1,),'<f4',bytes(4)),),
                                   (ProviderEntry('native','test','0'*64),))
        return write_checkpoint(self.context,checkpoint,transaction_id='tx-'+branch+str(step),branch=branch,parent=parent)

    def test_fork_boundary_pagination_and_read_only_reopen(self):
        from ars.base.records.checkpoint.store import query_checkpoints
        import hashlib
        root=self.context.path
        before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'checkpoints').rglob('*') if p.is_file()}
        page=query_checkpoints(root,'child',limit=1)
        ids=[]
        while True:
            ids.extend(r['checkpoint_id'] for r in page['items'])
            if page['next_cursor'] is None:break
            page=query_checkpoints(root,'child',limit=1,cursor=page['next_cursor'])
        self.assertEqual(ids,[self.d['checkpoint_id'],self.c['checkpoint_id'],self.a['checkpoint_id']])
        self.assertNotIn(self.b['checkpoint_id'],ids)
        self.assertEqual(before,{p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'checkpoints').rglob('*') if p.is_file()})
        self.assertEqual(len(query_checkpoints(root,'main')['items']),2)
        for kwargs in ({'limit':True},{'limit':201},{'start_step':True},{'end_step':-1},{'cursor':'bad'}):
            with self.assertRaises(ValueError):query_checkpoints(root,'child',**kwargs)
        with self.assertRaises(ValueError):query_checkpoints(root,'main',cursor=query_checkpoints(root,'child',limit=1)['next_cursor'])

    def test_missing_ancestor_is_explicit(self):
        import sqlite3
        from ars.base.records.checkpoint.store import query_checkpoints
        self.assertEqual(len(query_checkpoints(self.context.path,'child')['items']),3)
        with sqlite3.connect(self.context.path/'checkpoints'/'index.sqlite') as db:
            db.execute('DELETE FROM checkpoints WHERE id=?',(self.a['checkpoint_id'],))
        with self.assertRaisesRegex(ValueError,'ancestor'):query_checkpoints(self.context.path,'child')

    def test_cross_run_branch_export_and_relocation(self):
        import json
        import shutil
        from pathlib import Path
        from ars.base.records.artifacts import RunContext
        from ars.base.records.checkpoint.store import register_branch,query_checkpoints,export_checkpoints,read_checkpoint,write_checkpoint,write_config
        child=RunContext.create(task_id='hc-history-child',candidate_commit=self.context.candidate_commit,
                                root=self.context.path.parent.parent.parent,cache=self.context.cache)
        write_config(child,self.config)
        register_branch(child,'external',parent_path=self.c['path'])
        cp,_=read_checkpoint(self.c['path'])
        write_checkpoint(child,cp,transaction_id='external',branch='external',parent=self.c['checkpoint_id'])
        self.assertEqual(len(query_checkpoints(child.path,'external')['items']),3)
        exported=export_checkpoints(child,'external',start_step=10,end_step=10)
        path=Path(exported['path']);manifest=json.loads((path/'manifest.json').read_text())
        self.assertEqual(manifest['coverage'],'PARTIAL_CHECKPOINTS_ONLY')
        relocated=child.path/'relocated'
        shutil.copytree(path,relocated)
        rows=query_checkpoints(relocated,'external')['items']
        self.assertEqual(len(rows),3)
        for row in rows:read_checkpoint(row['path'])
        self.assertTrue(all(Path(row['path']).parent.parent==relocated for row in rows))

    def test_export_failure_retains_attempt_without_complete_marker(self):
        from pathlib import Path
        from ars.base.records.checkpoint.store import export_checkpoints
        Path(self.a['path']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):export_checkpoints(self.context,'child')
        attempts=list((self.context.path/'checkpoints'/'exports').glob('*.pending'))
        self.assertEqual(len(attempts),1)
        self.assertTrue((attempts[0]/'failure.json').is_file())
        self.assertFalse((attempts[0]/'manifest.json').exists())

    def test_interval_before_fork_retains_required_anchor(self):
        import json
        from pathlib import Path
        from ars.base.records.checkpoint.store import register_branch,query_checkpoints,export_checkpoints,read_checkpoint
        register_branch(self.context,'earlier')
        first=self.write('earlier',None,5)
        anchor=self.write('earlier',first['checkpoint_id'],10)
        later=self.write('earlier',anchor['checkpoint_id'],20)
        register_branch(self.context,'empty-child',parent_path=anchor['path'])
        exported=export_checkpoints(self.context,'empty-child',start_step=0,end_step=5)
        path=Path(exported['path'])
        manifest=json.loads((path/'manifest.json').read_text())
        self.assertEqual(manifest['selected'],[first['checkpoint_id']])
        rows=query_checkpoints(path,'empty-child')['items']
        self.assertEqual([r['checkpoint_id'] for r in rows],[anchor['checkpoint_id'],first['checkpoint_id']])
        for row in rows:read_checkpoint(row['path'])

    def test_missing_block_or_wrong_config_cannot_publish_export(self):
        import json
        from pathlib import Path
        from ars.base.records.checkpoint.store import export_checkpoints
        path=Path(self.a['path']);original=path.read_bytes()
        path.rename(path.with_suffix('.missing'))
        with self.assertRaises(FileNotFoundError):export_checkpoints(self.context,'child')
        path.write_bytes(original)
        config_path=self.context.path/'checkpoints'/'config.json'
        config=json.loads(config_path.read_text());config['sha256']='0'*64
        config_path.write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError,'identity'):export_checkpoints(self.context,'child')
        attempts=list((self.context.path/'checkpoints'/'exports').glob('*.pending'))
        self.assertEqual(len(attempts),2)
        self.assertTrue(all((p/'failure.json').is_file() and not (p/'manifest.json').exists() for p in attempts))

    def test_new_process_reads_same_history(self):
        import json
        import os
        from pathlib import Path
        import subprocess
        import sys
        source=str(Path(__file__).resolve().parents[2]/'src')
        script='import sys,json; sys.path.insert(0,sys.argv[1]); from ars.base.records.checkpoint.store import query_checkpoints; print(json.dumps(query_checkpoints(sys.argv[2],"child")))'
        result=subprocess.run([sys.executable,'-I','-B','-c',script,source,str(self.context.path)],capture_output=True,text=True,check=True)
        self.context.write('reader-process.json',dict(stdout=result.stdout,stderr=result.stderr,returncode=result.returncode))
        self.assertEqual(len(json.loads(result.stdout)['items']),3)
