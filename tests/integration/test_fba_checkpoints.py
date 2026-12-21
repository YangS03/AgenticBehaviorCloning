from copy import deepcopy
from dataclasses import replace
import json
import os
import subprocess
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene
from test_fba_native import scene

ROOT=Path(__file__).resolve().parents[2]


class FBACheckpointTests(unittest.TestCase):
    def build(self,data):
        ctx=RunContext.create(task_id='fba-checkpoints',candidate_commit='a' * 40,repository=ROOT)
        e=compile_scene(SceneConfig.from_dict(data),device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),
            use_cuda_graph=False,cache=ctx.cache,checkpoints=True)
        self.addCleanup(e.close)
        return e

    def data(self,kind):
        d=scene(boundaries=True);d['cloths'][0]['position'][2]=.006;d['cloths'][0]['quaternion']=[0,0,0,1]
        if kind!='cloth':
            d['bodies']=[dict(name='support',position=[0,0,.05],half_extents=[.3,.3,.05],density=1000,friction=.5)]
            d['cloths'][0]['position'][2]=.106
        if kind in ('coupled','one_way'):d.update(solver='mujoco',fba_coupling={'direction':'one_way' if kind=='one_way' else 'two_way'})
        return d

    def test_same_and_cold_active_history(self):
        for kind in ('cloth','rigid','coupled','one_way'):
            with self.subTest(kind=kind):
                data=self.data(kind);e=self.build(data);e.step(3);point=e.capture_checkpoint()
                e.step(3);expected=e.state_0.particle_q.numpy().copy()
                repeat=self.build(data);repeat.step(6)
                np.testing.assert_array_equal(repeat.state_0.particle_q.numpy(),expected)
                e.restore_checkpoint(point)
                self.assertEqual(e.capture_checkpoint(),point)
                self.assertFalse(e.checkpoint_capabilities()['derived_queries']['valid'])
                e.step(3);np.testing.assert_array_equal(e.state_0.particle_q.numpy(),expected)
                cold=self.build(data);cold.restore_checkpoint(point)
                self.assertEqual(cold.capture_checkpoint(),point)
                cold.step(3);np.testing.assert_array_equal(cold.state_0.particle_q.numpy(),expected)

    def test_unknown_and_corrupt_history_rejected(self):
        e=self.build(self.data('cloth'));point=e.capture_checkpoint()
        e.solver.unowned_history=123
        with self.assertRaisesRegex(ValueError,'unadapted FBA'):e._checkpoints.capture()
        del e.solver.unowned_history
        fields=list(point.fields);index=next(i for i,f in enumerate(fields) if f.name=='fba.meta')
        data=json.loads(fields[index].data);data['anchor_count']=10**9
        encoded=json.dumps(data).encode();fields[index]=replace(fields[index],shape=(len(encoded),),data=encoded)
        with self.assertRaises(ValueError):e.restore_checkpoint(replace(point,fields=tuple(fields)))
        self.assertEqual(e.capture_checkpoint(),point)

    def test_nested_scratch_fields_are_closed_and_rebuilt(self):
        e=self.build(self.data('cloth'));e.step(3);point=e.capture_checkpoint()
        linear=e.solver._linear_solver;linear.unowned_history=1
        with self.assertRaisesRegex(ValueError,'unadapted FBA'):e._checkpoints.capture()
        del linear.unowned_history
        e.solver._linear_solver=type('Unaudited',(),{'__module__':'ars.world.physics.backends.fba.unaudited'})()
        with self.assertRaisesRegex(ValueError,'unadapted FBA component: ars.world.physics.backends.fba.unaudited.Unaudited'):e._checkpoints.capture()
        e.solver._linear_solver=linear
        e.step(3);expected=e.state_0.particle_q.numpy().copy()
        linear._b_scalar.fill_(float('nan'))
        e.restore_checkpoint(point)
        self.assertIsNot(e.solver._linear_solver,linear)
        e.step(3);np.testing.assert_array_equal(e.state_0.particle_q.numpy(),expected)

    def test_lite_sparse_and_damping_continuation(self):
        for options in ({'nsn_schur_mode':'lite','nsn_lite_accumulate':True},
                        {'nsn_sparse_storage':True},
                        {'rayleigh_alpha':.1,'rayleigh_beta':.002}):
            with self.subTest(options=options):
                d=self.data('cloth');d['fba'].update(options,contact_warmstart=False)
                e=self.build(d);e.step(2);point=e.capture_checkpoint();e.step(2)
                expected=e.state_0.particle_q.numpy().copy()
                cold=self.build(d);cold.restore_checkpoint(point);cold.step(2)
                np.testing.assert_array_equal(cold.state_0.particle_q.numpy(),expected)

    def test_self_contact_history_and_face_rows(self):
        for face in (False,True):
            d=self.data('coupled');d['fba'].update(particle_enable_self_contact=True,face_contacts=face)
            second=deepcopy(d['cloths'][0]);second['name']='second';second['position'][2]+=.003
            second['cells']=[2,2];d['cloths'].append(second)
            e=self.build(d);e.step(3);point=e.capture_checkpoint();e.step(3)
            expected=e.state_0.particle_q.numpy().copy()
            cold=self.build(d);cold.restore_checkpoint(point);cold.step(3)
            np.testing.assert_array_equal(cold.state_0.particle_q.numpy(),expected)

    def test_feedback_history_cross_validation(self):
        e=self.build(self.data('coupled'));e.step(3);point=e.capture_checkpoint()
        fields=list(point.fields);i=next(i for i,f in enumerate(fields) if f.name=='fba.history.coupling.pending')
        value=np.frombuffer(fields[i].data,dtype=fields[i].dtype).copy();value.flat[0]+=1
        fields[i]=replace(fields[i],data=value.tobytes())
        with self.assertRaisesRegex(ValueError,'disagrees'):e.restore_checkpoint(replace(point,fields=tuple(fields)))
        self.assertEqual(e.capture_checkpoint(),point)

    def test_partial_copy_protects_current_branch(self):
        e=self.build(self.data('coupled'));e.step(2);point=e.capture_checkpoint();e.step();protection=e.capture_checkpoint()
        owner=e._checkpoints;original=owner._copy;calls=[]
        def fail_once(value):
            calls.append(value)
            if len(calls)==1:
                e.state_0.particle_q.fill_(999)
                raise RuntimeError('injected partial copy')
            return original(value)
        with patch.object(owner,'_copy',fail_once),self.assertRaisesRegex(RuntimeError,'injected'):
            e.restore_checkpoint(point)
        self.assertEqual(e.capture_checkpoint(),protection)

    def test_moving_pin_branch_and_file(self):
        from ars.base.records.checkpoint.store import write_checkpoint,read_checkpoint
        data=scene(boundaries=True);e=self.build(data)
        c=effect(e, 'particle_constraints');c.pin('neutral_sheet','tip',(e.state_0,e.state_1))
        pose=c.describe('neutral_sheet','tip')['pose'];goal=list(pose[:3]);goal[2]+=.04
        c.move('neutral_sheet','tip',goal,pose[3:],4,e.config.substeps);e.step()
        point=e.capture_checkpoint();e.step();expected=e.capture_checkpoint()
        e.restore_checkpoint(point);c.release('neutral_sheet','tip',(e.state_0,e.state_1));e.step(2)
        e.restore_checkpoint(point);e.step();self.assertEqual(e.capture_checkpoint(),expected)
        ctx=RunContext.create(task_id='fba-file',candidate_commit='a' * 40)
        saved=write_checkpoint(ctx,point,transaction_id='fba-test',branch='main',parent=None)
        loaded,_=read_checkpoint(saved['path']);self.assertEqual(loaded,point)
        cold=self.build(data);cold.restore_checkpoint(loaded);cold.step()
        self.assertEqual(cold.capture_checkpoint(),expected)

    def test_writer_exit_then_new_process(self):
        mixed=scene('soft');mixed['fba']['stretching_model']='neohookean'
        mixed.update(cloths=self.data('rigid')['cloths'],bodies=self.data('rigid')['bodies'])
        for data in (self.data('cloth'),self.data('rigid'),self.data('coupled'),self.data('one_way'),mixed):
            with self.subTest(solver=data['solver'],soft=bool(data.get('softs'))):
                ctx=RunContext.create(task_id='fba-process',candidate_commit='a' * 40)
                config=ctx.path/'scene.json';config.write_text(json.dumps(data))
                env=dict(os.environ)
                command=[sys.executable,str(Path(__file__).resolve()),str(config),str(ctx.path),str(ctx.cache)]
                writer=subprocess.run(command+['write'],env=env,capture_output=True,text=True,timeout=300)
                self.assertEqual(writer.returncode,0,writer.stdout+writer.stderr)
                reader=subprocess.run(command+['read'],env=env,capture_output=True,text=True,timeout=300)
                self.assertEqual(reader.returncode,0,reader.stdout+reader.stderr)

    def test_protection_failure_freezes(self):
        e=self.build(self.data('cloth'));point=e.capture_checkpoint()
        with patch.object(e._checkpoints,'_copy',side_effect=RuntimeError('copy failed')):
            with self.assertRaises(RuntimeError):e.restore_checkpoint(point)
        self.assertEqual(e.fault['stage'],'checkpoint_protection')
        with self.assertRaises(RuntimeError):e.step()


if __name__=='__main__':
    from ars.base.records.checkpoint.store import write_checkpoint,read_checkpoint
    path,root,cache,mode=sys.argv[1:]
    root=Path(root)
    e=compile_scene(SceneConfig.from_dict(json.loads(Path(path).read_text())),device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),
                    use_cuda_graph=False,cache=cache,checkpoints=True)
    try:
        if mode=='write':
            e.step(3);point=e.capture_checkpoint()
            ctx=RunContext(root,Path(cache),root/'tmp','fba-process','0'*32,'a' * 40)
            receipt=write_checkpoint(ctx,point,transaction_id='write',branch='main',parent=None)
            (root/'receipt.json').write_text(json.dumps(receipt))
            e.step(3)
            np.savez(root/'expected.npz',particle_q=e.state_0.particle_q.numpy(),body_q=e.state_0.body_q.numpy() if e.state_0.body_q is not None else np.zeros(0),pending=getattr(e.solver,'pending',np.zeros(0)))
        else:
            receipt=json.loads((root/'receipt.json').read_text());point,_=read_checkpoint(receipt['path'])
            e.restore_checkpoint(point);assert e.capture_checkpoint()==point
            e.step(3);expected=np.load(root/'expected.npz')
            np.testing.assert_array_equal(e.state_0.particle_q.numpy(),expected['particle_q'])
            np.testing.assert_array_equal(e.state_0.body_q.numpy() if e.state_0.body_q is not None else np.zeros(0),expected['body_q'])
            np.testing.assert_array_equal(getattr(e.solver,'pending',np.zeros(0)),expected['pending'])
    finally:e.close()
