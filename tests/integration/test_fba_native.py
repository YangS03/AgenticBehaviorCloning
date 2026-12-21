import json
import os
from pathlib import Path
import unittest
import numpy as np
from ars.base.contracts.physics.effects import effect
from ars.base.records.artifacts import RunContext
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene

ROOT=Path(__file__).resolve().parents[2]


def scene(kind='cloth', *, boundaries=False):
    d=json.loads((ROOT/f'tests/fixtures/{kind}.json').read_text())
    d.update(solver='fba',fba={'contact_warmstart':True,'friction_anchors':True},solver_iterations=10,substeps=4)
    for c in d.get('cloths',[]):c.update(tri_kd=0,edge_kd=0)
    for s in d.get('softs',[]):s['stiffness_damping']=0
    if boundaries:
        d['cloths'][0]['sets']=[{'name':'tip','indices':[0,1]}]
    return d


class FBANativeTests(unittest.TestCase):
    def build(self,data):
        ctx=RunContext.create(task_id='fba-native',candidate_commit='a' * 40,repository=ROOT)
        e=compile_scene(SceneConfig.from_dict(data),device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu'),use_cuda_graph=False,cache=ctx.cache)
        self.addCleanup(e.close)
        return e

    def test_cloth_contact_reset_and_reactions(self):
        e=self.build(scene());initial=e.state_0.particle_q.numpy().copy()
        self.assertFalse(e.solver.contact_reactions(dt=.005,sample_time=0).valid)
        e.step(25)
        q=e.state_0.particle_q.numpy().copy()
        self.assertTrue(np.isfinite(q).all());self.assertLess(q[:,2].mean(),initial[:,2].mean())
        r=e.solver.contact_reactions(dt=.005,sample_time=e.sim_time-.005)
        self.assertTrue(r.valid);self.assertGreater(len(r.forces),0)
        self.assertLess(r.forces[:,2].sum(),0)
        e.reset();np.testing.assert_array_equal(e.state_0.particle_q.numpy(),initial)
        self.assertFalse(e.solver.contact_reactions(dt=.005,sample_time=0).valid)

    def test_tet_and_mixed_free_body(self):
        for mixed in (False,True):
            d=scene('soft');d['fba']['stretching_model']='neohookean'
            if mixed:
                d['cloths']=scene()['cloths'];d['cloths'][0]['position'][0] += .5
                d['bodies']=[dict(name='box',position=[0,0,.1],half_extents=[.05,.05,.05],density=100,friction=.5)]
            with self.subTest(mixed=mixed):
                e=self.build(d);e.step(20)
                self.assertTrue(np.isfinite(e.state_0.particle_q.numpy()).all())
                self.assertEqual(e.step_count,20)

    def test_pin_motion_release_velocity_and_double_buffer(self):
        e=self.build(scene(boundaries=True));c=effect(e, 'particle_constraints')
        states=(e.state_0,e.state_1);c.pin('neutral_sheet','tip',states)
        p=c.describe('neutral_sheet','tip')['pose'];goal=list(p[:3]);goal[2]+=.04
        c.move('neutral_sheet','tip',goal,p[3:],2,e.config.substeps)
        e.step()
        slot=c.slots[('neutral_sheet','tip')]
        self.assertEqual(slot['progress'].numpy().tolist(),[4,8])
        velocity=e.state_0.particle_qd.numpy()[:2].copy()
        np.testing.assert_allclose(velocity[:,2],1.,atol=1e-4)
        c.release('neutral_sheet','tip',(e.state_0,e.state_1))
        np.testing.assert_array_equal(e.state_1.particle_qd.numpy()[:2],velocity)
        e.step();self.assertTrue(np.isfinite(e.state_0.particle_q.numpy()).all())

    def test_prepare_does_not_advance_history(self):
        e=self.build(scene());q=e.state_0.particle_q.numpy().copy();step=e.solver._anchor_step
        np.testing.assert_array_equal(e.model.particle_colors.numpy(),0)
        e.solver.prepare(.005)
        np.testing.assert_array_equal(q,e.state_0.particle_q.numpy())
        self.assertEqual(step,e.solver._anchor_step)

    def test_contact_capacity_fault_does_not_commit_control_time(self):
        data=scene();data['fba']['contact_capacity']=1
        e=self.build(data)
        for _ in range(50):
            before=e.step_count
            try:e.step()
            except RuntimeError as exc:
                self.assertIn('capacity',str(exc))
                self.assertEqual(e.step_count,before)
                self.assertIsNotNone(e.fault)
                with self.assertRaises(RuntimeError):e.step()
                break
        else:self.fail('contact capacity overflow was not observed')
