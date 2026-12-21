from copy import deepcopy
from types import SimpleNamespace
import os
import unittest
import numpy as np
import test_fba_native
from test_fba_native import scene
from ars.base.records.coupling import validate_measurement


class FBACouplingTests(unittest.TestCase):
    build = test_fba_native.FBANativeTests.build
    def setUp(self):
        import warp as wp
        from ars.base.records.artifacts import RunContext
        ctx=RunContext.create(task_id='fba-reaction',candidate_commit='a' * 40)
        wp.config.kernel_cache_dir=str(ctx.cache/'warp')
    def data(self,direction):
        d=scene();d.update(solver='mujoco',fba_coupling={'direction':direction})
        d['cloths'][0].update(position=[-.2,-.2,.155],quaternion=[0,0,0,1])
        d['bodies']=[dict(name='support',position=[0,0,.05],half_extents=[.3,.3,.1],density=1000,friction=.6)]
        return d

    def test_rigid_graph_preserves_counter_controls_and_reset(self):
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        fast=self.build(self.data('two_way'));reference=self.build(self.data('two_way'))
        starts=[e.solver.rigid._step for e in (fast,reference)]
        for i in range(6):
            for e in (fast,reference):
                e.state_0.clear_forces();e.state_1.clear_forces()
                force=e.state_0.body_f.numpy();force[0,0]=.2*(i+1);e.state_0.body_f.assign(force)
            fast.solver._rigid_step(fast.state_0,fast.state_1,fast.control,.001)
            reference.solver.rigid.step(reference.state_0,reference.state_1,reference.control,None,.001)
            for field in ('body_q','body_qd','joint_q','joint_qd'):
                np.testing.assert_allclose(getattr(fast.state_1,field).numpy(),getattr(reference.state_1,field).numpy(),rtol=1e-6,atol=1e-7)
            for e in (fast,reference):e.state_0,e.state_1=e.state_1,e.state_0
        for e,start in zip((fast,reference),starts):self.assertEqual(e.solver.rigid._step-start,6)
        self.assertEqual(len(fast.solver._rigid_graphs),0 if device=='cpu' else 2)
        fast.invalidate_graph();self.assertEqual(fast.solver._rigid_graphs,{})


    def test_delayed_exchange_and_v4(self):
        e=self.build(self.data('two_way'))
        validate_measurement(e.coupling_snapshot())
        e.step(3)
        sample=validate_measurement(e.coupling_snapshot())
        rows=sample['measurement']['samples']
        self.assertTrue(any(np.linalg.norm(r['sampled_impulse'])>0 for r in rows))
        for a,b in zip(rows,rows[1:]):
            np.testing.assert_allclose(a['pending_impulse'],b['applied_impulse'],atol=1e-8,rtol=1e-5)
        bad=deepcopy(sample);bad['measurement']['samples'][1]['applied_source_sample']+=1
        with self.assertRaises(ValueError):validate_measurement(bad)
        e.reset();self.assertEqual(e.solver.sample_index,0);self.assertFalse(e.solver.valid)

    def test_one_way_samples_but_injects_nothing(self):
        e=self.build(self.data('one_way'));e.step(3)
        sample=validate_measurement(e.coupling_snapshot())
        self.assertTrue(any(np.linalg.norm(r['sampled_impulse'])>0 for r in sample['measurement']['samples']))
        for row in sample['measurement']['samples']:self.assertEqual(np.linalg.norm(row['applied_impulse']),0)

    def test_world_origin_torque_pure_couple_and_com_conversion(self):
        import newton
        import warp as wp
        from ars.world.physics.backends.fba.integration.reactions import ContactReactions
        from ars.base.contracts.physics.coupling import FBA_MUJOCO
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        points=np.array([[1,0,0],[-1,0,0],[0,2,0]],dtype=float)
        forces=np.array([[0,1,0],[0,-1,0],[0,0,2]],dtype=float)
        reactions=ContactReactions(0,.01,np.array([0,0,0]),np.array([0,0,0]),points,forces,np.cross(points,forces),True)
        impulse=reactions.body_impulses(1)
        np.testing.assert_allclose(impulse,[[0,0,.02,.04,0,.02]],atol=1e-15)
        builder=newton.ModelBuilder();builder.add_body(xform=wp.transform([3,4,5],wp.quat_identity()),mass=1.)
        model=builder.finalize(device=device);state=model.state();state.clear_forces()
        feed=WrenchFeed(model,FBA_MUJOCO,origin_mode=True);feed.assign((impulse/.01).astype(np.float32));feed.stage(state,.01)
        expected=np.concatenate((forces.sum(0),np.cross(points,forces).sum(0)-np.cross([3,4,5],forces.sum(0))))
        np.testing.assert_allclose(state.body_f.numpy()[0],expected,atol=1e-6)
        np.testing.assert_allclose(feed.applied_impulse.numpy(),impulse,atol=1e-8)

    def test_all_shape_rows_exclude_internal_contacts(self):
        import warp as wp
        from ars.world.physics.backends.fba.integration.reactions import read_reactions
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        def array(v,t):return wp.array(v,dtype=t,device=device)
        solver=SimpleNamespace(_reaction_valid=True,_reaction_dt=.01,_contact_count=4,friction=True,_rc_n=0,
            _nsn_lam_apply_d=array([1,2,3,4,5,6,7,8,9,100,100,100],wp.float64),
            _contact_normal_d=array([[0,0,1]]*4,wp.vec3),_contact_shape_d=array([0,0,1,-1],wp.int32),
            _contact_world_anchor_d=array([[1,0,0],[0,1,0],[0,0,1],[10,10,10]],wp.vec3),
            _contact_tangent1_d=array([[1,0,0]]*4,wp.vec3),_contact_tangent2_d=array([[0,1,0]]*4,wp.vec3),
            model=SimpleNamespace(shape_body=array([0,1],wp.int32)))
        r=read_reactions(solver,dt=.01,sample_time=0)
        np.testing.assert_array_equal(r.forces,[[-2,-3,-1],[-5,-6,-4],[-8,-9,-7]])
        np.testing.assert_allclose(r.body_impulses(2)[:,:3],[[-.07,-.09,-.05],[-.08,-.09,-.07]],atol=1e-14)

    def test_mesh_face_reaction_balances_particle_momentum(self):
        import newton
        import warp as wp
        from ars.world.physics.backends.fba import SolverFBA
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        builder=newton.ModelBuilder(gravity=(0,0,0))
        vertices=np.array([[0,0,0],[-.05,-.05,-.1],[.05,-.05,-.1],[.05,.05,-.1],[-.05,.05,-.1]])
        indices=np.array([(0,1,2),(0,2,3),(0,3,4),(0,4,1),(1,3,2),(1,4,3)]).ravel()
        builder.add_shape_mesh(-1,mesh=newton.Mesh(vertices,indices))
        for angle in np.deg2rad([0,120,240]):
            builder.add_particle(wp.vec3(.15*np.cos(angle),.15*np.sin(angle),-.001),wp.vec3(0.),.01,radius=.002)
        builder.add_triangle(0,1,2,tri_ke=50.)
        model=builder.finalize(device=device);solver=SolverFBA(model,iterations=10,face_contacts=True,face_contact_gap=.2)
        a,b=model.state(),model.state();collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(a,contacts)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),0)
        solver.step(a,b,model.control(),contacts,.002)
        r=solver.contact_reactions(dt=.002,sample_time=0)
        self.assertGreater(len(r.forces),0);self.assertGreater(np.linalg.norm(r.forces),0)
        momentum=(model.particle_mass.numpy()[:,None]*b.particle_qd.numpy()).sum(0)
        np.testing.assert_allclose(momentum,-r.forces.sum(0)*.002,atol=1e-5,rtol=.02)

    def test_moving_pad_crosses_face_with_all_vertices_outside(self):
        import newton
        import warp as wp
        from ars.world.physics.backends.fba.contact.surface import RigidSurfaceContacts

        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        body = builder.add_body()
        builder.add_shape_box(body, hx=.01, hy=.01, hz=.005)
        for point in ((-.05, -.04, .01), (.05, -.04, .01), (0, .05, .01)):
            builder.add_particle(wp.vec3(*point), wp.vec3(0), .01)
        builder.add_triangle(0, 1, 2)
        model = builder.finalize(device=os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu'))
        old, new = model.state(), model.state()
        pose = new.body_q.numpy().copy()
        pose[body, 2] += .008
        new.body_q.assign(pose)
        boundary = RigidSurfaceContacts(model)
        soft = SimpleNamespace(_self_contact=None, _held_particle_d=None)
        shapes, anchors, loads = boundary.correct(soft, old, new, .01)
        self.assertTrue((new.particle_q.numpy()[:, 2] >= .013 - 2.e-7).all())
        self.assertTrue((model.shape_body.numpy()[shapes] == body).all())
        momentum = (model.particle_mass.numpy()[:, None] * new.particle_qd.numpy()).sum(axis=0)
        np.testing.assert_allclose(momentum, -loads.sum(axis=0) * .01, atol=1.e-7)

    def test_parked_pad_never_reaching_the_face_leaves_it(self):
        # The face starts under the pad, then the pad is parked 2 m away and lower than the face
        # (a set pose, not a sweep through the cloth): the face never comes near it, so nothing is corrected.
        import newton
        import warp as wp
        from ars.world.physics.backends.fba.contact.surface import RigidSurfaceContacts

        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        body = builder.add_body()
        builder.add_shape_box(body, hx=.01, hy=.01, hz=.005)
        for point in ((-.05, -.04, -.01), (.05, -.04, -.01), (0, .05, -.01)):
            builder.add_particle(wp.vec3(*point), wp.vec3(0), .01, radius=.001)  # a 1 mm contact clearance
        builder.add_triangle(0, 1, 2)
        model = builder.finalize(device=os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu'))
        old, new = model.state(), model.state()
        pose = new.body_q.numpy().copy()
        pose[body, 0], pose[body, 2] = 2., -.02
        new.body_q.assign(pose)
        before = new.particle_q.numpy().copy()
        soft = SimpleNamespace(_self_contact=None, _held_particle_d=None)
        self.assertIsNone(RigidSurfaceContacts(model).correct(soft, old, new, .01))
        np.testing.assert_array_equal(new.particle_q.numpy(), before)
