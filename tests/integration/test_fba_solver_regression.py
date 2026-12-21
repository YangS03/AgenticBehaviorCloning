"""Convergence semantics and address/shape changes for the PCR batch graph."""
import os
import unittest
import numpy as np


class PCRBatchTests(unittest.TestCase):
    def test_dense_contact_graph_reuses_fixed_layout_across_steps(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba import SolverFBA
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        if not wp.get_device(device).is_cuda:self.skipTest('CUDA graph reuse')
        builder=newton.ModelBuilder(gravity=(0,0,-9.81))
        for x,y in ((-.01,-.01),(.01,-.01),(0,.01)):
            builder.add_particle(wp.vec3(x,y,.002),wp.vec3(0),.01,radius=.002)
        builder.add_triangle(0,1,2,tri_ke=25.);builder.add_ground_plane()
        model=builder.finalize(device=device)
        solver=SolverFBA(model,iterations=5,nsn_linear_iterations=10)
        a,b=model.state(),model.state();control=model.control()
        collision=newton.CollisionPipeline(model);contacts=collision.contacts();graphs=[]
        for _ in range(8):
            collision.collide(a,contacts);solver.step(a,b,control,contacts,1/120);a,b=b,a
            graph=solver._nsn_dense_solve_graph
            self.assertIsNotNone(graph)
            graphs.append(graph[1])
            self.assertTrue(np.isfinite(a.particle_q.numpy()).all())
        # Stable contact topology must not recapture when the correction tail runs.
        self.assertTrue(all(g is graphs[-1] for g in graphs[-3:]))
        np.testing.assert_allclose(a.particle_q.numpy()[:,2],.002,atol=1e-5,rtol=0)

    def test_fixed_ten_iterations_inside_parent_graph(self):
        import warp as wp
        from ars.world.physics.backends.fba.linear.pcr import NSNPCRSolver
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu');rng=np.random.default_rng(901)
        for n,zero in ((17,False),(64,False),(130,False),(509,False),(64,True)):
            r=rng.normal(size=(n,n));a=wp.array(r@r.T+np.eye(n)*.1,dtype=wp.float64,device=device)
            b=wp.array(np.zeros(n) if zero else rng.normal(size=n),dtype=wp.float64,device=device)
            fast=NSNPCRSolver(n,device,tol=1e-9,max_iter=10);reference=NSNPCRSolver(n,device,tol=1e-9,max_iter=10)
            actual=wp.empty_like(b);expected=wp.empty_like(b)
            reference.solve(a,b,expected)
            if wp.get_device(device).is_cuda:
                with wp.ScopedCapture(device=device) as capture:fast.solve_device(a,b,actual)
                wp.capture_launch(capture.graph)
            else:fast.solve_device(a,b,actual)
            np.testing.assert_array_equal(actual.numpy(),expected.numpy())

    def test_first_block_matches_reference_at_contact_scale(self):
        import warp as wp
        from ars.world.physics.backends.fba.linear.pcr import NSNPCRSolver
        device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')
        rng = np.random.default_rng(24017)
        fast = NSNPCRSolver(512, device, tol=1e-9, max_iter=1000)
        reference = NSNPCRSolver(512, device, tol=1e-9, max_iter=1000)
        for n in (130, 257, 509):
            r = rng.normal(size=(n, n))
            a = r @ r.T + np.eye(n) * .01
            matrix = wp.array(a, dtype=wp.float64, device=device)
            rhs = wp.array(rng.normal(size=n), dtype=wp.float64, device=device)
            actual = wp.empty(n, dtype=wp.float64, device=device)
            expected = wp.empty_like(actual)
            reference.solve(matrix, rhs, expected)
            fast.solve_device(matrix, rhs, actual)
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
            self.assertEqual(float(fast._rho_d.numpy()[0]), float(reference._rho_d.numpy()[0]))

    def test_first_block_preserves_reductions_and_bindings(self):
        import warp as wp
        from ars.world.physics.backends.fba.linear.pcr import NSNPCRSolver
        device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')
        rng = np.random.default_rng(2371)
        fast = NSNPCRSolver(80, device, tol=1e-10, max_iter=1000)
        reference = NSNPCRSolver(80, device, tol=1e-10, max_iter=1000)
        for i, (n, kind, tol) in enumerate([
            (64, 'spd', 1e-10), (57, 'spd', 1e-10), (64, 'singular', 1e-10),
            (64, 'zero', 1e-10), (1, 'zero', 1e-10), (17, 'spd', 0.),
            (64, 'spd', 1.), (64, 'spd', 2.), (64, 'spd', 1e-10),
            (57, 'spd', 1e-10), (25, 'spd', 1e-10), (64, 'spd', 1e-10),
        ]):
            r = rng.normal(size=(n, n))
            a = r @ r.T + np.eye(n) * n
            b = rng.normal(size=n)
            if kind == 'singular': a = np.ones((n, n)); b = np.arange(n, dtype=float)
            if kind == 'zero': b.fill(0)
            # Non-contiguous row pitch and changing allocation addresses are both live bindings.
            matrix = wp.array(np.pad(a, ((0, 0), (0, i % 3))), dtype=wp.float64, device=device)[:, :n]
            rhs = wp.array(b, dtype=wp.float64, device=device)
            actual = wp.empty(n, dtype=wp.float64, device=device)
            expected = wp.empty_like(actual)
            for repeat in range(2):
                fast.tol = reference.tol = tol
                status = reference.solve(matrix, rhs, expected)
                fast.solve_device(matrix, rhs, actual)
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())
                if wp.get_device(device).is_cuda and tol < 1:
                    self.assertIsNotNone(next(reversed(fast._initial_graph_cache.values()))[0])
                    if kind != 'zero':
                        self.assertEqual(float(fast._rho_d.numpy()[0]), status[1])
                # Same graph must read updated values rather than captured contents.
                rhs.assign(b * .75)
            self.assertLessEqual(len(fast._initial_graph_cache), 8)

    def test_opposing_loads_are_summed_before_narrowing(self):
        import warp as wp
        from ars.world.physics.backends.fba.kernels.core import gather_jt_lambda_kernel
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        arrays=[wp.array([0,2],dtype=wp.int32,device=device),
                wp.array([0,1],dtype=wp.int32,device=device),
                wp.array([[1,0,0],[-1,0,0]],dtype=wp.vec3,device=device),
                wp.array([1,1],dtype=wp.float32,device=device),
                wp.array([2_000_000.001,2_000_000.],dtype=wp.float64,device=device)]
        out=wp.empty(1,dtype=wp.vec3d,device=device)
        wp.launch(gather_jt_lambda_kernel,1,arrays,[out],device=device)
        np.testing.assert_allclose(out.numpy(),[[.001,0,0]],atol=1e-9,rtol=0)

    def test_graph_matches_eager_across_matrix_shapes_and_zero_rhs(self):
        import warp as wp
        from ars.base.records.artifacts import RunContext
        from ars.world.physics.backends.fba.linear.pcr import NSNPCRSolver
        ctx=RunContext.create(task_id='fba-pcr-batch',candidate_commit='a' * 40)
        wp.config.kernel_cache_dir=str(ctx.cache/'warp')
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu');rng=np.random.default_rng(813)
        graph=NSNPCRSolver(80,device,tol=1e-10,max_iter=1000)
        eager=NSNPCRSolver(80,device,tol=1e-10,max_iter=1000)
        for n,kind in [(64,'spd'),(57,'spd'),(64,'singular'),(64,'zero'),(1,'zero'),(64,'spd')]:
            b=rng.normal(size=n);r=rng.normal(size=(n,n));a=r@r.T+np.eye(n)*n
            if kind=='singular':a=np.ones((n,n));b=np.arange(n,dtype=float)
            if kind=='zero':b.fill(0)
            matrix=wp.array(a,dtype=wp.float64,device=device);rhs=wp.array(b,dtype=wp.float64,device=device)
            outputs=[];statuses=[]
            for solver,callback in [(graph,None),(eager,lambda v,out:None)]:
                x=wp.empty(n,dtype=wp.float64,device=device)
                statuses.append(solver.solve(matrix,rhs,x,block_precond=callback));outputs.append(x.numpy())
            np.testing.assert_array_equal(outputs[0],outputs[1]);self.assertEqual(statuses[0],statuses[1])
            self.assertTrue(np.isfinite(outputs[0]).all())
            if kind=='spd':np.testing.assert_allclose(outputs[0],np.linalg.solve(a,b),atol=1e-8,rtol=1e-8)
            if kind=='zero':np.testing.assert_array_equal(outputs[0],np.zeros(n))
            self.assertLessEqual(len(graph._pcr_graph_cache),2)

    def test_sparse_block_graph_matches_eager(self):
        import warp as wp
        import warp.sparse as wps
        from unittest import mock
        from ars.world.physics.backends.fba.linear.pcr import NSNPCRSolver
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        if not wp.get_device(device).is_cuda:self.skipTest('CUDA graph replay')
        rng=np.random.default_rng(427)
        graph=NSNPCRSolver(400,device,tol=1e-10,max_iter=1000);eager=NSNPCRSolver(400,device,tol=1e-10,max_iter=1000)
        for n in (300,300,211):
            dense=np.where(rng.random((n,n))<.03,rng.normal(size=(n,n)),0.);dense=dense@dense.T+np.eye(n)*.05
            rows,cols=np.nonzero(dense)
            W=wps.bsr_from_triplets(n,n,wp.array(rows.astype(np.int32),dtype=wp.int32,device=device),
                                    wp.array(cols.astype(np.int32),dtype=wp.int32,device=device),
                                    wp.array(dense[rows,cols],dtype=wp.float64,device=device))
            b=wp.array(rng.normal(size=n),dtype=wp.float64,device=device)
            x_graph=wp.empty(n,dtype=wp.float64,device=device);x_eager=wp.empty_like(x_graph)
            iterations=graph.solve_sparse(W,b,x_graph)
            with mock.patch.object(eager,'_get_or_build_sparse_pcr_graph',return_value=None):
                self.assertEqual(eager.solve_sparse(W,b,x_eager),iterations)
            self.assertGreater(iterations,graph.check_every)
            np.testing.assert_array_equal(x_graph.numpy(),x_eager.numpy())
            self.assertTrue(graph._sparse_pcr_graph_cache and all(g is not None for g in graph._sparse_pcr_graph_cache.values()))

    def test_linear_solve_graph_matches_eager(self):
        import warp as wp
        from ars.world.physics.backends.fba.linear.solver import FBALinearSolver, factorize_and_sparse_inverse
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        if not wp.get_device(device).is_cuda:self.skipTest('CUDA graph replay')
        rng=np.random.default_rng(311);n=120
        r=np.where(rng.random((n,n))<.05,rng.normal(size=(n,n)),0.);ls=FBALinearSolver(factorize_and_sparse_inverse(r@r.T+np.eye(n)),device)
        b=wp.empty(n,dtype=wp.vec3,device=device);x=wp.empty_like(b);expected=wp.empty_like(b)
        for _ in range(3):
            b.assign(rng.normal(size=(n,3)).astype(np.float32))
            ls.solve(b,x);ls._solve_eager(b,expected)
            np.testing.assert_array_equal(x.numpy(),expected.numpy())
        self.assertEqual(len(ls._solve_graphs),1);self.assertIsNotNone(next(iter(ls._solve_graphs.values())))

class ExternalContactRegularizationTests(unittest.TestCase):
    def test_compound_envelope_removes_particle_radius_groove(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba.contact.compound import CompoundContacts
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
        for z in (-.007,.007):
            builder.add_shape_box(body,xform=wp.transform(wp.vec3(0,0,z),wp.quat_identity()),hx=.1,hy=.1,hz=.006)
        builder.add_particle(wp.vec3(.101,0,0),wp.vec3(0),1.,radius=.003)
        model=builder.finalize(device=device);state=model.state();collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(state,contacts)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),2)
        CompoundContacts(model).repair(state,contacts,2)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),1)
        normal=contacts.soft_contact_normal.numpy()[0]
        np.testing.assert_allclose(normal,[1,0,0],atol=.002,rtol=0)
        point=contacts.soft_contact_body_pos.numpy()[0]+.003*normal
        np.testing.assert_allclose(point,[.1+np.sqrt(.003**2-.001**2),0,0],atol=2e-5,rtol=0)

    def test_outside_compound_keeps_visible_speculative_contact(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba.contact.compound import CompoundContacts
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
        for z in (0.,.005):
            builder.add_shape_box(body,xform=wp.transform(wp.vec3(0,0,z),wp.quat_identity()),hx=.5,hy=.5,hz=.5)
        builder.add_particle(wp.vec3(0,0,.527),wp.vec3(0),1.,radius=.02)
        model=builder.finalize(device=device);state=model.state();collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(state,contacts)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),2)
        CompoundContacts(model).repair(state,contacts,2)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),1)
        self.assertEqual(int(contacts.soft_contact_shape.numpy()[0]),1)
        np.testing.assert_allclose(contacts.soft_contact_body_pos.numpy()[0],[0,0,.505],atol=1e-6,rtol=0)

    def test_separated_particle_at_fitted_finger_hulls_has_no_impulse(self):
        from pathlib import Path
        import newton
        import trimesh
        import warp as wp
        from ars.world.physics.backends.fba import SolverFBA
        from ars.world.physics.backends.fba.contact.compound import CompoundContacts

        device = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')
        builder = newton.ModelBuilder(gravity=(0., 0., 0.))
        body = builder.add_body(mass=1.)
        pack = Path(__file__).resolve().parents[2] / 'content/robots/grippers/unitree-dex1-1'
        for hull in (17, 18, 23, 47):
            path = pack / 'collision' / f'Dex1_finger_link_1_hull{hull}.obj'
            mesh = trimesh.load(path, process=False)
            builder.add_shape_mesh(body, mesh=newton.Mesh(mesh.vertices, mesh.faces.flatten()))
        # Particle 21 in the finger frame at the second substep of closing step 15.
        center = wp.vec3(.07731059, -.03025208, -.02347028)
        for offset in (wp.vec3(0.), wp.vec3(.001, 0., 0.), wp.vec3(0., .001, 0.)):
            builder.add_particle(center + offset, wp.vec3(0.), .01, radius=.0016)
        builder.add_triangle(0, 1, 2, tri_ke=25.)
        model = builder.finalize(device=device)
        state, after = model.state(), model.state()
        collision = newton.CollisionPipeline(model, soft_contact_gap=.01)
        contacts = collision.contacts()
        collision.collide(state, contacts)

        def gaps():
            count = int(contacts.soft_contact_count.numpy()[0])
            ids = contacts.soft_contact_particle.numpy()[:count]
            delta = state.particle_q.numpy()[ids] - contacts.soft_contact_body_pos.numpy()[:count]
            distance = np.einsum('ij,ij->i', delta, contacts.soft_contact_normal.numpy()[:count]) - .0016
            return dict(zip(zip(ids, contacts.soft_contact_shape.numpy()[:count]), distance))

        before = gaps()
        self.assertTrue(before)
        self.assertTrue(all(0. < gap < .01 for gap in before.values()))
        CompoundContacts(model).repair(state, contacts, len(before))
        separated = gaps()
        self.assertTrue(separated)
        for row, gap in separated.items():
            self.assertGreater(gap, 0.)
            self.assertEqual(gap, before[row])
        solver = SolverFBA(model, iterations=5, integrate_with_external_rigid_solver=True)
        solver.step(state, after, model.control(), contacts, 1/240)
        np.testing.assert_array_equal(solver.contact_reactions(dt=1/240, sample_time=0.).forces, 0.)
        free = model.state()
        solver.step(state, free, model.control(), collision.contacts(), 1/240)
        np.testing.assert_array_equal(after.particle_qd.numpy(), free.particle_qd.numpy())

    def test_external_target_includes_accelerated_boundary_displacement(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba import SolverFBA
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        for friction in (False,True):
            builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
            builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
            for x,y in ((-.01,-.01),(.01,-.01),(0,.01)):
                builder.add_particle(wp.vec3(x,y,.1022),wp.vec3(0),.01,radius=.002)
            builder.add_triangle(0,1,2,tri_ke=100.)
            model=builder.finalize(device=device);a,b=model.state(),model.state()
            target=wp.array([[0,0,.001,0,0,0,1]],dtype=wp.transform,device=device)
            solver=SolverFBA(model,iterations=10,friction=friction,integrate_with_external_rigid_solver=True)
            solver.set_external_boundary(target)
            collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(a,contacts)
            solver.step(a,b,model.control(),contacts,.01)
            np.testing.assert_allclose(b.particle_q.numpy()[:,2],.103,atol=1e-6,rtol=0)
            np.testing.assert_array_equal(a.body_q.numpy(),b.body_q.numpy())

    def test_receding_support_releases_force_and_warm_start(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba import SolverFBA
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        for friction in (False,True):
            builder=newton.ModelBuilder(gravity=(0,0,-9.81));body=builder.add_body(mass=1.)
            builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
            for x,y in ((-.01,-.01),(.01,-.01),(0,.01)):
                builder.add_particle(wp.vec3(x,y,.102),wp.vec3(0),.01,radius=.002)
            builder.add_triangle(0,1,2,tri_ke=100.)
            model=builder.finalize(device=device);a,b=model.state(),model.state()
            solver=SolverFBA(model,iterations=10,friction=friction,friction_anchors=friction,
                             contact_warmstart=friction,integrate_with_external_rigid_solver=True)
            collision=newton.CollisionPipeline(model);contacts=collision.contacts()
            for _ in range(10):
                collision.collide(a,contacts);solver.step(a,b,model.control(),contacts,.01);a,b=b,a
            np.testing.assert_allclose(a.particle_q.numpy()[:,2],.102,atol=1e-6,rtol=0)
            self.assertGreater(np.linalg.norm(solver.contact_reactions(dt=.01,sample_time=.09).forces),.1)
            a.body_qd.assign(np.array([[0,0,-.2,0,0,0]],dtype=np.float32))
            collision.collide(a,contacts);solver.step(a,b,model.control(),contacts,.01)
            np.testing.assert_allclose(solver.contact_reactions(dt=.01,sample_time=.1).forces,0,atol=1e-8,rtol=0)
            np.testing.assert_allclose(b.particle_q.numpy()[:,2],.102-9.81*.01**2,atol=1e-6,rtol=0)

    def test_external_normal_motion_advances_contact_with_and_without_friction(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba import SolverFBA
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        for friction in (False,True):
            builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
            builder.add_shape_box(body,hx=.1,hy=.1,hz=.1)
            for x,y in ((-.01,-.01),(.01,-.01),(0,.01)):
                builder.add_particle(wp.vec3(x,y,.1022),wp.vec3(0),.01,radius=.002)
            builder.add_triangle(0,1,2,tri_ke=100.)
            model=builder.finalize(device=device);a,b=model.state(),model.state()
            a.body_qd.assign(np.array([[0,0,.1,0,0,0]],dtype=np.float32))
            body_start=a.body_q.numpy().copy()
            solver=SolverFBA(model,iterations=10,friction=friction,integrate_with_external_rigid_solver=True)
            collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(a,contacts)
            solver.step(a,b,model.control(),contacts,.01)
            np.testing.assert_allclose(b.particle_q.numpy()[:,2],.103,atol=1e-6,rtol=0)
            np.testing.assert_array_equal(a.body_q.numpy(),body_start)
            np.testing.assert_array_equal(b.body_q.numpy(),body_start)

    def test_compound_parallel_search_matches_serial_with_capacity_changes(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba.contact.compound import CompoundContacts,project
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
        for x in (-.25,.25):
            builder.add_shape_box(body,xform=wp.transform(wp.vec3(x,0,0),wp.quat_identity()),hx=.5,hy=.5,hz=.5)
        model=builder.finalize(device=device);owner=CompoundContacts(model)
        points=np.array([[0,0,.2],[.1,.2,.1],[0,.1,-.2],[.8,0,0],[-.3,.12,.25]],dtype=np.float32)
        for count in (2,5,2):
            inputs=[wp.array(points[:count],dtype=wp.vec3,device=device),wp.zeros(count,dtype=wp.int32,device=device),wp.full(count,.02,dtype=wp.float32,device=device)]
            outputs=[wp.empty(count,dtype=t,device=device) for t in (wp.vec3,wp.vec3,wp.float32,wp.int32)]
            wp.launch(project,count,[owner.geometry,*inputs,*outputs],device=device)
            actual=owner.project(points[:count],[0]*count,[.02]*count)
            for expected,value in zip(outputs,actual):np.testing.assert_array_equal(expected.numpy(),value)
        self.assertLessEqual(len(owner._graphs),8)
        if wp.get_device(device).is_cuda:self.assertTrue(all(g is not None for g in owner._graphs.values()))

    def test_overlapping_compound_uses_exterior_surface(self):
        import warp as wp
        import newton
        from ars.world.physics.backends.fba.contact.compound import CompoundContacts
        device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        builder=newton.ModelBuilder(gravity=(0.,0.,0.));body=builder.add_body(mass=1.)
        for x in (-.25,.25):
            builder.add_shape_box(body,xform=wp.transform(wp.vec3(x,0,0),wp.quat_identity()),hx=.5,hy=.5,hz=.5)
        builder.add_particle(wp.vec3(0,0,.2),wp.vec3(0),1.,radius=.02)
        model=builder.finalize(device=device);state=model.state()
        collision=newton.CollisionPipeline(model);contacts=collision.contacts();collision.collide(state,contacts)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),2)
        CompoundContacts(model).repair(state,contacts,2)
        self.assertEqual(int(contacts.soft_contact_count.numpy()[0]),1)
        np.testing.assert_allclose(contacts.soft_contact_normal.numpy()[:1],[[0,0,1]],atol=1e-3,rtol=0)
        np.testing.assert_allclose(contacts.soft_contact_body_pos.numpy()[:1],[[0,0,.5]],atol=1e-4,rtol=0)

    def test_opposing_particle_rows_receive_existing_regularization(self):
        import warp as wp
        import newton
        from ars.base.records.artifacts import RunContext
        from ars.world.physics.backends.fba import SolverFBA
        ctx=RunContext.create(task_id='fba-opposing-contact',candidate_commit='a' * 40)
        wp.config.kernel_cache_dir=str(ctx.cache/'warp');device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        forces=[]
        for gamma in (0.,.01):
            builder=newton.ModelBuilder(gravity=(0,0,-9.81))
            for x,y in [(-.01,-.01),(.01,-.01),(0,.01)]:
                builder.add_particle(wp.vec3(x,y,.002),wp.vec3(0),.001,radius=.002)
            builder.add_triangle(0,1,2,tri_ke=100.);builder.add_ground_plane()
            body=builder.add_body(xform=wp.transform(wp.vec3(0,0,.023),wp.quat_identity()),mass=.1)
            builder.add_shape_box(body,hx=.1,hy=.1,hz=.02)
            model=builder.finalize(device=device)
            solver=SolverFBA(model,iterations=10,integrate_with_external_rigid_solver=True,
                             contact_warmstart=True,contact_regularization=gamma)
            a,b=model.state(),model.state();collision=newton.CollisionPipeline(model);contacts=collision.contacts()
            collision.collide(a,contacts);solver.step(a,b,model.control(),contacts,.002)
            reaction=solver.contact_reactions(dt=.002,sample_time=0)
            self.assertIsNone(solver._contact_extra)
            forces.append(float(np.linalg.norm(reaction.forces,axis=1).max()))
            # Opposing prescribed surfaces cannot fit the particle diameter.
            # This is a Newton-direction regression, not a feasible-contact solution.
            momentum=(model.particle_mass.numpy()[:,None]*b.particle_qd.numpy()).sum(0)
            gravity=np.array([0,0,-9.81])*float(model.particle_mass.numpy().sum())*.002
            np.testing.assert_allclose(momentum,-reaction.forces.sum(0)*.002+gravity,atol=2e-5,rtol=.03)
        self.assertGreater(forces[0],1e4)
        self.assertLess(forces[1],1e3)
        self.assertGreater(forces[1],1.)

    def test_compliant_contact_stiffens_before_the_particle_radius(self):
        import warp as wp
        import newton
        from ars.base.records.artifacts import RunContext
        from ars.world.physics.backends.fba import SolverFBA
        ctx=RunContext.create(task_id='fba-contact-barrier',candidate_commit='a' * 40)
        wp.config.kernel_cache_dir=str(ctx.cache/'warp');device=os.environ.get('ARS_FBA_TEST_DEVICE','cpu')
        r,k=.002,100.
        for mass in (.001,.1):
            builder=newton.ModelBuilder(gravity=(0,0,-9.81))
            for x,y in ((-.01,-.01),(.01,-.01),(0,.01)):
                builder.add_particle(wp.vec3(x,y,r),wp.vec3(0),mass,radius=r)
            builder.add_triangle(0,1,2,tri_ke=25.);builder.add_ground_plane()
            model=builder.finalize(device=device)
            solver=SolverFBA(model,iterations=5,nsn_linear_iterations=10,contact_stiffness=k,rayleigh_alpha=4.)
            a,b=model.state(),model.state();collision=newton.CollisionPipeline(model);contacts=collision.contacts()
            for _ in range(240):
                collision.collide(a,contacts);solver.step(a,b,model.control(),contacts,1/120);a,b=b,a
            z=a.particle_q.numpy()[:,2]
            # Equilibrium of the thickness barrier k p / (1 - p/r) = m g: a light particle keeps F = k p (0.098 mm
            # linear, 0.093 mm barrier); a heavy one, 9.8 mm deep under the linear law, stops 1.66 mm into its radius.
            weight=mass*9.81;p=weight/k/(1+weight/(k*r))
            np.testing.assert_allclose(z,r-p,atol=2e-5,rtol=0)
            self.assertTrue((z>0).all(),z)

class CPUDenseHostPathTests(unittest.TestCase):
    """The CPU runs the dense Schur products with NumPy instead of the Warp kernels, which Warp runs serially there."""

    def assert_same(self, actual, expected):
        self.assertLessEqual(np.abs(actual - expected).max(), 1e-12 * np.abs(expected).max())

    def test_nsn_dense_steps_match_the_kernels(self):
        import warp as wp
        from ars.world.physics.backends.fba.kernels import core as K
        from ars.world.physics.backends.fba.kernels import tiled as T
        from ars.world.physics.backends.fba.solver import _nsn_a_schur, _nsn_penetration, _nsn_rhs
        rng = np.random.default_rng(4096)
        n, cap, dt, block = 301, 320, 1 / 120, int(T._NSN_MATVEC_BLOCK_DIM)
        n_pad = -(-n // int(T._NSN_MATVEC_TILE_K)) * int(T._NSN_MATVEC_TILE_K)
        W, r, omega, lam, pene0, h, compliance = (wp.array(rng.normal(size=shape), dtype=wp.float64, device='cpu')
                                                  for shape in [(cap, cap)] + [cap] * 6)
        # The solver keeps omega and lambda zero past the active rows.
        omega.numpy()[n:], lam.numpy()[n:] = 0., 0.
        tail = [wp.int32(n), wp.int32(n_pad), wp.float64(dt)]
        cases = (
            (lambda out: _nsn_penetration(r, W, omega, lam, n, n_pad, dt, out, block, 'cpu'),
             lambda out: wp.launch_tiled(T.compute_penetration_kernel, dim=n, inputs=[r, W, omega, lam, *tail],
                                         outputs=[out], block_dim=block, device='cpu'), (cap,)),
            (lambda out: _nsn_rhs(h, omega, pene0, r, W, lam, n, n_pad, dt, out, block, 'cpu'),
             lambda out: wp.launch_tiled(T.compute_nsn_rhs_kernel, dim=n, inputs=[h, omega, pene0, r, W, lam, *tail],
                                         outputs=[out], block_dim=block, device='cpu'), (cap,)),
            (lambda out: _nsn_a_schur(W, omega, compliance, n, out, 'cpu'),
             lambda out: wp.launch(K.build_a_schur_kernel, dim=(n, n), inputs=[W, omega, compliance], outputs=[out],
                                   device='cpu'), (cap, cap)),
        )
        for host, kernel, shape in cases:
            actual, expected = (wp.zeros(shape, dtype=wp.float64, device='cpu') for _ in range(2))
            host(actual)
            kernel(expected)
            self.assert_same(actual.numpy(), expected.numpy())

    def test_pcr_matvec_matches_the_tiled_kernel(self):
        import warp as wp
        from ars.world.physics.backends.fba.linear.pcr import _PCR_BLOCK_DIM, _PCR_TILE_K, _matvec, _matvec_tiled_kernel
        rng = np.random.default_rng(77)
        n, cap = 257, 300
        n_pad = -(-n // int(_PCR_TILE_K)) * int(_PCR_TILE_K)
        # The active block of a larger buffer, as the NSN step passes it.
        A = wp.array(rng.normal(size=(cap, cap)), dtype=wp.float64, device='cpu')[:n, :n]
        x = wp.array(rng.normal(size=cap), dtype=wp.float64, device='cpu')
        actual, expected = (wp.zeros(cap, dtype=wp.float64, device='cpu') for _ in range(2))
        _matvec(A, x, n, n_pad, actual, 'cpu')
        wp.launch_tiled(_matvec_tiled_kernel, dim=n, inputs=[A, x, n_pad], outputs=[expected],
                        block_dim=_PCR_BLOCK_DIM, device='cpu')
        self.assert_same(actual.numpy(), expected.numpy())

    def test_schur_composition_matches_the_kernels(self):
        import functools
        import warp as wp
        from types import SimpleNamespace
        from ars.world.physics.backends.fba.kernels.core import add_slot_terms_W_kernel, compose_W_from_wi_kernel
        from ars.world.physics.backends.fba.linear.solver import FBALinearSolver
        rng = np.random.default_rng(1234)
        particles, k, cap = 60, 45, 200
        rank = np.full(particles, -1, dtype=np.int32)
        isodofs = rng.choice(particles, k, replace=False)
        rank[isodofs] = np.arange(k)
        wi = rng.normal(size=(48, 48))
        wi[k:], wi[:, k:] = 0., 0.
        for width in (1, 3):
            # Contacts of three rows (a normal and two tangents) on the same particles, then single rows.
            slots = rng.choice(isodofs, (70, width)).astype(np.int32)
            slots[:, 1:][rng.random((70, width - 1)) < .4] = -1
            alpha = np.where(slots >= 0, rng.random((70, width)), 0.).astype(np.float32)
            order = np.r_[np.repeat(np.arange(40), 3), np.arange(40, 70)]
            slots, alpha = slots[order], alpha[order]
            n = slots.shape[0]
            directions = rng.normal(size=(n, 3)).astype(np.float32)
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            cpu = functools.partial(wp.array, device='cpu')
            fake = SimpleNamespace(
                _row_slots=(cpu(slots, dtype=wp.int32), cpu(alpha, dtype=wp.float32)) if width > 1 else None,
                _row_particle_d=cpu(slots[:, 0], dtype=wp.int32), _row_alpha_d=cpu(alpha[:, 0], dtype=wp.float32),
                _isodof_rank_d=cpu(rank, dtype=wp.int32), _Wi_v=cpu(wi + wi.T, dtype=wp.float64),
                _row_dir_d=cpu(directions, dtype=wp.vec3),
                _W_device_d=wp.zeros((cap, cap), dtype=wp.float64, device='cpu'))
            FBALinearSolver._compose_dense_on_host(fake, n, block=64)
            expected = wp.zeros((cap, cap), dtype=wp.float64, device='cpu')
            wp.launch(compose_W_from_wi_kernel, (n, n), [fake._row_particle_d, fake._row_dir_d, fake._row_alpha_d,
                                                         fake._isodof_rank_d, fake._Wi_v], [expected], device='cpu')
            if width > 1:
                wp.launch(add_slot_terms_W_kernel, (n, n), [*fake._row_slots, fake._row_dir_d, fake._isodof_rank_d,
                                                            fake._Wi_v], [expected], device='cpu')
            self.assert_same(fake._W_device_d.numpy(), expected.numpy())

    def test_cpu_contact_step_skips_the_serial_dense_kernels(self):
        import warp as wp
        import newton
        from unittest import mock
        from ars.world.physics.backends.fba import SolverFBA
        dense = {'compose_W_from_wi_kernel', 'add_slot_terms_W_kernel', 'compute_wi_tiled_kernel',
                 'build_a_schur_kernel', 'compute_penetration_kernel', 'compute_nsn_rhs_kernel', '_matvec_tiled_kernel'}
        builder = newton.ModelBuilder(gravity=(0, 0, -9.81))
        for x, y in ((-.01, -.01), (.01, -.01), (0, .01)):
            builder.add_particle(wp.vec3(x, y, .002), wp.vec3(0), .01, radius=.002)
        builder.add_triangle(0, 1, 2, tri_ke=25.)
        builder.add_ground_plane()
        model = builder.finalize(device='cpu')
        solver = SolverFBA(model, iterations=5, nsn_linear_iterations=10)
        a, b, control = model.state(), model.state(), model.control()
        collision = newton.CollisionPipeline(model)
        contacts = collision.contacts()
        launched = set()
        def record(launch):
            def call(kernel, *args, **kwargs):
                launched.add(kernel.key)
                return launch(kernel, *args, **kwargs)
            return call
        with (mock.patch.object(wp, 'launch', record(wp.launch)),
              mock.patch.object(wp, 'launch_tiled', record(wp.launch_tiled))):
            for _ in range(3):
                collision.collide(a, contacts)
                solver.step(a, b, control, contacts, 1 / 120)
                a, b = b, a
        self.assertIn('compute_frictional_fb_kernel', launched)
        self.assertEqual(launched & dense, set())

if __name__=='__main__':unittest.main()
