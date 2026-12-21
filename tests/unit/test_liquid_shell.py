"""A membrane translating through a stationary drop, both endpoints clear."""
import unittest

import numpy as np
import warp as wp

from ars.world.physics.coupling.liquid_shell import SCALE, ShellCollider, classify, project


class LiquidShellTest(unittest.TestCase):
    def test_sweep_and_impulse(self):
        with wp.ScopedDevice('cpu'):
            def vector(rows):
                return wp.array(rows, dtype=wp.vec3)
            x = vector([[0.,0.,0.], [2.,0.,0.]])
            p = wp.clone(x)
            start = np.array([[-1.,-1.,-1.], [1.,-1.,-1.], [0.,1.,-1.]])
            load = wp.zeros((3,3), dtype=wp.int64)
            mass = wp.full(2, .01)
            wp.launch(project, 2, [x, p, mass, wp.full(2,.1), wp.ones(2,dtype=int), .1,
                      vector(start), vector(start+[0.,0.,2.]), wp.array([[0,1,2]],dtype=wp.vec3i), 0., 1., 0., load])
            np.testing.assert_allclose(p.numpy(), [[0.,0.,1.05], [2.,0.,0.]], atol=1.e-6)
            impulse = ((p.numpy()-x.numpy())*mass.numpy()[:,None]/.1).sum(0)
            np.testing.assert_allclose(load.numpy()/SCALE, -np.outer([.25,.25,.5], impulse), atol=1.e-7)

    def test_sealed_volume(self):
        from types import SimpleNamespace
        from ars.world.physics.core.particles.measures import Measures
        with wp.ScopedDevice('cpu'):
            model = SimpleNamespace(particle_count=3, device='cpu', particle_flags=wp.ones(3, dtype=int),
                                    gravity=wp.array([[0., 0., -9.81]], dtype=wp.vec3))
            measures = Measures(model, [], [('water',0,3)], wp.full(3,.01), [SimpleNamespace(fill=SimpleNamespace(emitter=None))])
            measures.shell_name = 'pouch'
            faces = wp.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]], dtype=wp.vec3i)
            for shift in (0., .25):
                vertices = wp.array(np.vstack([np.zeros(3),np.eye(3)])+shift, dtype=wp.vec3)
                points = wp.array(np.array([[.1,.1,.1], [.2,.2,.2], [.6,.6,.6]])+shift, dtype=wp.vec3)
                measures.update(points, None)
                wp.launch(classify, 3, [points, vertices, faces, measures.region, 0])
                volumes = measures.regions(np.zeros((3,3)))['water']['volumes_ml']
                self.assertAlmostEqual(volumes['pouch'],2.,places=5)
                self.assertAlmostEqual(volumes['in_flight'],1.,places=5)

    def test_one_way_shell_collider_pbf_and_mpm(self):
        from types import SimpleNamespace
        from ars.world.physics.coupling.liquid_shell import ShellColliderStage
        with wp.ScopedDevice('cpu'):
            start = np.array([[-1., -1., -1.], [1., -1., -1.], [0., 1., -1.]], dtype=np.float32)
            end = start + np.array([0., 0., 2.], dtype=np.float32)
            faces = np.array([[0, 1, 2]], dtype=np.int32)
            collider = ShellCollider('cpu', start, faces, np.array([[0, 1]], dtype=np.int32), [(0, 3)], steps=1, friction=0.5)
            pbf_stage = ShellColliderStage(collider, substeps=1)
            mpm_stage = ShellColliderStage(collider, substeps=1)
            collider.stages.extend([pbf_stage, mpm_stage])
            collider.begin(start)
            collider.record(1, end)
            collider.finish()

            # PBF: particle 0 is swept upward by the moving triangle; particle 1 is outside global AABB and untouched.
            x = wp.array([[0., 0., 0.], [5., 0., 0.]], dtype=wp.vec3)
            p = wp.clone(x)
            fluid = SimpleNamespace(spacing=wp.full(2, .1, dtype=float), flags=wp.ones(2, dtype=int))
            pbf_stage.advance_pbf(fluid, x, p, .1)
            np.testing.assert_allclose(p.numpy(), [[0., 0., 1.05], [5., 0., 0.]], atol=1.e-6)

            # MPM: particle 0 is swept upward and its normal velocity matches the triangle velocity (+20 m/s),
            # while tangential velocity is damped by Coulomb friction; distant particle 1 is untouched.
            x_prev = wp.array([[0., 0., 0.], [5., 0., 0.]], dtype=wp.vec3)
            q = wp.clone(x_prev)
            qd = wp.array([[1., 0., 0.], [0., 0., -1.]], dtype=wp.vec3)
            radius = wp.full(2, .05, dtype=float)
            flags = wp.ones(2, dtype=int)
            mpm_stage.advance_mpm(x_prev, q, qd, radius, flags, .1)
            np.testing.assert_allclose(q.numpy(), [[0., 0., 1.05], [5., 0., 0.]], atol=1.e-6)
            self.assertAlmostEqual(float(qd.numpy()[0, 2]), 20.0, places=4)
            self.assertAlmostEqual(float(qd.numpy()[0, 0]), 0.0, places=4)
            np.testing.assert_allclose(qd.numpy()[1], [0., 0., -1.], atol=1.e-6)
