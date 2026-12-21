"""Swept contact of MPM particles with a thin moving wall."""
import os
import unittest

import newton
import numpy as np
import warp as wp

from ars.world.physics.backends.mpm.rheology import CellContactMPM
from ars.world.physics.backends.mpm.sweep import sweep_colliders

DT, HALF, RADIUS = .01, .002, .001


class Sweep(unittest.TestCase):
    def run_sweep(self, start, end, wall_start, wall_end, two_way=False):
        """Particles moving start -> end while a 4 mm wall normal to x moves from wall_start to wall_end."""
        device = os.environ.get("ARS_TEST_DEVICE", "cpu")
        builder = newton.ModelBuilder()
        CellContactMPM.register_custom_attributes(builder)
        wall = builder.add_body(mass=1.)
        builder.add_shape_box(wall, hx=HALF, hy=.1, hz=.1)
        velocity = (np.asarray(end)-start)/DT
        builder.add_particles(np.asarray(start).tolist(), velocity.tolist(), [.001]*len(start),
                              radius=[RADIUS]*len(start))
        model = builder.finalize(device=device)
        solver = CellContactMPM(model, CellContactMPM.Config(voxel_size=.02))

        def pose(x):
            return wp.array([wp.transform((x, 0., 0.), wp.quat_identity())], dtype=wp.transform, device=device)

        q = wp.array(end, dtype=wp.vec3, device=device)
        qd = wp.clone(model.particle_qd)
        rows = (wp.full(len(start), -1, dtype=int, device=device),
                *(wp.zeros(len(start), dtype=wp.vec3, device=device) for _ in range(2)))
        body_qd = wp.array([((wall_end-wall_start)/DT, 0., 0., 0., 0., 0.)], dtype=wp.spatial_vector, device=device)
        wp.launch(sweep_colliders, len(start), [
            wp.array(start, dtype=wp.vec3, device=device), model.particle_flags, model.particle_mass,
            model.particle_radius, None, solver._mpm_model.collider, pose(wall_start), pose(wall_end),
            body_qd if two_way else None, DT, q, qd, wp.zeros(len(start), dtype=wp.mat33, device=device),
            *(rows if two_way else (None, None, None))], device=device)
        return q.numpy(), qd.numpy(), [r.numpy() for r in rows]

    def test_wall_faster_than_its_thickness_carries_the_particle(self):
        q, qd, _ = self.run_sweep([[.01, 0., 0.]], [[.01, 0., 0.]], 0., .03)
        np.testing.assert_allclose(q, [[.03+HALF+RADIUS, 0., 0.]], atol=1e-6)
        self.assertAlmostEqual(float(qd[0, 0]), 3., places=4)

    def test_particle_that_meets_no_face_is_unchanged(self):
        start = [[.01, 0., 0.], [-.01, 0., 0.], [.01, .2, 0.]]
        end = [[.04, .01, 0.], [-.02, 0., .01], [-.05, .2, 0.]]
        q, qd, _ = self.run_sweep(start, end, 0., .03)
        np.testing.assert_array_equal(q, np.asarray(end, np.float32))
        np.testing.assert_array_equal(qd, ((np.asarray(end)-start)/DT).astype(np.float32))

    def test_impulse_on_the_wall_balances_the_particle(self):
        for two_way in (False, True):
            start, end = [[.01, 0., .05]], [[-.02, 0., .05]]
            q, qd, (body, linear, angular) = self.run_sweep(start, end, 0., 0., two_way)
            np.testing.assert_allclose(q, [[HALF+RADIUS, 0., .05]], atol=1e-6)
            self.assertAlmostEqual(float(qd[0, 0]), 0., places=5)
        self.assertEqual(body.tolist(), [0])
        np.testing.assert_allclose(linear, [[.001*-3., 0., 0.]], atol=1e-7)
        np.testing.assert_allclose(angular[0, 1], .05*.001*-3., atol=1e-7)


if __name__ == "__main__":
    unittest.main()
