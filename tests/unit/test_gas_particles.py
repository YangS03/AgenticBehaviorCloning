"""A soft puff fades with age and is hidden by nearer geometry."""
import unittest

import numpy as np

from ars.world.render.nyx.clouds import composite


class CloudFilm(unittest.TestCase):
    def test_opacity_and_occlusion(self):
        view = dict(world_from_optical=np.eye(4), fx=40, fy=40, cx=10, cy=10)
        image = np.zeros((21, 21, 3), np.uint8)
        depth = np.full((21, 21), 2.)
        depth[:, :10] = .5
        def draw(alpha):
            return composite(image, depth, view, [(np.array([[0, 0, 1]]), .05, [alpha], (1, 1, 1))])
        full, old = draw(1.), draw(.2)
        self.assertFalse(full[:, :10].any())
        self.assertGreater(full[10, 10, 0], full[10, 12, 0])
        self.assertGreater(full[10, 10, 0], old[10, 10, 0])
        self.assertFalse(draw(0.).any())


class FreePlume(unittest.TestCase):
    def test_drift_and_diffusion(self):
        import warp as wp
        from ars.world.physics.effects.common.scene_rules.gas import advance

        n, dt, diffusion = 8192, .025, .001
        velocity = np.array([.08, -.02, .3])
        pos = wp.zeros(n, dtype=wp.vec3, device='cpu')
        empty = lambda dtype: wp.empty(0, dtype=dtype, device='cpu')
        wp.launch(advance, n, [pos, 1, n, 1, dt, dt, 1., wp.vec3(), wp.vec3(*velocity),
                  diffusion, empty(int), empty(int), empty(wp.transform), empty(wp.vec3),
                  empty(wp.transform)], device='cpu')
        variance = 2*diffusion*dt
        values = pos.numpy()
        np.testing.assert_allclose(values.mean(axis=0), velocity*dt, atol=4*np.sqrt(variance/n))
        np.testing.assert_allclose(values.var(axis=0), variance, rtol=.06)
