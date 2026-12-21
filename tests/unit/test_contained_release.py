from types import SimpleNamespace
import unittest

import numpy as np
import warp as wp

from ars.base.contracts.scene.particles import ParticleEntity, ParticleFill
from ars.world.physics.core.particles.contained_release import ContainedRelease
from ars.world.physics.core.particles.seeding import recipe


class PointVelocity(unittest.TestCase):
    def test_moving_cavity(self):
        entity = ParticleEntity('content', 'water', ParticleFill(1.234567, release_body='parent',
                                region=((0., 0., 0.), (.02, .02, .02))), spacing_m=.005)
        _, spacing, count = recipe(entity)
        self.assertAlmostEqual(count*spacing**3*1e6, entity.fill.volume_ml)
        def array(values, dtype):
            return wp.array(values, dtype=dtype, device='cpu')
        com = [.002, .003, .004]
        model = SimpleNamespace(device='cpu', body_label=['parent'], body_com=array([com], wp.vec3),
                                particle_flags=wp.zeros(count, dtype=int, device='cpu'))
        state = SimpleNamespace(particle_q=wp.zeros(count, dtype=wp.vec3, device='cpu'),
                                particle_qd=wp.zeros(count, dtype=wp.vec3, device='cpu'))
        rigid = SimpleNamespace(body_qd=array([[1., 2., 3., 0., 0., 4.]], wp.spatial_vector))
        pose = array([[.1, .2, .3, 0., 0., 1., 0.]], wp.transform)
        source = ContainedRelease(model, entity, 0, count)
        source.open()
        source.step(state, rigid, pose, .01)
        rotation = np.array([-1., -1., 1.])
        local = source.local.numpy()
        np.testing.assert_allclose(state.particle_q.numpy(), local*rotation+[.1, .2, .3], atol=1e-7)
        velocity = [1., 2., 3.] + np.cross([0., 0., 4.], (local-com)*rotation)
        np.testing.assert_allclose(state.particle_qd.numpy(), velocity, atol=1e-6)
