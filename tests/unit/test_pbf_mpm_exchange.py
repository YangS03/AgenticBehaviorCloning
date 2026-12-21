"""Analytic swept contact of unequal particle masses."""
from types import SimpleNamespace
import unittest

import numpy as np
import warp as wp

from ars.world.physics.core.particles.boundary_exchange import BoundaryExchange


class Exchange(unittest.TestCase):
    def test_oblique_jet_crossing_a_solid(self):
        def array(data, dtype):
            return wp.array(data, dtype=dtype, device='cpu')
        old = array([[-2., 0., 0.], [0., 0., 0.]], wp.vec3)
        model = SimpleNamespace(device='cpu', particle_count=2, particle_q=old, particle_mass=array([1., 3.], float),
                                particle_radius=array([.5, .5], float), particle_flags=array([1, 1], int))
        stages = [(name, SimpleNamespace(spans=[(i, i+1)]), 1) for i, name in enumerate(('pbf', 'mpm'))]
        contact = BoundaryExchange(model, stages)
        state = SimpleNamespace(particle_q=array([[2., 1., 0.], [0., 1., 0.]], wp.vec3),
                                particle_qd=array([[4., 1., 0.], [0., 1., 0.]], wp.vec3))
        contact.step(model, state, 1.)
        np.testing.assert_allclose(state.particle_qd.numpy(), [[1., 1., 0.], [1., 1., 0.]])
        np.testing.assert_allclose(np.diff(state.particle_q.numpy(), axis=0), [[1., 0., 0.]])
