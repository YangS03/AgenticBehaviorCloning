import unittest

import numpy as np

from ars.base.contracts.scene.particles import WaterPhase
from ars.world.physics.core.particles.boiling import transfer


class WaterPhaseLaw(unittest.TestCase):
    def test_cool_surface_and_hot_interior(self):
        xyz = np.array([[0., 0., 0.], [0., 0., .01], [.02, 0., 0.], [.02, 0., .02]])
        active = np.array([True, True, True, False])
        rem = np.full(4, 1_000_000)
        temp = np.array([99., 99., 101., 100.])
        spec = WaterPhase(2257., 1.e-7)
        for steps in (1, 2):
            left = rem.copy()
            carry = np.zeros(5)
            for _ in range(steps):
                left -= transfer(xyz, active, left, temp, .01, spec, 1000., 1 / steps, carry)
            np.testing.assert_array_equal(rem - left, [0, 10, 1_000_000, 0])
