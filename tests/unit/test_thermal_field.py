import unittest

import numpy as np

from ars.world.physics.effects.common.scene_rules.thermal.network import advance


class LumpedHeat(unittest.TestCase):
    def test_power_cooling_and_balance(self):
        # Independent signed power and Newton cooling, then isolate a conducting pair.
        capacity = np.array([4., 2.])
        initial = np.array([330., 300.])
        loss, power = np.array([2., 0.]), np.array([0., -3.])
        empty = (np.array([], int), np.array([], int), np.array([]))
        args = capacity, 300., loss, power, np.zeros(2, bool), empty
        t, energy = advance(initial, *args, 2.)
        expected = np.array([300. + 30.*np.exp(-1.), 297.])
        np.testing.assert_allclose(t, expected, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(energy, [-6., 4.*(330.-expected[0])])
        half, _ = advance(initial, *args, 1.)
        np.testing.assert_allclose(advance(half, *args, 1.)[0], t, atol=1.e-12, rtol=0)
        pairs = np.array([0]), np.array([1]), np.array([2.])
        t, energy = advance(initial, capacity, 300., loss*0, power*0, np.zeros(2, bool), pairs, 1.)
        self.assertAlmostEqual(t[0]-t[1], 30.*np.exp(-1.5))
        self.assertAlmostEqual(capacity @ (t-initial), 0.)
        np.testing.assert_array_equal(energy, 0.)
