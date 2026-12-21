"""Check the reduced Bunker drive against its two belt speed bounds."""
import unittest

import numpy as np

from ars.world.robots.drives import tracked
from ars.world.robots.drives.dynamic_planar import effort


class TrackedFallback(unittest.TestCase):
    def test_combined_turn_and_translation_share_belt_speed(self):
        y = np.array([.3495, -.3495])
        r = .051
        matrix = tracked.encoder_matrix(2*y[0], r)
        request = np.array([1.5, .2, 1.])
        np.testing.assert_allclose(matrix @ request, tracked.commands(request, y, np.array([r, r])))
        # Isolate the belt-speed constraint from the force budget in this controller test.
        limits = dict(max_speed_m_s=1.5, max_yaw_rad_s=1.5/y[0], wheel_velocity_matrix=matrix,
                      wheel_rate_limit_rad_s=1.5/r, max_accel_m_s2=2., max_yaw_accel_rad_s2=2.,
                      traction_mu=1., force_N=1000., torque_Nm=1000., traction_radius_m=y[0])
        twist = effort(request, np.zeros(3), 0., 1., 1., 1., limits, holonomic=False)
        rates = matrix @ twist
        self.assertAlmostEqual(max(abs(rates))*r, 1.5)
        self.assertEqual(twist[1], 0.)
        np.testing.assert_allclose(tracked.odometry(rates, y, np.full(2, r)), twist, atol=1e-12)
