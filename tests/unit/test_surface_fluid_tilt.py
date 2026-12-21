import math
import unittest

import numpy as np

from ars.world.physics.effects.common.surface_fluid.tilt import advance_mode


class SloshModeTest(unittest.TestCase):
    def test_settled_tilt_and_horizontal_acceleration(self):
        radius, depth = .032, .045
        for dt in (1/60, 1/120):
            for angle, acceleration in ((0, 0), (20, 0), (40, 0), (0, 2)):
                theta = math.radians(angle)
                gravity = np.array([9.81*math.sin(theta)-acceleration, 0., -9.81*math.cos(theta)])
                slope = rate = np.zeros(2)
                for _ in range(round(10/dt)):
                    slope, rate = advance_mode(slope, rate, gravity, radius, depth, 1.65, dt)
                np.testing.assert_allclose(radius*slope, radius*gravity[:2]/-gravity[2], atol=.00002)
