import unittest

import numpy as np

from ars.world.physics.core.particles.materials.granular_repose import heap_angle_deg


class FreeHeapMeasurement(unittest.TestCase):
    def test_translated_cone(self):
        radii, azimuths = np.meshgrid(np.arange(.001, .061, .001),
                                      np.arange(64) * np.pi / 32)
        points = np.column_stack(((radii * np.cos(azimuths)).ravel() + .18,
                                  (radii * np.sin(azimuths)).ravel() - .07,
                                  (.12 - radii * np.tan(np.radians(32.6))).ravel()))
        self.assertAlmostEqual(heap_angle_deg(points, .0025), 32.6, delta=.5)
