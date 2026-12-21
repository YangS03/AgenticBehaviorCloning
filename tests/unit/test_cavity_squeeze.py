import unittest

import numpy as np

from ars.world.physics.effects.uipc.cavity_squeeze import Cavity


class OpenMesh(unittest.TestCase):
    def test_pinched_translated_tube(self):
        # Open square prism with an analytic cross section, including reversed winding.
        vertices = np.array([[x, y, z] for z in [0., 3.] for x, y in
                             [(0., 0.), (2., 0.), (2., 1.), (0., 1.)]])
        faces = [[0, 2, 1], [0, 3, 2]]
        for i in range(4):
            j = (i + 1) % 4
            faces.extend([[i, j, j+4], [i, j+4, i+4]])
        for order in [np.array(faces), np.fliplr(faces)]:
            cavity = Cavity(order)
            squeezed = vertices * [.7, 1., 1.] + [9., -2., 7.]
            self.assertAlmostEqual(cavity.sample(vertices)[0], 6.)
            volume, center, normal = cavity.sample(squeezed)
            self.assertAlmostEqual(volume, 4.2)
            np.testing.assert_allclose(center, [9.7, -1.5, 10.])
            np.testing.assert_allclose(normal, [0., 0., 1.])
