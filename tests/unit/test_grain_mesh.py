"""The ellipsoid drawn for every grain: a closed surface that gives each vertex a smooth normal."""
import unittest

import numpy as np

from ars.world.render.deformables.ellipsoids import grain


class GrainMesh(unittest.TestCase):
    def test_closed_outward_without_zero_area_triangles(self):
        axes = np.array([.0032, .0011, .0009])
        points, faces = grain(axes)
        np.testing.assert_allclose((points/axes)**2 @ np.ones(3), 1., atol=1e-5)
        self.assertEqual(len(np.unique(np.round(points/axes, 5), axis=0)), len(points))
        self.assertEqual(sorted(set(faces.flatten())), list(range(len(points))))
        edges = {(int(a), int(b)) for f in faces for a, b in zip(f, np.roll(f, -1))}
        self.assertEqual(len(edges), faces.size)
        self.assertEqual(edges, {(b, a) for a, b in edges})
        corners = points[faces]/axes
        normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
        self.assertGreater((normals*corners.mean(axis=1)).sum(axis=1).min(), 1e-3)


if __name__ == '__main__':
    unittest.main()
