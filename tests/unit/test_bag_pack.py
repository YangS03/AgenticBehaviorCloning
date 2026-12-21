"""The bottom, rim and carry loops share edges in one shell."""
import unittest

import numpy as np

from ars.base.contracts.scene.cloth_uipc import ClothUipcConfig
from ars.world.assets.shapes.bags import cut


class BagCutTest(unittest.TestCase):
    def test_integral_cut_and_closed_rod(self):
        import trimesh
        from ars.front.agent_terminal.tools.cloth import uipc_cloths
        for style in ('loops', 'drawstring'):
            row = dict(kind='bag', name='bag', handles=style, center=[0, 0, 0])
            fields, report = uipc_cloths([row], None)
            config = ClothUipcConfig.from_dict(fields)
            vertices, faces, rim, wall, seam, rod = cut(config.cloths[0])
            self.assertEqual(report["particles"], len(vertices) + (rod.segments if rod else 0))
            mesh = trimesh.Trimesh(vertices, faces, process=False)
            self.assertTrue(mesh.is_winding_consistent)
            self.assertEqual(mesh.body_count, 1)
            self.assertLessEqual(np.bincount(mesh.edges_unique_inverse).max(), 2)
            if style == 'loops':
                self.assertEqual(mesh.euler_number, -1)
            else:
                self.assertEqual(rod.nodes[0], rod.nodes[-1])
                band = trimesh.Trimesh(vertices, faces[wall:], process=False)
                self.assertEqual(len(band.split(only_watertight=False)), 1)
                self.assertEqual(len(seam), len(rim)-1)
                # Between the slit edges the rod lies below the fold and between its layers.
                inner = vertices[rim[1:]]
                outer = vertices[rim[-1]+1:rim[-1]+len(inner)+1]
                path = np.asarray(rod.nodes[:len(inner)])
                depth = np.linalg.norm(outer-inner, axis=1)
                radial = np.linalg.norm(path[:, :2]-inner[:, :2], axis=1)
                self.assertTrue(np.all((radial > rod.radius) & (radial < depth-rod.radius)))
                self.assertTrue(np.all(path[:, 2]+rod.radius < inner[:, 2]))
                np.testing.assert_allclose(np.linalg.norm(vertices[np.array(seam)[:, 0]] -
                                                          vertices[np.array(seam)[:, 1]], axis=1), .00085)

    def test_flat_tube_and_shared_bottom_seal(self):
        from ars.base.contracts.scene.bags import Bag
        for style in ('loops', 'drawstring'):
            bag = Bag('bag', (0, 0, 0), handles=style)
            rest, faces, rim, wall, seam, _ = cut(bag, flat=True)
            axis = int(style == 'drawstring')
            np.testing.assert_allclose(rest[:rim[-1]+1, 1-axis], 0.)
            bottom = rest[:, 2] == 0.
            self.assertEqual(bottom.sum(), len(rim)//2+1)
            edges = faces[:wall][bottom[faces[:wall]].sum(1) == 2]
            seal = np.sort(edges[bottom[edges]].reshape(-1, 2), axis=1)
            weld, count = np.unique(seal, axis=0, return_counts=True)
            np.testing.assert_array_equal(count, 2)
            self.assertAlmostEqual(abs(np.diff(rest[weld, axis], axis=1)).sum(), np.pi*bag.radius)
            if style == 'loops':
                a, b = np.array(seam).T
                np.testing.assert_allclose(rest[a], rest[b], atol=1e-12)
            opened = cut(bag)[0]
            self.assertGreater(np.ptp(opened[rim, 1]), bag.radius)

    def test_clear_width_of_tilted_slit(self):
        from ars.world.physics.effects.uipc.bags import clear_width
        rim = np.array([[0., 0., 0.], [.10, 0., 0.], [.10, .009, .012], [0., .009, .012]])
        self.assertAlmostEqual(clear_width(rim), .015, delta=.0002)
