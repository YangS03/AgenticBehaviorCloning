"""One surface per cable, including the seam of a closed drawstring."""
from types import SimpleNamespace
import unittest

import numpy as np


class StrandSurface(unittest.TestCase):
    def test_particle_and_effect_tubes(self):
        import trimesh
        import warp as wp
        from ars.base.contracts.render.scene import RenderScene
        from ars.world.render.deformables import Surfaces
        from ars.world.render.deformables.strand import CAP, SIDES, STEPS
        t = np.arange(12)*np.pi/6
        p = np.column_stack((np.cos(t), np.sin(t), .12*np.sin(3*t)))
        nodes = wp.array(p, dtype=wp.vec3, device='cpu')
        description = RenderScene((), {}, (), 1, 'cpu', strands=(
            ('rope', 'particle', 0, len(p), .02, None, ()),
            ('cord', 'effect', 0, len(p), .015, None, ())))
        surfaces = Surfaces(description, 'cpu')
        vertices = wp.empty(surfaces.vertex_count, dtype=wp.vec3, device='cpu')
        surfaces.write(None, SimpleNamespace(particle_q=nodes), vertices, nodes)
        for i, (_, _, faces, _, _) in enumerate(surfaces.rows):
            a, b = surfaces.offsets()[i:i+2]
            v = vertices.numpy()[a:b]
            mesh = trimesh.Trimesh(v, faces, process=False)
            self.assertTrue(mesh.is_volume)
            self.assertEqual(mesh.euler_number, 0 if i else 2)
            rings = (v if i else v[:-2]).reshape(-1, SIDES, 3)
            if not i:
                rings = rings[CAP:-CAP]
            mid = rings.mean(1)
            np.testing.assert_allclose(mid[::STEPS], p, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(rings-mid[:, None], axis=2), (.02, .015)[i], atol=1e-6)
            if i:
                tangent = np.roll(mid, -1, axis=0)-mid
                tangent /= np.linalg.norm(tangent, axis=1)[:, None]
                self.assertLess(np.linalg.norm(tangent-np.roll(tangent, 1, axis=0), axis=1).max(), .2)
