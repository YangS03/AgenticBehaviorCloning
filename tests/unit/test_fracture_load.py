"""Contact work and impact-centered tessellation."""
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh

from ars.world.physics.effects.common.cutting.fracture import compression_events
from ars.world.physics.effects.common.cutting.geometry import solid, surface
from ars.world.physics.effects.common.cutting.pieces import Piece
from ars.world.physics.effects.common.cutting.shards import cells, impact_sites, shell_geometry


class ImpactLoad(unittest.TestCase):
    def test_compression_work_spans_steps(self):
        for steps in (2, 4):
            events = {}
            point = np.array([.02, -.01, 0.])
            for i in range(steps):
                speeds = (1-i/steps, 1-(i+1)/steps)
                ended = compression_events(events, {'egg|floor': [(2/steps, *speeds, point)]})
                if i+1 < steps:
                    self.assertEqual(ended, [])
            _, impact = ended[0]
            self.assertEqual(impact['work'], 1.)
            np.testing.assert_allclose(impact['moment'], point)
            self.assertEqual(events, {})

    def test_solid_cells_follow_impact(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        shape = solid(mesh)
        part = Piece('body', SimpleNamespace(fracture=SimpleNamespace(thickness_m=None)), shape, [shape])
        for sign in (-1, 1):
            impact = np.array([sign, 0., 0.])
            sites = impact_sites(part, impact, 8)
            fragments = list(cells(part, sites))
            np.testing.assert_allclose(sites[0], impact)
            self.assertEqual(len(fragments), 8)
            volumes = [chunk.volume() for chunk, _, _ in fragments]
            self.assertAlmostEqual(sum(volumes), shape.volume())
            self.assertLess(volumes[0], max(volumes))

    def test_open_cup_keeps_a_finite_wall(self):
        mesh = trimesh.creation.icosphere(subdivisions=2)
        cup = mesh.submesh([mesh.triangles_center[:, 2] < 0], append=True)
        thickness = .005
        shell, hulls = shell_geometry(cup, thickness)
        self.assertTrue(surface(shell).is_watertight)
        self.assertAlmostEqual(shell.volume() / (thickness * cup.area), 1., delta=.03)
        self.assertTrue(all(np.linalg.norm(surface(h).vertices, axis=1).min() > .98 for h in hulls))
