"""Rigid cut geometry, interrupted coverage and volume-weighted mass properties."""

import unittest

import numpy as np
import trimesh
from ars.world.physics.effects.common.cutting.geometry import Kerf, solid, surface


class CutGeometryTest(unittest.TestCase):
    def test_oblique_partition_and_mass_properties(self):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.03)
        shape = solid(mesh)
        for x, angle in ((0.004, 0.31), (-0.009, -0.47)):
            along = np.array([np.sin(angle), np.cos(angle), 0.0])
            edge = np.array([np.array([x, 0.0, 0.04]) + a * along for a in (-0.05, 0.05)])
            kerf = Kerf(shape, edge, np.array([0.0, 0.0, -1.0]))
            middle = edge - [0, 0, 0.04]
            self.assertGreater(kerf.advance(edge, middle), 0.0)
            self.assertFalse(kerf.complete)
            self.assertEqual(kerf.advance(middle, edge), 0.0)
            self.assertEqual(kerf.advance(edge, middle), 0.0)
            kerf.advance(middle, edge - [0, 0, 0.08])
            self.assertTrue(kerf.complete)
            from ars.world.physics.effects.common.cutting.pieces import Pieces, Piece
            from types import SimpleNamespace
            pieces = Pieces(SimpleNamespace(cuttables=[]))
            pieces.parts["apple"] = Piece("apple", SimpleNamespace(name="apple", min_piece_volume_m3=1e-12),shape,[shape])
            pieces.next_id["apple"] = 1
            n = kerf.axes[2]
            pieces.divide("apple", n, float(n @ kerf.origin))
            parts = [surface(p.shape) for p in pieces.parts.values()]
            self.assertTrue(all(p.is_watertight for p in parts))
            self.assertAlmostEqual(sum(p.volume for p in parts), mesh.volume, places=12)
            inertia = np.zeros((3, 3))
            for p in parts:
                d = p.center_mass - mesh.center_mass
                inertia += p.moment_inertia + p.volume * (d @ d * np.eye(3) - np.outer(d, d))
            np.testing.assert_allclose(inertia, mesh.moment_inertia, atol=1e-14)

    def test_cut_state_round_trip_continues_identically(self):
        # The checkpoint's cut state (world.physics.effects.common.cutting.checkpoint): a half-cut kerf in an opening, the blade edges
        # and the approach trace survive JSON and continue the stroke with bit-identical uncut area.
        import json
        from collections import namedtuple
        from types import SimpleNamespace
        from ars.world.physics.effects.common.cutting.checkpoint import apply_state, state_of, topology
        from ars.world.physics.effects.common.cutting.pieces import Pieces, Piece
        shape = solid(trimesh.creation.icosphere(subdivisions=2, radius=0.03))
        blade = namedtuple("Blade", "body")("knife")

        def pieces():
            result = Pieces(SimpleNamespace(cuttables=[]))
            result.parts["apple"] = Piece("apple", SimpleNamespace(name="apple"), shape, [shape])
            result.next_id["apple"] = 1
            return result

        live = pieces()
        edge = np.array([[0.004, -0.05, 0.04], [0.004, 0.05, 0.04]])
        kerf = Kerf(shape, edge, np.array([0.0, 0.0, -1.0]))
        kerf.advance(edge, edge - [0, 0, 0.03])
        kerf.advance(edge - [0, 0, 0.03], edge - [0, 0, 0.035])
        live.parts["apple"].kerfs.append(kerf)
        live.openings["apple", blade] = kerf
        live.edges["knife", "apple"] = edge - [0, 0, 0.035]
        live.approach["knife", "apple"] = [edge, edge - [0, 0, 0.01]]
        saved = json.loads(json.dumps(state_of(live)))
        restored = pieces()
        apply_state(restored, saved, [blade])
        self.assertEqual(json.loads(json.dumps(state_of(restored))), saved)
        self.assertEqual(topology(saved), topology(json.loads(json.dumps(state_of(live)))))
        self.assertIs(restored.openings["apple", blade], restored.parts["apple"].kerfs[0])
        step = (edge - [0, 0, 0.035], edge - [0, 0, 0.05])
        self.assertEqual(kerf.advance(*step), restored.parts["apple"].kerfs[0].advance(*step))
        self.assertEqual(kerf.remaining.area(), restored.parts["apple"].kerfs[0].remaining.area())

    def test_piece_goal_intervals_and_missing_piece(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator

        state = dict(pieces={"apple": {"apple/1": 0.003, "apple/2": 0.001}})
        for kind, subject, bound, expected in (
            ("piece_count", "apple", 2, True),
            ("piece_count", "apple", 1, False),
            ("piece_volume", "apple/1", 0.003, True),
            ("piece_volume", "apple/3", 0, False),
        ):
            goal = Goal.parse(dict(kind=kind, subject=subject, lower=bound, upper=bound))
            self.assertEqual(GoalEvaluator(goal)(state).success, expected)
