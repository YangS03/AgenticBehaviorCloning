"""init_state OmniReset geometry: antipodal grasps of primitives, gripper orientation, approach cone and the planar
board transform (pure numpy, no physics), and the held_carry family's carry, draws, hold checks and parameters."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import grasps
from ars.app.learning.init_state import omnireset
from ars.app.learning.init_state.omnireset import planar_transform
from ars.base.contracts.robots.acceptance import SLIP_M

BOX = [dict(kind='box', scale=[.02, .01, .01], local=[0., 0., 0., 0., 0., 0., 1.])]


class GraspTests(unittest.TestCase):
    def test_surface_points_lie_on_the_box(self):
        points, normals = grasps.surface(BOX, 400, np.random.default_rng(0))
        self.assertEqual(len(points), 400)
        on_face = np.isclose(np.abs(points) / [.02, .01, .01], 1., atol=1e-6).any(1)
        self.assertTrue(on_face.all())
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=1e-9)

    def test_box_antipodal_grasps_close_across_faces(self):
        rng = np.random.default_rng(1)
        points, normals = grasps.surface(BOX, 300, rng)
        found = grasps.antipodal(points, normals, min_width=.005, max_width=.03, friction_deg=10., count=64, rng=rng)
        self.assertEqual(len(found), 64)
        for centre, axis, width in found:
            self.assertTrue(np.all(np.abs(centre) <= [.02, .01, .01]))
            # within the friction cone of a face normal: closes across y or z (width 2 cm); x (4 cm) is too wide
            self.assertGreater(np.max(np.abs(axis[1:])), np.cos(np.radians(10.)))
            self.assertAlmostEqual(width, .02, delta=.02 * (1 / np.cos(np.radians(10.)) - 1) + 1e-6)
        pairs = {(tuple(np.round(c, 9)), w) for c, _, w in found}
        self.assertEqual(len(pairs), len(found))                       # each unordered pair once

    def test_cylinder_too_wide_has_no_grasp(self):
        shapes = [dict(kind='cylinder', scale=[.05, .05], local=[0., 0., 0., 0., 0., 0., 1.])]
        rng = np.random.default_rng(2)
        points, normals = grasps.surface(shapes, 200, rng)
        self.assertEqual(grasps.antipodal(points, normals, min_width=.005, max_width=.08, friction_deg=10., count=8,
                                          rng=rng), [])

    def test_gripper_rotation_and_approach(self):
        rng = np.random.default_rng(3)
        closing = np.array([1., 1., 0.]) / np.sqrt(2)
        approach = grasps.approach_for(closing, 30., rng)
        self.assertAlmostEqual(float(np.dot(approach, closing)), 0., places=9)
        self.assertGreaterEqual(float(np.dot(approach, [0., 0., -1.])), np.cos(np.radians(30.)) - 1e-9)
        r = grasps.gripper_rotation([0., 0., 1.], [1., 0., 0.], approach, closing)
        np.testing.assert_allclose(r.apply([0., 0., 1.]), approach, atol=1e-6)
        np.testing.assert_allclose(r.apply([1., 0., 0.]), closing, atol=1e-6)
        self.assertIsNone(grasps.approach_for(np.array([0., 0., 1.]), 30., rng))   # vertical closing: no side approach


class PlanarTransformTests(unittest.TestCase):
    def test_pivot_and_offset(self):
        pivot = (.4, .1)
        p, r = planar_transform(pivot, (0., 0., .7))
        np.testing.assert_allclose(p + r.apply([.4, .1, .05]), [.4, .1, .05], atol=1e-12)   # rotation about the pivot
        p, r = planar_transform(pivot, (.03, -.02, np.radians(90.)))
        np.testing.assert_allclose(p + r.apply([.5, .1, 0.]), [.43, .08 + .1, 0.], atol=1e-12)
        self.assertAlmostEqual(r.as_euler('zyx')[0], np.pi / 2)



class HeldCarryTests(unittest.TestCase):
    PARAMS = dict(omnireset.DEFAULTS['held_carry'], trajectories=['t.json'])

    def test_carried_body_keeps_its_pose_relative_to_the_tcp(self):
        rng = np.random.default_rng(4)
        old = (rng.normal(size=3), Rotation.random(random_state=1))
        new = (rng.normal(size=3), Rotation.random(random_state=2))
        body = (rng.normal(size=3), Rotation.random(random_state=3))
        p, r = omnireset.carry_rigidly(old, new, body)
        np.testing.assert_allclose(new[1].inv().apply(p - new[0]), old[1].inv().apply(body[0] - old[0]), atol=1e-12)
        self.assertLess((new[1].inv() * r * (old[1].inv() * body[1]).inv()).magnitude(), 1e-9)

    def test_offset_draws_stay_in_range(self):
        rng = np.random.default_rng(5)
        params = dict(self.PARAMS, xyz_m=[[-.01, -.02, 0.], [.01, .02, .03]], yaw_deg=[-20., 20.], tilt_deg=[0., 5.])
        quarter = Rotation.from_euler('z', 90., degrees=True)
        for _ in range(200):
            shift, turn = omnireset.tcp_offset(params, rng, Rotation.identity())
            self.assertTrue(np.all(shift >= [-.01, -.02, 0.]) and np.all(shift <= [.01, .02, .03]))
            self.assertLessEqual(turn.magnitude(), np.radians(20. + 5.) + 1e-9)
            self.assertLessEqual(np.degrees(np.arccos(np.clip(turn.apply([0., 0., 1.])[2], -1., 1.))), 5. + 1e-6)
            shift, _ = omnireset.tcp_offset(params, rng, quarter)       # frame axes: x of the frame is world y
            local = quarter.inv().apply(shift)
            self.assertTrue(np.all(local >= np.array([-.01, -.02, 0.]) - 1e-12) and np.all(local <= np.array([.01, .02, .03]) + 1e-12))

    def builder(self, held, drift=0.):
        steps = []
        builder = SimpleNamespace(step=lambda n=1: steps.append(n), held=Mock(return_value=held))
        builder.relative = lambda body: (np.array([drift * len(steps), 0., 0.]), None)
        return builder

    def test_hold_check_rejects_a_dropped_or_slipping_carry(self):
        family, info = omnireset.FAMILIES['held_carry'], dict(held=[3])
        with self.assertRaisesRegex(Exception, '^dropped$'):
            family.generate(self.builder([]), self.PARAMS, info)
        with self.assertRaisesRegex(Exception, '^slip$'):
            family.generate(self.builder([3], drift=SLIP_M), self.PARAMS, info)
        self.assertEqual(family.generate(self.builder([3]), self.PARAMS, info), dict(slip_m=0.))

    def test_parameters(self):
        omnireset.check_held_carry(self.PARAMS)
        for bad in (dict(xyz_m=[[0., 0., 0.]]), dict(xyz_m=[[.1, 0., 0.], [0., 0., 0.]]), dict(yaw_deg=[10., -10.]),
                    dict(tilt_deg=[-1., 5.]), dict(stride_s=0.), dict(trajectories=[]), dict(hold_steps=5)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                omnireset.check_held_carry(dict(self.PARAMS, **bad))


class BoardPinTests(unittest.TestCase):
    """Trajectory rows under a board offset spec: held or robot-touched rows keep the nominal board (offset 0); a free
    row is moved to a drawn offset with the bodies the board carries and records it, or keeps the nominal board when
    that state penetrates (trajectory_rows.board_offset). A row without a record (older sets) gets the RL draw."""

    def builder(self, touches):
        from ars.app.learning.init_state.reset_sets import Builder
        b = SimpleNamespace(board=SimpleNamespace(entries=[{}], moved={3}), robot_touches=Mock(return_value=touches))
        return lambda held: Builder.board_pin(b, held)

    def test_held_or_touched_rows_get_offset_zero(self):
        self.assertEqual(self.builder(False)([5]), dict(fixed_body_offset=[[0., 0., 0.]]))
        self.assertEqual(self.builder(True)([]), dict(fixed_body_offset=[[0., 0., 0.]]))

    def test_free_rows_are_left_to_board_offset(self):
        self.assertEqual(self.builder(False)([]), {})
        from ars.app.learning.init_state.reset_sets import Builder
        self.assertEqual(Builder.board_pin(SimpleNamespace(board=None), [5]), {})

    def free_row(self, penetration):
        """A fake builder: body 1 (free joint coordinates q[0:7], velocities qd[0:6]) rides on the board; `penetration`
        is the depth the moved state reports. Returns (builder, q, qd)."""
        import numpy as np
        from scipy.spatial.transform import Rotation
        from ars.app.learning.init_state.omnireset import planar_transform
        from ars.app.learning.init_state.reset_sets import Builder
        offset = [[.01, -.02, math.pi / 2]]
        board = SimpleNamespace(entries=[dict(carry=['part'])], offsets=[[0., 0., 0.]], draw=Mock(return_value=offset))
        board.apply = lambda offsets: setattr(board, 'offsets', [list(o) for o in offsets])
        board.nominal_pose = lambda: board.apply([[0., 0., 0.]])
        board.transform = lambda entry=0: planar_transform([0., 0.], board.offsets[entry])
        b = SimpleNamespace(board=board, labels=['robot/arm', 'part/part/worldbody/part'], free={1: None},
                            board_pin=Mock(return_value={}), write=Mock(), penetration=Mock(return_value=penetration),
                            body_q=lambda: np.array([[0.] * 6 + [1.], [.1, 0., .05, 0., 0., 0., 1.]]),
                            e=SimpleNamespace(root_bodies=lambda: {'part': (1, 'free', 0, 0, True)}))
        b.place = lambda q, body, position, rotation: q.__setitem__(slice(0, 7), [*position, *rotation.as_quat()])
        return b, np.array([.1, 0., .05, 0., 0., 0., 1.]), np.array([1., 0., 0., 0., 2., 0.]), Rotation

    def test_free_row_moves_with_the_drawn_board_and_records_it(self):
        import numpy as np
        from ars.app.learning.init_state.trajectory_rows import board_offset
        b, q, qd, Rotation = self.free_row(penetration=0.)
        self.assertEqual(board_offset(b, q, None, qd, [], rng=None), dict(fixed_body_offset=[[.01, -.02, math.pi / 2]]))
        np.testing.assert_allclose(q[:3], [.01, .08, .05], atol=1e-12)            # Rz(90 deg) (0.1, 0, z) + (dx, dy)
        np.testing.assert_allclose(q[3:], Rotation.from_euler('z', math.pi / 2).as_quat(), atol=1e-12)
        np.testing.assert_allclose(qd, [0., 1., 0., -2., 0., 0.], atol=1e-12)      # both velocity halves turn with it
        b.write.assert_called_once()

    def test_free_row_that_penetrates_at_the_draw_keeps_the_nominal_board(self):
        import numpy as np
        from ars.app.learning.init_state.trajectory_rows import board_offset
        b, q, qd, _ = self.free_row(penetration=.002)
        self.assertEqual(board_offset(b, q, None, qd, [], rng=None), dict(fixed_body_offset=[[0., 0., 0.]]))
        np.testing.assert_allclose(q, [.1, 0., .05, 0., 0., 0., 1.])
        np.testing.assert_allclose(qd, [1., 0., 0., 0., 2., 0.])
        self.assertEqual(b.board.offsets, [[0., 0., 0.]])
        self.assertEqual(b.write.call_count, 2)                                    # the moved state, then the row again

    def test_pinned_row_draws_nothing(self):
        from ars.app.learning.init_state.trajectory_rows import board_offset
        b, q, qd, _ = self.free_row(penetration=0.)
        b.board_pin = Mock(return_value=dict(fixed_body_offset=[[0., 0., 0.]]))
        self.assertEqual(board_offset(b, q, None, qd, [5], rng=None), dict(fixed_body_offset=[[0., 0., 0.]]))
        b.board.draw.assert_not_called()
        b.write.assert_not_called()

    def test_rl_reset_uses_the_recorded_offset_and_draws_only_without_one(self):
        import torch
        from ars.app.learning.init_state.root_pose import FixedBodyPose
        pose = FixedBodyPose.__new__(FixedBodyPose)
        pose.has_recorded = torch.tensor([True, False])
        pose.recorded = torch.zeros((2, 1, 3))
        draw = torch.tensor([[[.01, -.02, .05]], [[.01, -.02, .05]]])
        offset, carry = pose._pick(draw, torch.tensor([0, 1]), None)
        torch.testing.assert_close(offset[0], torch.zeros(1, 3))      # pinned row: nominal board, nothing carried
        torch.testing.assert_close(carry[0], torch.zeros(1, 3))
        torch.testing.assert_close(offset[1], draw[1])                # free row: the draw, carried
        torch.testing.assert_close(carry[1], draw[1])


if __name__ == '__main__':
    unittest.main()
