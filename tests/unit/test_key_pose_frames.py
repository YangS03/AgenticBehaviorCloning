"""Key-pose rows (world.robots.ik.key_poses) resolve the pose frame the way the plan names it: a scene object or a body."""
import unittest

import numpy as np

from ars.world.robots.ik.key_poses import key_pose_rows, matrices


class FakeRobot:
    """A RecordedRobot stand-in: recorded world TCP per sample, IK echoes the sample it was asked at."""

    def __init__(self, world_tcp):
        self.world_tcp = matrices(world_tcp)
        self.solved = []

    def solve(self, index, world_target):
        self.solved.append((index, world_target))
        return dict(within_tolerance=True)


class KeyPoseFrameTest(unittest.TestCase):
    labels = ['arm/base', 'upper_insole/upper_insole', 'upper_insole/seg1', 'box/box']

    def samples(self):
        # Two samples; the articulated insole root sits at x=1, its segment at x=2.
        body_q = [[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1], [2, 0, 0, 0, 0, 0, 1], [5, 0, 0, 0, 0, 0, 1]]
        return [dict(step=step, body_names=self.labels, body_q=body_q) for step in (10, 20)]

    def rows(self, frame, tcp):
        robot = FakeRobot(tcp)
        steps = [dict(id='place', key_poses=[dict(frame=frame, tcp_obj=[0.1, 0, 0, 0, 0, 0, 1])])]
        return key_pose_rows(self.samples(), steps, {'arm': {'default': robot}}, default_robot='arm'), robot

    def test_instance_name_is_its_root_body(self):
        # TSK-03: an articulated instance has no body labelled by the bare instance name.
        rows, robot = self.rows('upper_insole', [[5, 0, 0, 0, 0, 0, 1], [1.1, 0, 0, 0, 0, 0, 1]])
        self.assertEqual((rows[0]['frame'], rows[0]['match']['step']), ('upper_insole', 20))
        self.assertAlmostEqual(rows[0]['match']['position_error_m'], 0.0)
        np.testing.assert_allclose(robot.solved[0][1][:3, 3], [1.1, 0, 0])

    def test_body_label_and_instance_leaf(self):
        for frame in ('upper_insole/seg1', 'upper_insole/upper_insole'):
            x = 2.1 if frame.endswith('seg1') else 1.1
            rows, _ = self.rows(frame, [[x, 0, 0, 0, 0, 0, 1], [9, 0, 0, 0, 0, 0, 1]])
            self.assertEqual(rows[0]['match']['step'], 10, frame)
            self.assertAlmostEqual(rows[0]['match']['position_error_m'], 0.0)

    def test_unknown_frame_names_the_bodies(self):
        with self.assertRaisesRegex(ValueError, 'unknown body or entity: lower_insole'):
            self.rows('lower_insole', [[0, 0, 0, 0, 0, 0, 1]] * 2)


if __name__ == '__main__':
    unittest.main()
