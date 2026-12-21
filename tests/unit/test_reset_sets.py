"""Reset-set builder pieces that need no physics: thresholds, content address of the states, Goal unwrapping."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import reset_sets as resets
from ars.base.contracts.robots import acceptance
from ars.base.tasks.definition import Goal

ROOT = Path(__file__).resolve().parents[2]


class ResetSetPieces(unittest.TestCase):
    def test_near_goal_rejects_satisfied_candidate(self):
        builder = resets.Builder.__new__(resets.Builder)
        leaf = Goal('body_axis', subject='cube', index=0, lower=-.025, upper=.025)
        builder.task = SimpleNamespace(goal=Goal('hold_for', (leaf,), seconds=.5))
        snapshot = dict(body_names=['cube'], body_q=[[0., 0., 0., 0., 0., 0., 1.]])
        with self.assertRaisesRegex(resets.Rejected, '^goal_satisfied$'):
            builder.goal_verdict('near_goal', snapshot, resets.DEFAULTS['near_goal'])
        snapshot['body_q'][0][0] = .03
        self.assertFalse(builder.goal_verdict('near_goal', snapshot, resets.DEFAULTS['near_goal']).success)
        snapshot['body_q'][0][0] = .5
        with self.assertRaisesRegex(resets.Rejected, '^goal_far$'):
            builder.goal_verdict('near_goal', snapshot, resets.DEFAULTS['near_goal'])

    def support_builder(self):
        builder = resets.Builder.__new__(resets.Builder)
        builder.objects, builder.robot_bodies = [0], {2, 3}
        builder.max_object_tilt_deg = resets.MAX_OBJECT_TILT_DEG
        builder.source_poses = np.array([[0., 0., 1., 0., 0., 0., 1.]])
        builder.overlaps = Mock(return_value=[])
        builder.goal_bodies = {0, 1}
        builder.allowed_supports = {0: {1}}
        builder.labels = ['cube', 'cabinet/shelf', 'finger_left', 'finger_right']
        builder.held = Mock(return_value=[])     # nothing follows a lift of the TCP (Builder.held runs physics)
        return builder

    def contact(self, other=1, point=(0., 0., 0.), normal=(0., 0., 1.)):
        return dict(shapes=[dict(body_index=other, shape_index=other), dict(body_index=0, shape_index=0)],
                    point_world_m=point, normal_world=normal, force_world_N=[0., 0., 1.],
                    force_normal_N=1., constraint_active=True)

    def test_articulated_support(self):
        builder = self.support_builder()
        poses = np.array([[0., 0., .05, 0., 0., 0., 1.]])
        self.assertEqual(builder.plausible(poses, [self.contact()])['clearance_m'], 0.)

    def test_no_support_is_a_rejection(self):
        builder = self.support_builder()
        builder.columns = Mock(return_value=dict(body_q=builder.source_poses.ravel(), joint_q=[], ctrl=[]))
        builder.write, builder.e = Mock(), Mock()
        builder.contacts = Mock(return_value=[])
        builder.source(np.zeros(1))
        with self.assertRaisesRegex(resets.Rejected, '^unsupported$'):
            builder.plausible(builder.source_poses, [])

    def test_lower_goal_support(self):
        builder = self.support_builder()
        poses = np.array([[0., 0., -.58, 0., 0., 0., 1.]])
        builder.task = SimpleNamespace(goal=Goal('body_axis', subject='cube', index=2, lower=-.7, upper=-.6))
        builder.plausible(poses, [self.contact(point=(0., 0., -.55))])
        snapshot = dict(body_names=['cube'], body_q=poses.tolist())
        self.assertFalse(builder.goal_verdict('near_goal', snapshot, resets.DEFAULTS['near_goal']).success)

    def test_satisfied_replay_is_rejected(self):
        builder = self.support_builder()
        builder.task = SimpleNamespace(goal=Goal('body_axis', subject='cube', index=2, lower=0., upper=.1))
        snapshot = dict(body_names=['cube'], body_q=[[0., 0., .05, 0., 0., 0., 1.]])
        for family in resets.FAMILIES:
            with self.subTest(family=family), self.assertRaisesRegex(resets.Rejected, '^goal_satisfied$'):
                builder.goal_verdict(family, snapshot, resets.DEFAULTS[family])

    def test_held_over_goal(self):
        builder = self.support_builder()
        builder.task = SimpleNamespace(goal=Goal('all', tuple(
            Goal('object_link_axis', subject='cube', frame='cabinet/shelf', index=i, lower=-.02, upper=.02)
            for i in range(3))))
        poses = np.array([[0., 0., 1., 0., 0., 0., 1.], [.4, .2, .3, 0., 0., 0., 1.]])
        builder.body_q = Mock(return_value=poses)
        params = resets.DEFAULTS['held_over_goal']
        poses[0, :3] = builder.over_goal_target(0, np.random.default_rng(3), params)
        builder.held = Mock(return_value=[0])
        height = builder.held_over_goal(0, params, poses)['above_goal_m']
        self.assertGreaterEqual(height, params['above_goal_m'][0])
        self.assertLessEqual(height, params['above_goal_m'][1])
        snapshot = dict(body_names=builder.labels[:2], body_q=poses.tolist())
        self.assertFalse(builder.goal_verdict('held_over_goal', snapshot, params).success)
        with self.assertRaisesRegex(resets.Rejected, '^dropped$'):
            builder.held.return_value = []
            builder.held_over_goal(0, params, poses)

    def test_plausibility_rejects_tilt_and_support_penetration(self):
        builder = self.support_builder()
        for reason, z, rotation in [('tilt', .05, Rotation.from_euler('x', 45, degrees=True)),
                                     ('below_support', -.1, Rotation.identity())]:
            builder.overlaps.return_value = [dict(depth_mm=2., shape_indices=[0, 1], collision_enabled=True)]
            with self.subTest(reason=reason), self.assertRaisesRegex(resets.Rejected, '^' + reason + '$'):
                builder.plausible(np.array([[0., 0., z, *rotation.as_quat()]]), [self.contact()])

    def test_support_does_not_depend_on_body_origin(self):
        builder = self.support_builder()
        for origin in (0., .06):
            poses = np.array([[0., 0., origin, 0., 0., 0., 1.]])
            self.assertEqual(builder.plausible(poses, [self.contact(point=(0., 0., .06))])['clearance_m'], 0.)

    def test_unintended_lower_support_is_rejected(self):
        builder = self.support_builder()
        builder.columns = Mock(return_value=dict(body_q=builder.source_poses.ravel(), joint_q=[], ctrl=[]))
        builder.write, builder.e = Mock(), Mock()
        builder.contacts = Mock(return_value=[self.contact(other=4)])
        builder.source(np.zeros(1))
        poses = np.array([[0., 0., -.5, 0., 0., 0., 1.]])
        builder.plausible(poses, [self.contact(other=4)])
        builder.plausible(poses, [self.contact(other=1)])
        with self.assertRaisesRegex(resets.Rejected, '^unsupported$'):
            builder.plausible(poses, [self.contact(other=5)])

    def test_thresholds_are_the_rubric_ones(self):
        rubric = json.loads((ROOT / 'src/ars/agent_workflows_verified/rubric/thresholds.json').read_text())
        self.assertEqual(resets.PENETRATION_M, rubric['PHY-01']['penetration_max_m'])
        self.assertEqual(acceptance.REST_M, rubric['PHY-02']['displacement_max_m'])
        self.assertEqual(acceptance.REST_DEG, rubric['PHY-02']['rotation_max_deg'])

    def test_states_file_bytes_depend_only_on_the_arrays(self):
        arrays = {'body_q': np.arange(14, dtype=np.float32).reshape(2, 7), 'ctrl': np.zeros((2, 0), np.float32)}
        with tempfile.TemporaryDirectory() as tmp:
            first = resets.write_npz(Path(tmp) / 'a.npz', arrays)
            second = resets.write_npz(Path(tmp) / 'b.npz', arrays)
            self.assertEqual(first, second)
            self.assertEqual(first, hashlib.sha256((Path(tmp) / 'a.npz').read_bytes()).hexdigest())
            with np.load(Path(tmp) / 'a.npz') as loaded:
                np.testing.assert_array_equal(loaded['body_q'], arrays['body_q'])
                self.assertEqual(loaded['ctrl'].shape, (2, 0))

    def test_instant_goal_drops_time_wrappers(self):
        leaf = Goal('body_axis', subject='cube', index=2, lower=.1, upper=1.)
        goal = Goal('hold_for', (Goal('all', (Goal('once', (leaf,)), leaf)),), seconds=.5)
        self.assertEqual(resets.instant(goal), Goal('all', (leaf, leaf)))
        self.assertEqual(resets.leaves(goal), [leaf, leaf])

    def test_trajectory_params_follow_the_row_state(self):
        dynamic = resets.family_params('trajectory', {})
        self.assertEqual(dynamic['state'], 'dynamic')   # the default: expert dynamics, no settle
        states = resets.trajectory_rows.TRAJECTORY_STATES
        self.assertEqual({k: dynamic[k] for k in states['dynamic']}, states['dynamic'])
        self.assertEqual((dynamic['joint_rad'], dynamic['object_xy_m'], dynamic['object_yaw_deg']), (.005, .001, 2.5))
        self.assertNotIn('relax_steps', dynamic)
        rest = resets.family_params('trajectory', dict(state='rest', joint_rad=.01, penetration_check='after_relax'))
        self.assertEqual((rest['relax_steps'], rest['joint_rad'], rest['object_yaw_deg']), (100, .01, 15.))
        for request, message in ((dict(relax_steps=5), 'unknown parameters'), (dict(state='settled'), 'trajectory.state'),
                                 (dict(penetration_check='after_relax'), 'unknown parameters'),
                                 (dict(state='rest', check_steps=1), 'unknown parameters'),
                                 (dict(state='rest', penetration_check='never'), 'penetration_check')):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, message):
                resets.family_params('trajectory', request)
        self.assertEqual(resets.family_params('grasp', {}), resets.DEFAULTS['grasp'])   # settle families unchanged


if __name__ == '__main__':
    unittest.main()
