"""Recorded setpoint ramps of dynamic reset rows: init_state.control_state (arrays), JointSetpoints.resume_where and
RLEnv._resume_ramps (the reset continues the recorded ramp)."""
import types
import unittest
from unittest import mock

import numpy as np
import torch

CHANNELS = ['joint1', 'joint2', 'gripper']


def sample(t, k):
    state = dict(joint_target_channels=CHANNELS,
                 control_state={f: [float(10 * i + k) for i in range(3)] for f in ('start', 'goal', 'step', 'steps', 'q', 'v')})
    return dict(t_s=t, state=state)


class ControlStateColumnsTest(unittest.TestCase):
    def setUp(self):
        self.samples = [sample(.1 * k, k) for k in range(4)]
        self.index = [dict(state='rest', provenance={}),
                      dict(state='dynamic', provenance=dict(trajectory_sha256='abc', sample=2, t_s=.2)),
                      dict(state='dynamic', provenance=dict(trajectory_sha256='other', sample=1, t_s=.1))]

    def columns(self, index):
        from ars.app.learning.init_state import control_state
        with mock.patch('ars.app.learning.init_state.trajectories.load', return_value=(self.samples, 'abc')):
            return control_state.columns(index, ['trajectory.json'])

    def test_rows_from_recorded_samples_get_their_ramp_others_nan(self):
        state, names = self.columns(self.index)
        self.assertEqual(names, CHANNELS)
        self.assertEqual(state.shape, (3, 3, 6))
        self.assertTrue(np.isnan(state[0]).all() and np.isnan(state[2]).all())
        np.testing.assert_array_equal(state[1, :, 1], [2., 12., 22.])   # goal of sample 2 per channel

    def test_provenance_time_must_match_the_sample(self):
        index = [dict(state='dynamic', provenance=dict(trajectory_sha256='abc', sample=2, t_s=.3))]
        with self.assertRaises(ValueError):
            self.columns(index)

    def test_no_recorded_rows_gives_none(self):
        self.assertEqual(self.columns(self.index[:1]), (None, None))

    def test_trajectory_paths_of_a_spec(self):
        from ars.app.learning.init_state.control_state import trajectory_paths
        spec = dict(families=dict(trajectory=dict(trajectories=['a', 'b']), reach_anywhere={}, held_carry=dict(trajectories=['a'])))
        self.assertEqual(trajectory_paths(spec), ['a', 'b'])


class ResumeWhereTest(unittest.TestCase):
    def test_resumed_entries_continue_the_ramp_others_hold(self):
        import warp as wp
        from ars.world.physics.control.setpoints import JointSetpoints
        wp.init()
        ctrl = wp.array(np.zeros(4, np.float32), dtype=float, device='cpu')
        sp = JointSetpoints(ctrl, np.arange(4).reshape(2, 2), np.full(2, 10.), np.zeros(2), np.full(2, -1.), np.full(2, 1.), .01)
        mask = torch.tensor([[True, True], [False, False]])
        full = lambda v: torch.full((2, 2), v)
        sp.resume_where(mask, full(0.), full(2.), full(0).int(), full(10).int(), full(0.))
        torch.testing.assert_close(sp.target, torch.tensor([[1., 1.], [0., 0.]]))   # goal clipped to the range
        torch.testing.assert_close(sp.setpoint, torch.zeros(2, 2))                  # q (and ctrl) unchanged
        sp.before_substep()
        q = sp.setpoint
        self.assertTrue(bool((q[0] > 0).all()) and bool((q[1] == 0).all()))


class ResumeRampsTest(unittest.TestCase):
    def test_dynamic_rows_with_a_ramp_resume_shifted_to_the_restored_setpoint(self):
        from ars.app.learning.tasks.goal.env import RLEnv
        W, C = 3, 3
        calls = []
        setpoints = types.SimpleNamespace(channels=C, setpoint=torch.full((W, C), .5),
                                          resume_where=lambda *a: calls.append(a))
        nan = torch.full((2, 6), float('nan'))
        ramp = torch.tensor([[0., 1., 2., 10., .25, 3.]] * 2)                     # start goal step steps q v
        state = torch.stack((nan, ramp, ramp))                                    # rows x 2 channels x 6
        env = types.SimpleNamespace(control=(state, torch.tensor([0, 2])), num_envs=W, device='cpu', setpoints=setpoints,
                                    reset_set=types.SimpleNamespace(dynamic=torch.tensor([True, True, False])))
        resumed = RLEnv._resume_ramps(env, torch.tensor([True, True, False]), torch.tensor([0, 1, 2]))
        self.assertEqual(resumed.tolist(), [False, True, False])   # row 0 has no ramp, world 2 is not reset
        entries, start, goal, step, steps, v = calls[0]
        self.assertEqual(entries.tolist(), [[False] * 3, [True, False, True], [False] * 3])
        torch.testing.assert_close(goal[1], torch.tensor([1.25, 0., 1.25]))     # + (setpoint .5 - recorded q .25)
        torch.testing.assert_close(start[1], torch.tensor([.25, 0., .25]))
        self.assertEqual(step.dtype, torch.int32)
        self.assertEqual(steps[1].tolist(), [10, 0, 10])
        torch.testing.assert_close(v[1], torch.tensor([3., 0., 3.]))
        self.assertIsNone(RLEnv._resume_ramps(types.SimpleNamespace(control=None), None, None))


if __name__ == '__main__':
    unittest.main()
