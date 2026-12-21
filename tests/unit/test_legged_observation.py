"""The legged drive's observation stack (drives/legged.py `_Stack`): term picking, scales, history layouts, priming."""
import unittest

import numpy as np
import torch
import warp as wp

from ars.world.robots.drives.legged import _Stack


class ObservationStackTests(unittest.TestCase):
    START = {'a': np.array([0, 1]), 'b': np.array([4])}
    SIZE = {'a': 2, 'b': 1}

    def stack(self, **spec):
        return _Stack(dict(observation=['a', 'b'], **spec), self.START, self.SIZE, wp.get_device('cpu'))

    def test_first_frame_fills_the_history_then_frames_roll_oldest_first(self):
        stack = self.stack(observation_scale={'b': 10.}, observation_history=3, observation_history_layout='frame')
        first = stack.push(torch.tensor([1., 2., 0., 0., 3.]), torch.zeros(1))
        np.testing.assert_allclose(first[0], [1, 2, 30] * 3)
        rolled = stack.push(torch.tensor([4., 5., 0., 0., 6.]), torch.ones(1))
        np.testing.assert_allclose(rolled[0], [1, 2, 30, 1, 2, 30, 4, 5, 60])

    def test_term_layout_groups_each_term_over_the_history(self):
        stack = self.stack(observation_history=2)
        stack.push(torch.tensor([1., 2., 0., 0., 3.]), torch.zeros(1))
        observed = stack.push(torch.tensor([4., 5., 0., 0., 6.]), torch.ones(1))
        np.testing.assert_allclose(observed[0], [1, 2, 4, 5, 3, 6])


if __name__ == '__main__':
    unittest.main()
