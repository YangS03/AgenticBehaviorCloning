"""ars.app.learning.tasks.goal.raw_backend: the reset write, overflow read, health dict and capacity report shared by the
raw MuJoCo-Warp task backends (yam-screw, cable-tie). CPU, torch only."""
import unittest

import torch

from ars.app.learning.tasks.goal.raw_backend import raw_capacity, raw_health, take_overflow, write_selected
from ars.base.contracts.physics.seam import FAULT_NONFINITE, FAULT_OVERFLOW

HEALTH_KEYS = {'faults', 'overflow_bits', 'nonfinite', 'max_contact_depth', 'robot_contact', 'contact_count',
               'solver_iterations', 'solver_iterations_cap'}   # Backend.health (base.contracts.learning.backend)


class WriteSelected(unittest.TestCase):
    def setUp(self):
        self.dst = torch.arange(4 * 6, dtype=torch.float32).view(4, 6)
        self.before = self.dst.clone()

    def test_indexed_rows_go_to_their_worlds_in_order(self):
        rows = torch.full((2, 2, 3), 7., dtype=torch.float64)
        rows[1] = 9.
        write_selected(self.dst, rows, worlds=torch.tensor([3, 1]))
        self.assertTrue(torch.equal(self.dst[3], torch.full((6,), 7.)))
        self.assertTrue(torch.equal(self.dst[1], torch.full((6,), 9.)))
        self.assertTrue(torch.equal(self.dst[[0, 2]], self.before[[0, 2]]))
        self.assertEqual(self.dst.dtype, torch.float32)

    def test_masked_rows_keep_the_other_worlds_bitwise(self):
        rows = -torch.ones(4, 6, dtype=torch.float64)
        rows[0] = float('nan')                     # an unmasked world's row is never read into dst
        mask = torch.tensor([False, True, False, True])
        write_selected(self.dst, rows, mask=mask)
        self.assertTrue(torch.equal(self.dst[mask], -torch.ones(2, 6)))
        self.assertTrue(torch.equal(self.dst[~mask], self.before[~mask]))

    def test_index_wins_when_both_are_given_and_masks_cast(self):
        flags = torch.zeros(3, 2, dtype=torch.bool)
        write_selected(flags, torch.tensor([[.9, .1]]) > .5, worlds=torch.tensor([2]), mask=torch.ones(3, dtype=torch.bool))
        self.assertEqual(flags.tolist(), [[False, False], [False, False], [True, False]])

    def test_one_value_per_world_and_empty_columns(self):
        time = torch.zeros(3, dtype=torch.float32)
        write_selected(time, torch.tensor([[1.5], [2.5]], dtype=torch.float64)[:, 0], worlds=torch.tensor([0, 2]))
        self.assertEqual(time.tolist(), [1.5, 0., 2.5])
        empty = torch.zeros(3, 0)
        write_selected(empty, torch.zeros(3, 0), mask=torch.tensor([True, False, True]))
        write_selected(empty, torch.zeros(1, 0), worlds=torch.tensor([1]))
        self.assertEqual(tuple(empty.shape), (3, 0))


class Health(unittest.TestCase):
    def test_take_overflow_reports_once_and_clears(self):
        raw = torch.tensor([0, 1 | 8, 16], dtype=torch.int32)
        self.assertEqual(take_overflow(raw, 1 | 16).tolist(), [0, 1, 16])
        self.assertEqual(raw.tolist(), [0, 0, 0])
        self.assertEqual(take_overflow(raw, 1 | 16).tolist(), [0, 0, 0])

    def test_raw_health_channels(self):
        W = 3
        h = raw_health(torch.tensor([0, 4, 0], dtype=torch.int32), nonfinite=torch.tensor([False, True, True]),
                       depth=torch.tensor([0., .001, .002]), robot_contact=torch.tensor([0, 1, 0], dtype=torch.int32),
                       count=torch.tensor([1, 2, 3], dtype=torch.int32), iterations=torch.tensor([5, 50, 7], dtype=torch.int32),
                       cap=torch.full((W,), 50, dtype=torch.int32))
        self.assertEqual(set(h), HEALTH_KEYS)
        self.assertEqual(h['faults'].tolist(), [0, FAULT_OVERFLOW | FAULT_NONFINITE, FAULT_NONFINITE])
        self.assertEqual(h['faults'].dtype, torch.int32)
        self.assertEqual(h['overflow_bits'].dtype, torch.int32)
        self.assertEqual(h['nonfinite'].tolist(), [0., 1., 1.])
        self.assertEqual(h['robot_contact'].dtype, torch.float32)

    def test_backend_without_its_own_finite_check_passes_its_zero_channels_through(self):
        zeros = torch.zeros(2)
        bits = torch.tensor([2, 0], dtype=torch.int32)
        h = raw_health(bits, nonfinite=zeros, depth=zeros, robot_contact=zeros, count=bits, iterations=bits, cap=bits)
        self.assertEqual(h['faults'].tolist(), [FAULT_OVERFLOW, 0])
        self.assertIs(h['nonfinite'], zeros)
        self.assertIs(h['robot_contact'], zeros)

    def test_raw_capacity(self):
        rows = torch.tensor([10, 20], dtype=torch.int32)
        c = raw_capacity(rows, njmax=1024, naconmax=769, worlds=2)
        self.assertIs(c['rows'], rows)
        self.assertEqual({k: v for k, v in c.items() if k != 'rows'},
                         dict(njmax=1024, nconmax=384, njmax_bound=None, nconmax_bound=None))


if __name__ == '__main__':
    unittest.main()
