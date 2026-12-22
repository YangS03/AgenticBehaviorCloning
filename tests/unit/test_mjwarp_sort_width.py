"""Deterministic MuJoCo-Warp sorts: wide counting blocks for small batches, the same order for every width."""
import unittest

import numpy as np


class SortWidth(unittest.TestCase):
    def setUp(self):
        from mujoco_warp._src import sort
        from ars.world.physics.backends.mujoco import mjwarp_sort_width
        self.sort, self.patch = sort, mjwarp_sort_width
        original = sort._rank_width
        self.addCleanup(setattr, sort, '_rank_width', original)

    def test_width_follows_the_batch(self):
        width = self.patch.rank_width
        self.assertEqual(width(1, 3712), 1024)
        self.assertEqual(width(1, 200), 256)
        self.assertEqual(width(16, 4096), 128)
        for worlds, capacity in ((4096, 128), (1, 4096 * 32)):  # training batches keep the upstream width
            self.assertEqual(width(worlds, capacity), 16)

    def test_order_does_not_depend_on_the_width(self):
        import warp as wp
        self.patch.install()
        self.assertIs(self.sort._rank_width, self.patch.rank_width)
        self.patch.install()  # idempotent
        capacity, rng = 1500, np.random.default_rng(0)
        used = [0, 1, 700, capacity]
        inverse_keys = rng.integers(0, 90, (len(used), capacity)).astype(np.int32)  # many equal keys
        keys = self.sort._BlockKeys()
        keys.adr = wp.array(np.tile(np.arange(capacity, dtype=np.int32), (len(used), 1)), dtype=int, device='cpu')
        keys.inverse = wp.array(inverse_keys, dtype=int, device='cpu')
        with wp.ScopedDevice('cpu'):
            count = wp.array(used, dtype=int)
            for width in (64, 1024):
                self.sort._rank_width = lambda worlds, size, width=width: width
                order = self.sort.permutation(count, capacity, keys, self.sort._block_less).numpy()
                for world, n in enumerate(used):
                    with self.subTest(width=width, used=n):
                        expected = np.argsort(inverse_keys[world, :n], kind='stable')
                        np.testing.assert_array_equal(order[world, :n], expected)
                        np.testing.assert_array_equal(order[world, n:], np.arange(n, capacity))


if __name__ == '__main__':
    unittest.main()
