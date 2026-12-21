"""The projected contact repair adds its sums in a fixed order: the same bits as the plain per-row loops."""
import os
import unittest

import numpy as np
import warp as wp

from ars.world.physics.backends.fba.contact import compliant
from ars.world.physics.backends.fba.kernels.core import gather_jt_lambda_kernel, gather_jt_lambda_slots_kernel

DEVICE = os.environ.get('ARS_FBA_TEST_DEVICE', 'cpu')


def csr(owner, size):
    order = np.argsort(owner, kind='stable')
    order = order[owner[order] >= 0]
    counts = np.bincount(owner[order], minlength=size)
    return np.r_[0, np.cumsum(counts)].astype(np.int32), order.astype(np.int32)


class LineSearch(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def array(self, value, dtype):
        return wp.array(value, dtype=dtype, device=DEVICE)

    def test_gather_matches_the_per_particle_kernels(self):
        particles, rows, slots = 40, 900, 3
        # Particle 3 owns hundreds of rows, others a few; the rest of the particles touch no row.
        owner = np.where(self.rng.random(rows) < .5, 3, self.rng.integers(0, 30, rows))
        extra = self.rng.integers(-1, 30, (rows, slots))
        extra[:, 0] = owner
        offsets, entries = csr(owner, particles)
        slot_owner = extra.copy()
        slot_owner[:, 0] = -1
        slot_offsets, slot_entries = csr(slot_owner.ravel(), particles)
        rank = np.full(particles, -1, dtype=np.int32)
        used = self.rng.permutation(30)
        rank[used] = np.arange(30)
        rank_d, offsets_d, entries_d = (self.array(a, int) for a in (rank, offsets, entries))
        direction = self.array(self.rng.normal(size=(rows, 3)), wp.vec3)
        alpha = self.array(self.rng.random(rows), float)
        slot_alpha = self.array(self.rng.random((rows, slots)), float)
        force = self.array(self.rng.normal(size=rows) * 10. ** self.rng.integers(-6, 6, rows), wp.float64)
        slot_offsets_d, slot_entries_d = self.array(slot_offsets, int), self.array(slot_entries, int)
        for shared in (False, True):
            with self.subTest(shared_rows=shared):
                full = wp.empty(particles, dtype=wp.vec3d, device=DEVICE)
                wp.launch(gather_jt_lambda_kernel, particles, [offsets_d, entries_d, direction, alpha, force], [full], device=DEVICE)
                if shared:
                    wp.launch(gather_jt_lambda_slots_kernel, particles,
                              [slot_offsets_d, slot_entries_d, direction, slot_alpha, force], [full], device=DEVICE)
                packed = wp.empty((30, 3), dtype=wp.float64, device=DEVICE)
                entries = wp.empty((rows * (slots if shared else 1), 4), dtype=wp.float64, device=DEVICE)
                offsets_s, entries_s, alpha_s = [slot_offsets_d, slot_entries_d, slot_alpha] if shared else [None] * 3
                wp.launch(compliant._weigh_entries, entries.shape[0],
                          [entries_d, direction, alpha, offsets_s, entries_s, alpha_s, force, entries], device=DEVICE)
                wp.launch(compliant._gather_force, (particles, 3), [rank_d, offsets_d, offsets_s, rows, entries, packed],
                          device=DEVICE)
                np.testing.assert_array_equal(packed.numpy()[rank[used]], full.numpy()[used])

    def test_terms_add_in_lane_order(self):
        contacts = 1003
        terms = self.rng.random((contacts, 4)) * 10. ** self.rng.integers(-9, 9, (contacts, 1))
        width = 32 if wp.get_device(DEVICE).is_cuda else 1
        lanes = np.zeros((width, 3))
        for start in range(0, contacts, width):
            block = terms[start:start + width, :3]
            lanes[:len(block)] += block
        while len(lanes) > 1:
            lanes = lanes[:len(lanes) // 2] + lanes[len(lanes) // 2:]
        stats = wp.zeros(4, dtype=wp.float64, device=DEVICE)
        for _ in range(3):
            wp.launch(compliant._sum_terms, (4, width), [self.array(terms, wp.float64), stats], block_dim=width, device=DEVICE)
            np.testing.assert_array_equal(stats.numpy(), [*lanes[0], terms[:, 3].max()])

    def test_step_choice(self):
        state, active = self.array([1e-3, 4., 0., 0., 0.], wp.float64), self.array([1], int)
        wp.launch(compliant._choose_step, 1, [self.array([2., 1., 1., .5], wp.float64), state, active], device=DEVICE)
        np.testing.assert_allclose(state.numpy(), [2e-3, 5., 5. / 8., .5, 1.], rtol=1e-15)
        self.assertEqual(active.numpy()[0], 1)
        # A step beyond the local Lipschitz bound shrinks and is not accepted.
        wp.launch(compliant._choose_step, 1, [self.array([1e-3, 1., 1., .1], wp.float64), state, active], device=DEVICE)
        np.testing.assert_allclose(state.numpy(), [9e-4, 5., -1., .5, 2.], rtol=1e-15)


if __name__ == '__main__':
    unittest.main()
