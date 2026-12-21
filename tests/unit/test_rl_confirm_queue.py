"""tasks.goal.confirm_queue (rl-unify S3): the confirm check picks candidates fairly. The cable-tie reference took the
first twin_n candidate indices, so high-index worlds waited and timed out unchecked; the queue takes ending ones first,
then the least recently tested, then the oldest, and a tested world goes to the back. CPU."""
import unittest

import torch

from ars.app.learning.tasks.goal.confirm_queue import ConfirmQueue


def simulate(pick, worlds, slots, every, limits, passes, steps=60):
    """Every world becomes a candidate at step 0 and stays one until a passing test (success, episode ends) or its
    time limit; pick(queue, candidates, steps_left) chooses the worlds to test at each check. Returns
    (tested-before-the-end per world, success per world)."""
    queue = ConfirmQueue(worlds, slots, every, 'cpu')
    candidate = torch.ones(worlds, dtype=torch.bool)
    tested, success = torch.zeros(worlds, dtype=torch.bool), torch.zeros(worlds, dtype=torch.bool)
    for step in range(steps):
        queue.update(candidate, step)
        if step % every == 0 and bool(candidate.any()):
            idx = pick(queue, candidate, limits - step)
            queue.tested_at(idx, step)
            tested[idx] = True
            ok = passes(idx, step)
            success[idx[ok]] = True
            ended = torch.zeros(worlds, dtype=torch.bool)
            ended[idx[ok]] = True
            candidate &= ~ended
            queue.reset(ended)
        timed_out = candidate & (step + 1 >= limits)
        candidate &= ~timed_out
        queue.reset(timed_out)
    return tested, success


def fair(queue, candidate, left):
    return queue.pick(left)


def first_indices(queue, candidate, left):   # the reference: torch.nonzero(cand)[:twin_n]
    return torch.nonzero(candidate).squeeze(1)[:queue.slots]


class ConfirmQueueTest(unittest.TestCase):
    def test_ending_candidates_are_tested_before_they_time_out(self):
        # 12 candidates, 2 slots every 5 steps; worlds 10 and 11 end at step 7, the others at step 40 (enough slots)
        limits = torch.full((12,), 40)
        limits[10:] = 7
        always = lambda idx, step: torch.ones(len(idx), dtype=torch.bool)
        tested, success = simulate(fair, 12, 2, 5, limits, always)
        self.assertTrue(bool(success.all()), success)
        tested, success = simulate(first_indices, 12, 2, 5, limits, always)
        self.assertFalse(bool(success[10:].any()))       # the index-biased pick lets them time out unchecked

    def test_failed_tests_go_to_the_back(self):
        # worlds 0 and 1 never pass; the rest pass when tested. With first indices 0 and 1 take every slot.
        limits = torch.full((8,), 50)
        passes = lambda idx, step: idx >= 2
        tested, success = simulate(fair, 8, 2, 5, limits, passes)
        self.assertTrue(bool(tested.all()))
        self.assertTrue(bool(success[2:].all()))
        tested, success = simulate(first_indices, 8, 2, 5, limits, passes)
        self.assertFalse(bool(tested[2:].any()))

    def test_oldest_first_then_index_free(self):
        q = ConfirmQueue(6, 2, 5, 'cpu')
        c = torch.zeros(6, dtype=torch.bool)
        for step, world in ((0, 5), (1, 4), (2, 0), (3, 3)):
            c[world] = True
            q.update(c, step)
        left = torch.full((6,), 100)
        self.assertEqual(q.pick(left).tolist(), [5, 4])
        q.tested_at(torch.tensor([5, 4]), 4)
        self.assertEqual(q.pick(left).tolist(), [0, 3])
        left[3] = 2                                          # world 3 ends before the next check: it goes first
        self.assertEqual(q.pick(left).tolist(), [3, 0])

    def test_leaving_and_reset_clear_a_world(self):
        q = ConfirmQueue(4, 4, 5, 'cpu')
        c = torch.tensor([True, True, True, False])
        q.update(c, 0)
        q.tested_at(torch.tensor([0]), 0)
        q.update(torch.tensor([False, True, True, False]), 1)       # world 0 is no longer a candidate
        q.reset(torch.tensor([False, False, True, False]))          # world 2's episode restarted
        self.assertEqual(q.pick(torch.full((4,), 100)).tolist(), [1])
        q.update(torch.tensor([True, True, False, False]), 2)       # world 0 again: a new, untested candidate
        self.assertEqual(q.pick(torch.full((4,), 100)).tolist(), [1, 0])
        self.assertEqual(len(ConfirmQueue(3, 1, 1, 'cpu').pick(torch.zeros(3))), 0)


if __name__ == '__main__':
    unittest.main()
