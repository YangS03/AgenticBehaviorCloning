"""The cable tie's deferred success check (rl-unify S6): FlexTieBackend.candidates / confirm, the expert hold test on a
compact twin of the candidate worlds, 4 worlds on cuda:0 started from the last (released, 35 teeth) rows of nom0 and
nom1, twice. A released tie passes, a slipped one (the twin's pawl disabled) fails, both as in the lineage env
(tie-old-hold); confirm takes at most confirm_slots = twin_n worlds; ConfirmQueue over the backend tests every
candidate before testing one again; through RLEnv a confirmed candidate succeeds at the check step, confirm_slots
worlds per check.

Fixtures: the data store's cable-tie-expert-cs-v1/derived/rl-unify-parity-v1 (tie-resets-v4, tie-old-hold; their
meta.json). ARS_EXPERIMENT_DATA names the data store; skipped without it or without CUDA."""
import json
import unittest

if __package__:
    from .tie_support import OLD_HOLD, RESETS, cuda_device, forced_rows, row_index, tie_env
else:
    from tie_support import OLD_HOLD, RESETS, cuda_device, forced_rows, row_index, tie_env


@unittest.skipUnless(RESETS.exists() and OLD_HOLD.exists(), f'{RESETS} (ARS_EXPERIMENT_DATA) not on this host')
@unittest.skipUnless(cuda_device(), 'needs CUDA (MuJoCo-Warp)')
class TieHoldTwin(unittest.TestCase):
    def test_tie_hold_twin(self):
        import torch
        from ars.app.learning.tasks.goal.confirm_queue import ConfirmQueue
        from ars.app.learning.tasks.goal.env import ResetSet
        old = json.loads((OLD_HOLD / 'hold.json').read_text())
        rows = row_index(ResetSet(RESETS / 'reset_set.json', 'cpu'), json.loads((OLD_HOLD / 'meta.json').read_text())['rows']) * 2
        with forced_rows(rows):
            env = tie_env(rows, hold_worlds=2)
            try:
                b, dev = env.backend, env.device
                idx = lambda *w: torch.tensor(w, device=dev)
                self.assertEqual((b.confirm_slots, b.phys.twin_n, b.confirm_every), (2, 2, 20))
                self.assertEqual(b.candidates(b.view()).tolist(), old['candidate'] * 2)
                # released passes, slipped fails, as in the lineage env
                self.assertEqual(b.confirm(idx(0, 1)).tolist(), old['released'])
                with self.assertRaisesRegex(ValueError, 'hold test of 3 worlds on a twin of 2'):
                    b.confirm(idx(0, 1, 2))
                b.phys.twin_lock.enabled.zero_()             # no pawl in the twin: the 10 N pull drags the strap back
                self.assertEqual(b.confirm(idx(2, 3)).tolist(), old['slipped'])
                b.phys.twin_lock.enabled.fill_(1)
                # ConfirmQueue over the backend: every candidate is tested before one is tested again
                queue = ConfirmQueue(env.num_envs, b.confirm_slots, b.confirm_every, dev)
                far = torch.full((env.num_envs,), 10 ** 6, device=dev)
                picked = []
                for check in (1, 2, 3):
                    queue.update(b.candidates(b.view()), check * b.confirm_every)
                    worlds = queue.pick(far)
                    self.assertTrue(b.confirm(worlds).all())
                    queue.tested_at(worlds, check * b.confirm_every)
                    picked.append(sorted(worlds.tolist()))
                self.assertEqual(picked, [[0, 1], [2, 3], [0, 1]])
                # through RLEnv: zero actions; the first check (policy step confirm_every) confirms confirm_slots worlds
                zero = torch.zeros((env.num_envs, env.num_actions), device=dev)
                for step in range(1, b.confirm_every + 1):
                    _, _, done, extras = env.step(zero)
                    if step < b.confirm_every:
                        self.assertFalse(extras['success'].any(), step)
                self.assertEqual(extras['success'].tolist(), [True, True, False, False])
                self.assertEqual(done.tolist(), [True, True, False, False])
                print(f'\n[tie hold twin] lineage {old}; backend hold stats {b.hold_stats}')
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
