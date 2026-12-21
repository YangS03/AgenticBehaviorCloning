import unittest

import numpy as np
import torch

if __package__:
    from . import test_screw_common as K
else:
    import test_screw_common as K

WHY = K.available()
WORLDS, STEPS = 16, 50


@unittest.skipIf(WHY, WHY)
class ScrewZeroHold(unittest.TestCase):
    def test_every_row_holds_as_in_the_lineage_env(self):
        old = np.load(K.OLD_ENV / 'hold/hold.npz')
        self.assertEqual(int(old['bad'].sum()), 0)
        K.lineage_rows(K.stage_set())
        env, b = K.make_env(WORLDS)   # the spec's exclude_start_success: 5
        try:
            n = len(env.reset_set)
            self.assertEqual(n, len(old['bad']))
            self.assertEqual(torch.nonzero(env.start_success).flatten().tolist(),
                             np.flatnonzero(old['start_success']).tolist())
            bad = np.zeros(n, bool)
            zero = torch.zeros((WORLDS, env.num_actions), device=env.device)
            peak_contacts = peak_rows = overflow = 0
            env.pop_stats()
            env.pop_capacity()
            for lo in range(0, n, WORLDS):
                rows = torch.arange(lo, lo + WORLDS, device=env.device).clamp(max=n - 1)
                K.force_rows(env, rows)
                env.reset()
                worst = torch.zeros(WORLDS, dtype=torch.bool, device=env.device)
                for _ in range(STEPS):
                    _, _, done, extras = env.step(zero)
                    worst |= (done & ~extras['success'] & ~extras['time_outs']) | extras['diverged']
                k = min(WORLDS, n - lo)
                bad[lo:lo + k] = worst[:k].cpu().numpy()
                cap = env.pop_capacity()
                peak_contacts = max(peak_contacts, cap['max_world_contacts'])
                peak_rows = max(peak_rows, cap['max_world_rows'])
                overflow += cap['row_overflow_steps'] + cap['contact_overflow_steps'] + cap['other_overflow_steps']
            stats = env.pop_stats()
            print(f'hold: {int(bad.sum())} bad of {n}; peak contacts {peak_contacts}, rows {peak_rows} (lineage '
                  f'{int(old["peak_contacts"].max())}, {int(old["peak_nefc"].max())}); abnormal_deep_contact '
                  f'{stats["abnormal_deep_contact"]}, exploit_steps {stats["exploit_steps"]}')
            self.assertEqual(np.flatnonzero(bad).tolist(), np.flatnonzero(old['bad']).tolist())
            self.assertEqual(overflow, 0)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
