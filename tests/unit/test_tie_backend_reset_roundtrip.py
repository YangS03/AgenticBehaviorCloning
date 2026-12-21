"""Fixtures: the data store's cable-tie-expert-cs-v1/derived/rl-unify-parity-v1 (tie-resets-v4, tie-old-reset4; their
meta.json). ARS_EXPERIMENT_DATA names the data store; skipped without it or without CUDA."""
import json
import unittest

import numpy as np

if __package__:
    from .tie_support import OLD_RESET, RESETS, cuda_device, forced_rows, row_index, tie_env
else:
    from tie_support import OLD_RESET, RESETS, cuda_device, forced_rows, row_index, tie_env

LOCK = ('latched', 'advance', 'bias', 'j')
FIELDS = ('start', 'goal', 'step', 'steps', 'q', 'v')


@unittest.skipUnless(RESETS.exists() and OLD_RESET.exists(), f'{RESETS} (ARS_EXPERIMENT_DATA) not on this host')
@unittest.skipUnless(cuda_device(), 'needs CUDA (MuJoCo-Warp)')
class TieResetRoundtrip(unittest.TestCase):
    def state(self, env):
        b = env.backend
        t = b.phys.wp.to_torch
        out = {k: t(getattr(b.phys.data, k)).cpu().numpy() for k in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'plastic',
                                                                      'flexvert_xpos', 'xpos', 'xquat')}
        out.update({f'lock_{k}': v.cpu().numpy() for k, v in b.phys.lock_view().items()})
        out['control_state'] = np.stack([v.cpu().numpy() for v in b.phys.stack_view().values()], 2)
        return out

    def test_tie_backend_reset_roundtrip(self):
        import torch
        import warp as wp
        from ars.app.learning.tasks.goal.env import ResetSet
        meta = json.loads((OLD_RESET / 'meta.json').read_text())
        reset_set = ResetSet(RESETS / 'reset_set.json', 'cuda:0')
        rows = row_index(reset_set, meta['rows']) * 2                     # the 4 fixture rows, twice: 8 worlds
        with forced_rows(rows), np.load(OLD_RESET / 'state.npz') as old:
            env = tie_env(rows)
            try:
                b, W = env.backend, env.num_envs
                now = self.state(env)
                # every column is the row's
                ids = torch.as_tensor(rows)
                want = {'qpos': reset_set.columns['joint_q'], 'qvel': reset_set.columns['joint_qd'], 'ctrl': reset_set.columns['ctrl'],
                        'qacc_warmstart': reset_set.extra['qacc_warmstart'], 'plastic': reset_set.extra['plastic']}
                for k, v in want.items():
                    with self.subTest(column=k):
                        np.testing.assert_array_equal(now[k], v[ids].cpu().numpy().astype(now[k].dtype))
                lock = reset_set.extra['lock'][ids].cpu().numpy()
                for i, k in enumerate(LOCK):
                    np.testing.assert_array_equal(now[f'lock_{k}'], lock[:, i].round() if k == 'j' else lock[:, i].astype(np.float32), k)
                view = b.view()
                np.testing.assert_allclose(view['body_q'].cpu().numpy(), reset_set.columns['body_q'][ids].cpu().numpy(), atol=2e-5)
                # equal to the lineage env after its reset (world w <-> fixture world w % 4), and after one zero-action step
                for k in now:
                    with self.subTest(stage='reset', field=k):
                        np.testing.assert_allclose(now[k], np.tile(old[f'reset/{k}'], (2,) + (1,) * (now[k].ndim - 1)), rtol=0, atol=1e-6)
                env.step(torch.zeros((W, env.num_actions), device=env.device))
                step = self.state(env)
                spread = dict(qpos=2.2e-4, qvel=.515, qacc_warmstart=1417, xquat=1.36e-4)
                for k in step:
                    ref = np.tile(old[f'step1/{k}'], (2,) + (1,) * (step[k].ndim - 1))
                    with self.subTest(stage='step1', field=k):
                        np.testing.assert_allclose(step[k], ref, rtol=0, atol=max(2 * spread.get(k, 0), 1e-4))
                # flat memory over 3 resets (after RLEnv's eager steps and graph captures)
                for _ in range(4):
                    env.step(torch.zeros((W, env.num_actions), device=env.device))
                seen = []
                for _ in range(3):
                    env.reset()
                    for k, x in self.state(env).items():
                        np.testing.assert_array_equal(x, now[k], k)
                    env.step(torch.zeros((W, env.num_actions), device=env.device))
                    torch.cuda.synchronize()
                    seen.append((torch.cuda.memory_reserved(), wp.get_mempool_used_mem_current('cuda:0'),
                                 wp.get_mempool_used_mem_high('cuda:0')))
                print(f'\n[tie roundtrip] memory over 3 resets (torch reserved, warp pool used, warp pool high): {seen}')
                self.assertEqual(len(set(seen)), 1, seen)
                self.assertIn(('forward',), b.phys.graphs)              # the reset forward replays a captured graph
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
