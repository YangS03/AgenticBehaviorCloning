"""Fixtures: the data store's cable-tie-expert-cs-v1 raw/nom0..3 and derived/rl-unify-parity-v1 (tie-resets-v4,
tie-old-replay8; their meta.json). ARS_EXPERIMENT_DATA names the data store; skipped without it or without CUDA."""
import json
import unittest

import numpy as np

if __package__:
    from .tie_support import DATASET, OLD_REPLAY, RESETS, cuda_device, forced_rows, tie_env
else:
    from tie_support import DATASET, OLD_REPLAY, RESETS, cuda_device, forced_rows, tie_env

RECORDINGS = [DATASET / f'raw/nom{i}' for i in range(4)]


def labels(path, joint_step, period):
    """(K, 14) delta actions of a recording, one per whole policy period of ``period`` samples (flex_bc.labels): the
    commanded waypoint at the period's end against the stack goal at its start, over the action scale."""
    import torch
    from ars.app.learning.init_state.recordings import read
    from ars.world.physics.control.actions import from_joint_target
    _, z = read(path, ('joint_target', 'control_state'))
    start = np.arange((len(z['joint_target']) - 1) // period) * period
    goal = torch.as_tensor(z['control_state'][start, 1], dtype=torch.float64)          # FIELDS: start, goal, ...
    target = torch.as_tensor(z['joint_target'][start + period - 1], dtype=torch.float64)
    return from_joint_target('delta', target, previous=goal, scale=joint_step.double().cpu()).numpy()


@unittest.skipUnless(RESETS.exists() and OLD_REPLAY.exists(), f'{RESETS} (ARS_EXPERIMENT_DATA) not on this host')
@unittest.skipUnless(cuda_device(), 'needs CUDA (MuJoCo-Warp)')
class TieExpertReplay(unittest.TestCase):
    def test_tie_expert_replay(self):
        import torch
        from ars.app.learning.tasks.goal.env import ResetSet
        old = json.loads((OLD_REPLAY / 'replay.json').read_text())['per_world']
        reset_set = ResetSet(RESETS / 'reset_set.json', 'cuda:0')
        where = {(p['trajectory_id'][:12], p['sample']): i for i, p in enumerate(r['provenance'] for r in reset_set.manifest['index'])}
        rows = [where[(w['trajectory'], w['sample'])] for w in old]
        with forced_rows(rows):
            env = tie_env(rows)
            try:
                W, dev = env.num_envs, env.device
                dt = reset_set.manifest['index'][rows[0]]['provenance']['t_s'] / old[0]['sample']   # recording sample period
                period = int(round(env.decimation / env.control_hz / dt))
                acts = [labels(r, env.joint_step, period) for r in RECORDINGS]
                A = torch.zeros((len(acts), max(map(len, acts)) + 1, env.num_actions), device=dev)
                for j, a in enumerate(acts):
                    A[j, :len(a)] = torch.as_tensor(a, dtype=torch.float32, device=dev)
                recording = torch.arange(W, device=dev) // 2
                k0 = torch.as_tensor([w['sample'] // period for w in old], device=dev)
                ended = torch.full((W,), -1, dtype=torch.long, device=dev)
                success = torch.zeros(W, dtype=torch.bool, device=dev)
                steps = 0
                while bool((ended < 0).any()) and steps < 2 * max(w['ended_at'] for w in old):
                    _, _, done, extras = env.step(A[recording, (k0 + steps).clamp(max=A.shape[1] - 1)])
                    steps += 1
                    new = done & (ended < 0)
                    ended = torch.where(new, steps, ended)
                    success |= new & extras['success']
                stats = env.pop_stats()
                print(f'\n[tie replay] success {success.tolist()} ended_at {ended.tolist()} (lineage {[w["ended_at"] for w in old]}); '
                      f'abnormal_rate {stats["abnormal_rate"]}, exploit_steps {stats["exploit_steps"]}, '
                      f'hold checks {env.backend.hold_stats}')
                self.assertEqual(success.tolist(), [w['success'] for w in old])
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
