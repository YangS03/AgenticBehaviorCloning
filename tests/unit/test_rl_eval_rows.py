"""The shared evaluation protocol (ars.app.learning.ppo.evaluate, rl-unify S7): which reset rows it evaluates (evaltau
groups, the default; SGS nearest-per-tau, the option), how an episode's end is classified, and the forced-row episode
loop on a fake env and on RLEnv (fleet parity scene, CPU)."""
import json
import unittest

import numpy as np
import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from . import test_rl_backend_fleet_parity as parity
else:
    import test_rl_backend_fleet_parity as parity


def manifest():
    """Two trajectories with rows at tau = 0, .01, ..., 1, one recovery rung row, one row of another family."""
    index = [dict(provenance=dict(trajectory_id=t, tau=round(k / 100, 2))) for t in ('a', 'b') for k in range(101)]
    index.append(dict(provenance=dict(trajectory_id='a', tau=.5, rung=1)))
    index.append(dict(provenance={}))
    return dict(index=index)


class Rows(unittest.TestCase):
    def test_groups_spread_over_each_group(self):
        from ars.app.learning.init_state.samplers import GROUPS, group
        from ars.app.learning.ppo.evaluate import eval_rows
        m = manifest()
        picked = eval_rows(m, 60)
        self.assertEqual(len(picked), 60)
        for g in range(GROUPS):
            rows = [(row, tau) for row, label, tau in picked if label == f'bin{g}']
            members = sorted((p['provenance']['tau'], i) for i, p in enumerate(m['index'][:202]) if group(p['provenance']['tau']) == g)
            self.assertEqual(len(rows), 3)
            self.assertEqual([t for _, t in rows], sorted(t for _, t in rows))
            self.assertEqual(rows[0][1], members[0][0])          # first and last of the group by tau, one in between
            self.assertEqual(rows[-1][1], members[-1][0])
            self.assertTrue(all(group(t) == g for _, t in rows))
        self.assertNotIn(202, [row for row, _, _ in picked])   # no recovery rung, no row without tau
        self.assertNotIn(203, [row for row, _, _ in picked])
        exclude = np.zeros(204, bool)
        exclude[[0, 101]] = True                                # both tau 0 rows start in the goal
        first = [tau for _, label, tau in eval_rows(m, 60, exclude=exclude) if label == 'bin0']
        self.assertEqual(first[0], .01)
        self.assertEqual(len(eval_rows(m, 239)), 11 * GROUPS)  # worlds // GROUPS per group
        with self.assertRaisesRegex(ValueError, 'at least 20 worlds'):
            eval_rows(m, 19)
        with self.assertRaisesRegex(ValueError, 'no trajectory rows'):
            eval_rows(dict(index=[dict(provenance={})]))

    def test_nearest_per_tau_takes_trajectories_in_turn(self):
        from ars.app.learning.ppo.evaluate import eval_rows
        m = manifest()
        picked = eval_rows(m, mode='nearest', per=4, taus=[.5, .025])
        self.assertEqual([label for _, label, _ in picked], ['tau0.5'] * 4 + ['tau0.025'] * 4)
        rows = [row for row, _, _ in picked]
        self.assertEqual(rows[:2], [50, 151])                     # the nearest row of a, then of b
        self.assertEqual([row < 101 for row in rows], [True, False] * 4)   # trajectories in turn
        self.assertEqual({round(abs(m['index'][row]['provenance']['tau'] - .5), 6) for row in rows[2:4]}, {.01})
        self.assertEqual({m['index'][row]['provenance']['tau'] for row in rows[4:]}, {.02, .03})
        self.assertEqual([tau for _, _, tau in picked], [.5] * 4 + [.025] * 4)   # the point's tau
        default = eval_rows(manifest(), mode='nearest', per=1)
        self.assertEqual([label for _, label, _ in default], [f'bin{k}' for k in range(20)])

    def test_families_add_spread_rows_of_each_generated_family(self):
        from ars.app.learning.ppo.evaluate import eval_rows
        m = manifest()
        m['index'][-1]['family'] = 'near_object'
        m['index'] += [dict(family='reaching', provenance={}) for _ in range(10)]
        picked = eval_rows(m, 60, families=4)
        extra = [(row, label, tau) for row, label, tau in picked if label.startswith('family:')]
        self.assertEqual(extra, [(203, 'family:near_object', None)] + [(204 + k, 'family:reaching', None) for k in (0, 2, 5, 7)])
        self.assertEqual(len(picked), 60 + 5)


class FakeEnv:
    """Six worlds with scripted ends (step: done, success, time-out, depth, diverged): a success at step 2, a time-out at
    its limit of 3 steps, a time-out at step 1 before its limit of 5 (buffer overflow), a deep contact at 2, a diverged
    state at 1, another abnormal end at 2. Worlds restart after done and would end again."""
    num_envs, device, decimation, max_episode_length = 6, torch.device('cpu'), 2, 10

    def __init__(self):
        from types import SimpleNamespace
        self.sampler = SimpleNamespace(sample=None, sample_where=None, record_where=None)
        self.originals = (self.sampler.sample, self.sampler.sample_where, self.sampler.record_where)
        self.state_of = torch.zeros(6, dtype=torch.long)
        self.limit = torch.tensor([20, 6, 10, 20, 20, 20])    # control steps: 3 and 5 policy steps for worlds 1 and 2
        self._signals = torch.zeros((6, 4))
        self.diverged = torch.zeros(6, dtype=torch.bool)
        self.t = 0

    def reset(self):
        self.state_of = self.sampler.sample(6)
        return torch.zeros((6, 1)), {}

    def step(self, action):
        self.t += 1
        t = self.t
        b = lambda worlds: torch.tensor([w in worlds for w in range(6)])
        done = b([w for w, end in enumerate((2, 3, 1, 2, 1, 2)) if t % end == 0])
        self._signals[:, 0] = torch.where(b([3]), .004, 0.)
        self.diverged = b([4])
        self.sampler.record_where(done, self.state_of, b([0]) & done)
        self.state_of = torch.where(done, self.sampler.sample_where(done), self.state_of)
        return torch.zeros((6, 1)), torch.ones(6), done, dict(success=b([0]) & done, time_outs=b([1, 2]) & done)


class Episodes(unittest.TestCase):
    def test_outcome_classes(self):
        from ars.app.learning.ppo.evaluate import OUT, run_episodes, summarize
        env = FakeEnv()
        out = run_episodes(env, lambda obs: obs, [7, 8, 9, 10, 11, 12])
        self.assertEqual(out['outcome'], ['success', 'timeout', 'overflow_truncated', 'deep_contact', 'nonfinite', 'other_abnormal'])
        self.assertEqual(out['length'].tolist(), [2, 3, 1, 2, 1, 2])   # the first episode of each world
        self.assertEqual(out['limit'].tolist(), [10, 3, 5, 10, 10, 10])
        self.assertEqual(env.state_of.tolist(), [7, 8, 9, 10, 11, 12])   # restarted worlds keep their rows
        self.assertEqual((env.sampler.sample, env.sampler.sample_where, env.sampler.record_where), env.originals)
        picked = [(7 + w, 'bin0' if w < 3 else 'bin1', w / 10) for w in range(6)]
        doc = summarize(picked, out, .1)
        self.assertEqual(set(doc['by_bin']), {'bin0', 'bin1'})
        self.assertAlmostEqual(doc['by_bin']['bin0']['success'], 1 / 3, places=4)
        self.assertEqual(doc['by_bin']['bin0']['steps_success_mean'], 2.)
        self.assertIsNone(doc['by_bin']['bin1']['steps_success_mean'])
        self.assertAlmostEqual(sum(doc['by_bin']['bin1'][o] for o in OUT), 1., places=3)   # rates rounded to 4 places
        self.assertAlmostEqual(doc['success_overall'], 1 / 6, places=4)
        with self.assertRaisesRegex(ValueError, '5 rows for 6 worlds'):
            run_episodes(FakeEnv(), lambda obs: obs, [1, 2, 3, 4, 5])

    def test_eval_scalars_read_the_result(self):
        from ars.app.learning import eval_watch
        from ars.app.learning.ppo.evaluate import run_episodes, summarize
        doc = summarize([(7 + w, f'bin{w % 2}', 0.) for w in range(6)], run_episodes(FakeEnv(), lambda obs: obs, list(range(6))), .1)
        scalars = eval_watch.scalars(json.loads(json.dumps(doc)))
        self.assertAlmostEqual(scalars['eval/sr_overall'], 1 / 6, places=4)
        self.assertIn('eval_sr_bin/00', scalars)


class OnRLEnv(parity.FleetParity):
    def test_fleet_backend_matches_recorded_tensors(self):
        self.skipTest('the parity module runs it')

    def test_forced_rows_one_episode_each(self):
        from ars.app.learning.ppo.evaluate import OUT, run_episodes
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        fields, init_state = json.loads(json.dumps(parity.CASES['delta']))
        reset_set = ResetSet(self.reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=init_state,
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=3)))
        env = RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set, worlds=3,
                    device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=5)
        try:
            draws, episodes = env.sampler.draws.clone(), env.sampler.episodes.clone()
            out = run_episodes(env, lambda obs: torch.zeros((env.num_envs, env.num_actions)), [3, 1, 3])
            self.assertEqual(env.state_of.tolist(), [3, 1, 3])
            self.assertTrue(set(out['outcome']) <= set(OUT))
            self.assertTrue((out['length'] >= 1).all() and (out['length'] <= out['limit']).all())
            self.assertTrue(torch.equal(env.sampler.draws, draws) and torch.equal(env.sampler.episodes, episodes))
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
