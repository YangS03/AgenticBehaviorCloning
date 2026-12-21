"""ars.app.learning.ppo.guard: timeout bootstrap from the final state, masked GAE with the non-finite edge cut."""
import types
import unittest

import torch


def runner(T=3, W=2, gamma=.9, lam=.5, values=None, last=None, critic=None, return_clip=None):
    from ars.app.learning.ppo import guard
    storage = types.SimpleNamespace(num_transitions_per_env=T, num_envs=W, step=0,
                                    values=torch.zeros((T, W, 1)) if values is None else values.clone(),
                                    rewards=torch.ones((T, W, 1)), dones=torch.zeros((T, W, 1)),
                                    returns=torch.zeros((T, W, 1)), mini_batch_generator=None)
    seen = []
    policy = types.SimpleNamespace(evaluate=critic or (lambda obs: last), is_recurrent=False)
    alg = types.SimpleNamespace(storage=storage, device='cpu', gamma=gamma, lam=lam, policy=policy, rnd=None,
                                normalize_advantage_per_mini_batch=False,
                                process_env_step=lambda r, d, i: seen.append((r.clone(), d, i)), compute_returns=None,
                                transition=types.SimpleNamespace(values=torch.tensor([[1.], [2.]]),
                                                                 observations=torch.zeros((W, 3))))
    from rsl_rl.modules import EmpiricalNormalization
    normalizer = EmpiricalNormalization(shape=[3], until=1e8)
    r = types.SimpleNamespace(alg=alg, privileged_obs_type='critic', privileged_obs_normalizer=normalizer,
                              obs_normalizer=normalizer)
    return guard.install(r, return_clip=return_clip), alg, seen, normalizer


class GuardTest(unittest.TestCase):
    def test_non_finite_next_value_bootstraps_from_the_own_value(self):
        """A next state with a non-finite critic value is cut like a timeout, never bootstrapped from nan_to_num's
        stand-in; a non-finite last value falls back to the last row's own value."""
        gamma, lam = .9, .5
        values = torch.tensor([[1., 2.], [float('nan'), 3.], [4., 5.]]).unsqueeze(-1)
        g, alg, _, _ = runner(values=values, last=torch.tensor([[float('inf')], [6.]]))
        alg.compute_returns(None)
        r = alg.storage.returns[:, :, 0]
        a2 = 1 + gamma * 4 - 4
        a1 = 1 + gamma * 4 - 0 + gamma * lam * a2
        a0 = 1 + gamma * 1 - 1 + gamma * lam * a1
        d2 = 1 + gamma * 6 - 5
        d1 = 1 + gamma * 5 - 3 + gamma * lam * d2
        d0 = 1 + gamma * 3 - 2 + gamma * lam * d1
        torch.testing.assert_close(r[:, 0], torch.tensor([a0 + 1, a1 + 0, a2 + 4]))
        torch.testing.assert_close(r[:, 1], torch.tensor([d0 + 2, d1 + 3, d2 + 5]))

    def test_unmasked_returns_equal_rsl_rl(self):
        from rsl_rl.storage.rollout_storage import RolloutStorage
        T, W = 5, 4
        torch.manual_seed(0)
        values, rewards = torch.randn(T, W, 1), torch.randn(T, W, 1)
        dones = (torch.rand(T, W, 1) < .3).float()
        last = torch.randn(W, 1)
        g, alg, _, _ = runner(T, W, .99, .95, values=values, last=last)
        alg.storage.rewards, alg.storage.dones = rewards.clone(), dones.clone()
        alg.compute_returns(None)
        ref = types.SimpleNamespace(num_transitions_per_env=T, values=values, rewards=rewards, dones=dones,
                                    returns=torch.zeros(T, W, 1))
        RolloutStorage.compute_returns(ref, last, .99, .95)
        torch.testing.assert_close(alg.storage.returns, ref.returns)
        torch.testing.assert_close(alg.storage.advantages, ref.advantages)

    def test_return_clip_is_off_by_default_and_clamps_only_when_set(self):
        """Default: returns beyond 300 (a success reward of 100 plus a large potential step) stay as rsl_rl computes
        them, and so do the advantages. return_clip 300: those returns are clamped and counted, the advantages follow."""
        from rsl_rl.storage.rollout_storage import RolloutStorage
        T, W = 5, 4
        torch.manual_seed(0)
        values, rewards = torch.randn(T, W, 1), torch.randn(T, W, 1)
        rewards[3, 1], rewards[1, 2] = 444., -350.
        dones = (torch.rand(T, W, 1) < .3).float()
        last = torch.randn(W, 1)
        ref = types.SimpleNamespace(num_transitions_per_env=T, values=values, rewards=rewards, dones=dones,
                                    returns=torch.zeros(T, W, 1))
        RolloutStorage.compute_returns(ref, last, .99, .95)
        beyond = int((ref.returns.abs() > 300.).sum())
        self.assertGreater(beyond, 1)
        for clip in (None, 300.):
            g, alg, _, _ = runner(T, W, .99, .95, values=values, last=last, return_clip=clip)
            alg.storage.rewards, alg.storage.dones = rewards.clone(), dones.clone()
            alg.compute_returns(None)
            if clip is None:
                torch.testing.assert_close(alg.storage.returns, ref.returns)
                torch.testing.assert_close(alg.storage.advantages, ref.advantages)
                self.assertGreater(float(alg.storage.returns.abs().max()), 300.)
                self.assertEqual(g.pop()['clamped_returns'], 0)
            else:
                torch.testing.assert_close(alg.storage.returns, ref.returns.clamp(-300., 300.))
                a = ref.returns.clamp(-300., 300.) - values
                torch.testing.assert_close(alg.storage.advantages, (a - a.mean()) / (a.std() + 1e-8))
                self.assertEqual(g.pop()['clamped_returns'], beyond)

    def test_timeout_bootstraps_from_the_final_state(self):
        """reward + gamma * V(s_T) on a timeout, s_T normalised without updating the normaliser; a non-finite V(s_T)
        falls back to the transition's V(s_t); a diverged transition gets no bootstrap and a zero reward."""
        g, alg, seen, normalizer = runner(critic=lambda obs: obs[:, :1] * 10.)
        mean = normalizer._mean.clone()
        final = torch.tensor([[2., 0., 0.], [3., 0., 0.]])
        infos = dict(time_outs=torch.tensor([True, False]), diverged=torch.tensor([False, False]),
                     final_observations={'critic': final})
        alg.process_env_step(torch.tensor([1., 1.]), torch.tensor([1., 0.]), infos)
        rewards, _, passed = seen[-1]
        expected = 1. + .9 * (2. - mean[0, 0]) / (normalizer._std[0, 0] + normalizer.eps) * 10.
        torch.testing.assert_close(rewards, torch.tensor([float(expected), 1.]))
        self.assertNotIn('time_outs', passed)
        torch.testing.assert_close(normalizer._mean, mean)
        final[0, 0] = float('nan')
        alg.process_env_step(torch.tensor([1., 1.]), torch.tensor([1., 0.]), infos)
        torch.testing.assert_close(seen[-1][0], torch.tensor([1. + .9 * 1., 1.]))
        infos['diverged'] = torch.tensor([True, False])
        alg.process_env_step(torch.tensor([1., 1.]), torch.tensor([1., 0.]), infos)
        torch.testing.assert_close(seen[-1][0], torch.tensor([0., 1.]))
        self.assertTrue(g.mask[0, 0])
        self.assertEqual(g.pop()['timeouts_bootstrapped'], 2)

    def test_without_final_observations_rsl_rl_keeps_its_rule(self):
        g, alg, seen, _ = runner()
        infos = dict(time_outs=torch.tensor([True, False]))
        alg.process_env_step(torch.tensor([1., 1.]), torch.tensor([1., 0.]), infos)
        self.assertIs(seen[-1][2], infos)


if __name__ == '__main__':
    unittest.main()
