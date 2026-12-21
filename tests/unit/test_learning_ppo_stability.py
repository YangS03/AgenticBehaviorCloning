"""ars.app.learning.ppo.stability (rl-unify S3, from examples/playground/sgs-rl/train.py): LR bounds, actor and critic
gradients clipped separately, a non-finite minibatch skipped, normaliser rows rejected. A real rsl_rl 2.3 PPO, CPU."""
import types
import unittest

import torch


def ppo(T=4, W=3, obs=5, actions=2, mini_batches=1, epochs=2, schedule='adaptive'):
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic, EmpiricalNormalization
    from ars.app.learning.ppo import stability
    torch.manual_seed(0)
    policy = ActorCritic(obs, obs, actions, actor_hidden_dims=[8], critic_hidden_dims=[8], init_noise_std=.5)
    alg = PPO(policy, num_learning_epochs=epochs, num_mini_batches=mini_batches, learning_rate=3e-4, max_grad_norm=1.,
              schedule=schedule, desired_kl=.01)
    alg.init_storage('rl', W, T, [obs], [obs], [actions])
    runner = types.SimpleNamespace(alg=alg, obs_normalizer=EmpiricalNormalization(shape=[obs], until=1e8),
                                   privileged_obs_normalizer=EmpiricalNormalization(shape=[obs], until=1e8))
    return stability.install(runner), alg, runner


def rollout(alg, T, W, obs, reward=None):
    for t in range(T):
        o = torch.randn(W, obs)
        alg.act(o, o)
        r = torch.randn(W) if reward is None else reward(t, W)
        alg.process_env_step(r, torch.zeros(W), {})
    alg.compute_returns(torch.randn(W, obs))


class StabilityTest(unittest.TestCase):
    def test_learning_rate_is_bounded(self):
        from ars.app.learning.ppo.stability import LR_BOUNDS
        _, alg, _ = ppo()
        for value, want in ((1e-2, LR_BOUNDS[1]), (1e-6, LR_BOUNDS[0]), (5e-4, 5e-4)):
            alg.learning_rate = value
            self.assertEqual(alg.learning_rate, want)
        self.assertEqual(type(alg).__name__, 'PPO')

    def test_actor_and_critic_are_clipped_separately(self):
        s, alg, _ = ppo()
        for k, scale in (('actor', 10.), ('critic', .1)):
            for p in s.groups[k]:
                p.grad = torch.full_like(p, scale)
        norm = {k: float(torch.cat([p.grad.flatten() for p in s.groups[k]]).norm()) for k in s.groups}
        critic = [p.grad.clone() for p in s.groups['critic']]
        original = torch.nn.utils.clip_grad_norm_
        with s._split_clip():
            torch.nn.utils.clip_grad_norm_(alg.policy.parameters(), 1.)
        after = {k: float(torch.cat([p.grad.flatten() for p in s.groups[k]]).norm()) for k in s.groups}
        self.assertAlmostEqual(after['actor'], 1., places=4)          # actor clipped on its own norm
        for p, g in zip(s.groups['critic'], critic):                 # critic below max_norm: untouched (a joint clip
            torch.testing.assert_close(p.grad, g)                    # would have scaled it by 1 / total)
        self.assertLess(norm['critic'], 1.)
        self.assertIs(torch.nn.utils.clip_grad_norm_, original)      # restored after

    def test_update_clips_through_the_split_and_restores_torch(self):
        T, W, obs = 4, 3, 5
        s, alg, _ = ppo()
        original = torch.nn.utils.clip_grad_norm_
        rollout(alg, T, W, obs)
        alg.update()
        self.assertIs(torch.nn.utils.clip_grad_norm_, original)
        out = s.pop()
        self.assertEqual(out['skipped_update'], 0)
        self.assertEqual(len(s.norms['total']), 0)                   # pop cleared them
        self.assertIsNotNone(out['grad_norm_actor'])
        self.assertTrue(1e-4 <= out['lr'] <= 1e-3)
        self.assertGreaterEqual(out['kl'], 0.)

    def test_non_finite_minibatch_is_skipped(self):
        T, W, obs = 4, 3, 5
        s, alg, _ = ppo(epochs=2)
        rollout(alg, T, W, obs, reward=lambda t, w: torch.full((w,), float('nan')))
        before = {k: v.clone() for k, v in alg.policy.state_dict().items()}
        alg.update()
        out = s.pop()
        self.assertEqual(out['skipped_update'], 2)                   # both epochs, one minibatch each
        for k, v in alg.policy.state_dict().items():
            torch.testing.assert_close(v, before[k], equal_nan=True)
        self.assertEqual(len(alg.optimizer.state), 0)                # Adam never stepped: no moments

    def test_normaliser_ignores_non_finite_and_huge_rows(self):
        from rsl_rl.modules import EmpiricalNormalization
        from ars.app.learning.ppo.stability import OBS_ABS_MAX
        s, _, runner = ppo()
        good = torch.randn(6, 5)
        bad = good.clone()
        bad[1, 2], bad[4, 0] = float('nan'), 2 * OBS_ABS_MAX
        runner.obs_normalizer.train()
        runner.obs_normalizer(bad)
        reference = EmpiricalNormalization(shape=[5], until=1e8)
        reference(good[[0, 2, 3, 5]])
        torch.testing.assert_close(runner.obs_normalizer._mean, reference._mean)
        torch.testing.assert_close(runner.obs_normalizer._var, reference._var)
        self.assertEqual(s.pop()['obs_rows_rejected'], 2)
        runner.obs_normalizer(torch.full((2, 5), float('inf')))      # all rows bad: no update at all
        torch.testing.assert_close(runner.obs_normalizer._mean, reference._mean)

    def test_runner_installs_the_update_side_and_the_configured_return_clip(self):
        import inspect
        from ars.app.learning.ppo import runner, stability
        source = inspect.getsource(runner._runner_class)
        self.assertIn('stability.install(self)', source)
        self.assertIn('guard.install(self, return_clip=self.ars_return_clip)', source)
        self.assertEqual((stability.LR_BOUNDS, stability.OBS_ABS_MAX), ((1e-4, 1e-3), 1e6))
        self.assertIsNone(runner.DEFAULT_PPO['return_clip'])                  # off unless method.config names a bound
        self.assertEqual(runner._merge(runner.DEFAULT_PPO, {'return_clip': 300})['return_clip'], 300)
        for bad in (0, -1., '300', True):
            with self.assertRaisesRegex(ValueError, 'return_clip'):
                runner._merge(runner.DEFAULT_PPO, {'return_clip': bad})


if __name__ == '__main__':
    unittest.main()
