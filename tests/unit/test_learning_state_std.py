"""The shared PPO default has a state-dependent action std (ppo.policy.HeteroscedasticActorCritic): it starts at
init_noise_std after BC pretraining, is clamped to [min_action_std, max_action_std] (max 1.0), survives a save ->
restore, and every curve line logs its rollout mean / p10 / p90, the sampled-action clip fraction, the mean saturation
and the bounds loss. The bounds loss (rl_games) is zero inside [-1, 1], adds exactly its gradient to the PPO loss's and
pulls the mean inward. Real rsl_rl runner on CPU, the toy env of test_learning_resume_digest."""
import copy
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from test_learning_resume_digest import OBS, bc_dataset, close, make_runner


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class StateStd(unittest.TestCase):
    def test_default_is_state_dependent_and_global_std_is_rejected(self):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, _merge
        cfg = _merge(DEFAULT_PPO, {'policy': {'init_noise_std': .5}})
        self.assertEqual((cfg['policy']['class_name'], cfg['policy']['noise_std_type']), ('HeteroscedasticActorCritic', 'heteroscedastic'))
        self.assertEqual((cfg['min_action_std'], cfg['max_action_std'], cfg['bounds_loss_coef']), (1e-3, 1.0, 1e-4))
        with self.assertRaisesRegex(ValueError, 'bounds_loss_coef'):
            _merge(DEFAULT_PPO, {'bounds_loss_coef': -1.})
        for bad in ({'noise_std_type': 'log'}, {'noise_std_type': 'scalar'}, {'class_name': 'ActorCritic'}):
            with self.assertRaisesRegex(ValueError, 'state-dependent std'):
                _merge(DEFAULT_PPO, {'policy': bad})

    def test_init_clamp_logging_and_resume(self):
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, restore
        init = .5
        DEFAULT_PPO['policy']['init_noise_std'], old = init, DEFAULT_PPO['policy']['init_noise_std']
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                dataset = bc_dataset(root / 'bc.npz')
                first = make_runner(root, 'first', dataset=dataset, pretrain_actor=True, seed=0)
                policy = first.alg.policy
                self.assertFalse(hasattr(policy, 'log_std') or hasattr(policy, 'std'))   # no global std parameter
                obs = torch.randn(64, OBS) * 3
                policy.act(obs)   # BC pretraining moved the mean rows only
                torch.testing.assert_close(policy.action_std, torch.full((64, 1), init))
                head = policy.actor[-1]
                with torch.no_grad():
                    saved_bias = head.bias[1:].clone()
                    for bias, expected in ((50., DEFAULT_PPO['max_action_std']), (-50., DEFAULT_PPO['min_action_std'])):
                        head.bias[1:] = bias
                        policy.act(obs)
                        torch.testing.assert_close(policy.action_std, torch.full((64, 1), expected))
                    head.bias[1:] = saved_bias

                first.learn(num_learning_iterations=2)
                first.ars_curves.flush()
                lines = [json.loads(x) for x in (root / 'first.jsonl').read_text().splitlines()]
                self.assertEqual(len(lines), 2)
                for line in lines:
                    u = line['update']
                    self.assertTrue(all(math.isfinite(u[k]) for k in ('action_std_mean', 'action_std_p10', 'action_std_p90')))
                    self.assertLessEqual(u['action_std_p10'], u['action_std_p90'])
                    self.assertTrue(0. <= u['action_clip_fraction'] <= 1. and 0. <= u['mean_saturation_fraction'] <= 1.)
                    self.assertTrue(u['bounds_loss'] is not None and u['bounds_loss'] >= 0.)
                self.assertEqual(first.alg.policy.bounds_losses, [])   # popped by the log
                self.assertAlmostEqual(lines[0]['update']['action_std_mean'], init, places=5)   # first rollout: the init std

                path = root / 'model.pt'
                first.save(str(path))
                policy.act(obs)
                std = policy.action_std.clone()
                self.assertGreater(float((policy.actor[-1].weight[1:]).abs().max()), 0.)   # the head learned
                second = make_runner(root, 'second', dataset=dataset, pretrain_actor=False, seed=1)
                self.assertTrue(restore(second, path)['all_match'])
                second.alg.policy.act(obs)
                torch.testing.assert_close(second.alg.policy.action_std, std)
                torch.testing.assert_close(second.alg.policy.act_inference(obs), policy.act_inference(obs))
                close(first, second)
        finally:
            DEFAULT_PPO['policy']['init_noise_std'] = old


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class BoundsLoss(unittest.TestCase):
    def test_value(self):
        import torch
        from ars.app.learning.ppo.policy import bounds_loss
        self.assertEqual(float(bounds_loss(torch.tensor([[.5, -1., 1.], [0., .99, -.3]]))), 0.)
        # rows: (1.5 -> .25) + (-3 -> 4) = 4.25, and 0: mean 2.125
        self.assertAlmostEqual(float(bounds_loss(torch.tensor([[1.5, -3., 0.], [0., 0., 0.]]))), 2.125, places=6)

    def test_gradient_is_the_added_loss_and_pulls_inward(self):
        import torch
        from ars.app.learning.ppo.policy import HeteroscedasticActorCritic, bounds_loss
        cfg = dict(min_action_std=1e-3, max_action_std=1., init_noise_std=.5, actor_hidden_dims=[8], critic_hidden_dims=[8])
        torch.manual_seed(0)
        hooked = HeteroscedasticActorCritic(5, 5, 3, bounds_loss_coef=.3, **cfg)
        with torch.no_grad():
            hooked.actor[-1].bias[:3] = torch.tensor([2., -2.5, 0.])   # two mean dims out of bounds
        plain = HeteroscedasticActorCritic(5, 5, 3, **cfg)
        plain.load_state_dict(hooked.state_dict())
        obs, actions = torch.randn(16, 5), torch.randn(16, 3)

        hooked.update_distribution(obs)
        (-hooked.distribution.log_prob(actions).sum(-1).mean()).backward()
        plain.update_distribution(obs)
        (-plain.distribution.log_prob(actions).sum(-1).mean() + .3 * bounds_loss(plain.distribution.mean)).backward()
        for a, b in zip(hooked.actor.parameters(), plain.actor.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        self.assertEqual(len(hooked.bounds_losses), 1)
        self.assertGreater(hooked.bounds_losses[0], 0.)

        only = HeteroscedasticActorCritic(5, 5, 3, bounds_loss_coef=1., **cfg)
        only.load_state_dict(hooked.state_dict())
        only.update_distribution(obs)
        before = only.distribution.mean.detach().clone()
        (only.distribution.mean * 0.).sum().backward()   # no PPO gradient: only the bounds term
        with torch.no_grad():
            for q in only.actor.parameters():
                q -= .1 * q.grad
            after = only.act_inference(obs)
        self.assertTrue(bool((after[:, 0] < before[:, 0]).all() and (after[:, 1] > before[:, 1]).all()))
        with torch.no_grad():   # no hook and no record without a gradient (rollouts, KL, eval)
            only.update_distribution(obs)
        self.assertEqual(len(only.bounds_losses), 1)


if __name__ == '__main__':
    unittest.main()
