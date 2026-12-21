"""SuperMimic model-based training parts without physics (CPU): reset-frame bins and the return sampler, Muon, the
gencoord integration, the replay window sampler and one learner update of each kind on a toy world model."""
import unittest

import torch

from ars.app.learning.init_state.motion_rsi import MotionBins, ReturnSampler, ReturnSamplerCfg
from ars.app.learning.mbrl.actor import Actor, build_mlp
from ars.app.learning.mbrl.learners import PolicyCfg, PolicyLearner, WorldModelCfg, WorldModelLearner, gae_returns
from ars.app.learning.mbrl.optim import Muon, orthogonalize
from ars.app.learning.mbrl.representation import GenCoord, rep_state, split_rep_state
from ars.app.learning.mbrl.runner import Ratio
from ars.app.learning.mbrl.world_model import Dynamics, ReplayBuffer, WorldModelEnv, context_scale
from ars.app.learning.tasks.motion_tracking import quat

J = 2


class Bins(unittest.TestCase):
    def test_draw_stays_in_bin_and_before_last_frame(self):
        g = torch.Generator().manual_seed(0)
        bins = MotionBins(1000, 0.02, 'cpu', g)
        self.assertEqual(bins.bin_count, 101)
        probs = torch.zeros(bins.bin_count)
        probs[7] = 1.
        bins.set_distribution(probs)
        frames = bins.draw(500)
        self.assertTrue(((frames >= 7 * 999 // 101) & (frames < 8 * 999 // 101)).all())
        bins.set_distribution(torch.ones(bins.bin_count))
        self.assertLess(int(bins.draw(5000).max()), 999)
        with self.assertRaises(ValueError):
            bins.set_distribution(torch.zeros(bins.bin_count))

    def test_return_sampler_focuses_on_low_return_bins(self):
        bins = MotionBins(100, 0.02, 'cpu', torch.Generator().manual_seed(0))
        cfg = ReturnSamplerCfg(horizon=4)
        sampler = ReturnSampler(cfg, bins, 2, max_step_reward=1.)
        frames = torch.tensor([5, 80])
        probs = None
        for k in range(4):  # world 0 earns nothing and falls at the end, world 1 the full reward
            probs = sampler.record(frames + k, torch.tensor([0., 1.]), torch.tensor([k == 3, False]),
                                   torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool))
        self.assertIsNotNone(probs)
        torch.testing.assert_close(probs.sum(), torch.tensor(1.))
        self.assertAlmostEqual(float(sampler.value[0]), 0., places=5)
        self.assertGreater(float(probs[0]), float(probs[bins.bins(torch.tensor(80))]))
        torch.testing.assert_close(bins.probs, probs)


class Optim(unittest.TestCase):
    def test_orthogonalize_flattens_singular_values(self):
        g = torch.randn(64, 32, generator=torch.Generator().manual_seed(0))
        s = torch.linalg.svdvals(orthogonalize(g).float())
        self.assertTrue(((s > 0.5) & (s < 1.5)).all(), s)

    def test_muon_step(self):
        w = torch.nn.Parameter(torch.randn(8, 4, generator=torch.Generator().manual_seed(0)))
        before = w.detach().clone()
        opt = Muon([w], lr=1e-2, weight_decay=0.)
        w.grad = torch.randn(8, 4, generator=torch.Generator().manual_seed(1))
        opt.step()
        update = before - w.detach()
        rms = update.pow(2).mean().sqrt().item()  # match_rms_adamw: about 0.2 x lr
        self.assertAlmostEqual(rms, 0.2 * 1e-2, delta=0.1 * 1e-2)

    def test_ratio(self):
        ratio, total = Ratio(0.4), 0
        for step in range(100):
            total += ratio(step)
        self.assertIn(total, (40, 41))


def fk(root_pos, root_quat, qj, lin, ang, vj):
    """Toy kinematics: the root and one body 0.5 m above it."""
    up = quat.apply(root_quat, torch.tensor([0., 0., .5]).expand_as(root_pos))
    pos = torch.stack([root_pos, root_pos + up], -2)
    return pos, torch.stack([root_quat, root_quat], -2), torch.stack([lin, lin], -2), torch.stack([ang, ang], -2)


def representation():
    return GenCoord(J, .02, 4, fk, torch.tensor([[-1., 1.]] * J), torch.zeros(J))


def full_state(n, g):
    q = torch.randn(n, 4, generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.cat([torch.randn(n, 3, generator=g), q, torch.randn(n, J, generator=g), torch.randn(n, 6, generator=g),
                      torch.randn(n, J, generator=g)], -1)


class Representation(unittest.TestCase):
    def test_zero_prediction_integrates_constant_twist(self):
        rep_of, g = representation(), torch.Generator().manual_seed(0)
        state = full_state(16, g)
        aux, rep = rep_of.aux_state(state), rep_state(state)
        next_aux, next_rep = rep_of.apply_prediction(aux, rep, torch.zeros(16, rep_of.prediction_dim))
        lin = state[:, 7 + J:10 + J]
        torch.testing.assert_close(next_aux[:, :3], aux[:, :3] + lin * .02, atol=1e-5, rtol=0)
        _, _, _, _, qj, vj = split_rep_state(next_rep)
        torch.testing.assert_close(qj, state[:, 7:7 + J] + state[:, -J:] * .02, atol=1e-6, rtol=0)
        torch.testing.assert_close(vj, state[:, -J:])
        # the world-frame twist is unchanged; rep_state is consistent with the integrated pose
        full = torch.cat([next_aux, qj, quat.apply(next_aux[:, 3:], split_rep_state(next_rep)[2]),
                          quat.apply(next_aux[:, 3:], split_rep_state(next_rep)[3]), vj], -1)
        torch.testing.assert_close(rep_state(full), next_rep, atol=1e-5, rtol=0)
        torch.testing.assert_close(full[:, 7 + J:10 + J], lin, atol=1e-5, rtol=0)

    def test_reward_is_max_on_the_reference(self):
        rep_of, g = representation(), torch.Generator().manual_seed(1)
        state = full_state(8, g)
        state[:, 7:7 + J] = 0.
        aux, rep = rep_of.aux_state(state), rep_state(state)
        target = rep_of.bodies(aux, rep)
        action = torch.zeros(8, J)
        torch.testing.assert_close(rep_of.reward(aux, rep, action, action, target), torch.full((8,), 5 * .02))


class Replay(unittest.TestCase):
    def test_windows_never_cross_an_episode_end(self):
        buf = ReplayBuffer(dict(step=(0, torch.long), terminated=(0, torch.bool), truncated=(0, torch.bool)), 10, 3, 'cpu')
        for k in range(15):
            buf.insert(dict(step=torch.full((3,), k), terminated=torch.tensor([k % 4 == 3, False, False]),
                            truncated=torch.tensor([False, k % 5 == 4, False])))
        w = buf.sample(3, 400)
        steps, ended = w['step'], w['terminated'] | w['truncated']
        self.assertTrue((steps[:, 1:] - steps[:, :-1] == 1).all())
        self.assertFalse(ended[:, :-1].any())


class Learners(unittest.TestCase):
    def test_one_update_each(self):
        torch.manual_seed(0)
        rep_of, g, n = representation(), torch.Generator().manual_seed(2), 64
        _, scale = context_scale([(.3, 1.2), (0., 0.)])
        torch.testing.assert_close(scale, torch.tensor([.45, 1.]))
        dynamics = Dynamics(rep_of, J, 1, torch.ones(J), torch.zeros(J), (32, 32))

        class Motion:
            frames = 50
            ends = torch.tensor([20, 50])
            root_pos_w, root_quat_w = torch.zeros(50, 3), torch.tensor([[1., 0, 0, 0]]).repeat(50, 1)
            root_lin_vel_w = root_ang_vel_w = torch.zeros(50, 3)
            joint_pos = joint_vel = torch.zeros(50, J)

            def goal(self, t, root_pos, root_q):
                return torch.zeros(len(t), 4), torch.zeros(len(t), 3), torch.zeros(len(t), 6)

        mo = Motion()
        env = WorldModelEnv(dynamics, mo, lambda t: fk(mo.root_pos_w[t], mo.root_quat_w[t], mo.joint_pos[t],
                                                         mo.root_lin_vel_w[t], mo.root_ang_vel_w[t], mo.joint_vel[t]),
                            max_step_reward=.1, height_limit=.25, gravity_limit=.8, softness=.05)
        wm = WorldModelLearner(dynamics, WorldModelCfg(num_batches=2, batch_size=n, horizon=4), 'cpu', compile=False)
        batch = dict(state=full_state(n * 4, g).view(n, 4, -1), action=torch.randn(n, 4, J, generator=g),
                     context=torch.zeros(n, 4, 1))
        logs = wm.update([batch, batch])
        self.assertTrue(all(torch.isfinite(v) for v in logs.values()))
        actor = Actor(rep_of.rep_state_dim, {'motion': 10}, J, latent_dim=4, hidden_dims=(16, 16))
        critic = build_mlp(rep_of.rep_state_dim + 13 + 1, (16,), 1)
        policy = PolicyLearner(actor, critic, env, PolicyCfg(batch_size=n, horizon=4), 'cpu', compile=False)
        start = dict(state=full_state(n, g), prev_action=torch.zeros(n, J), context=torch.zeros(n, 1),
                     motion_time=torch.randint(0, 49, (n,), generator=g))
        before = [p.detach().clone() for p in actor.parameters()]
        logs = policy.update([start])
        self.assertTrue(all(torch.isfinite(v) for v in logs.values()))
        self.assertTrue(any((a != b.detach()).any() for a, b in zip(before, actor.parameters())))

    def test_gae_soft_done(self):
        values, rewards = torch.zeros(2, 1), torch.ones(2, 1)
        returns = gae_returns(values, torch.ones(1), rewards, torch.tensor([[0.], [1.]]), .5, 1.)
        torch.testing.assert_close(returns, torch.tensor([[1.5], [1.]]))


if __name__ == '__main__':
    unittest.main()
