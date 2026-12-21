"""BC warm start (ars.app.learning.ppo.bc): action labels per joint mode against the env's own joint_target map and
the control stack's interpolation (exact replay of a recorded joint_target stream), dataset columns, pretraining (std
kept), and the PPO BC term (critic warm-up, annealed weight). CPU only, no physics: the env is a stand-in with the
fields the maps read; the interpolation is the real JointSetpoints on a plain ctrl array."""
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ars.app.learning.ppo import bc
from ars.app.learning.tasks.goal.env import RLEnv
from ars.base.contracts.learning.reset_set import COLUMNS, StateLayout
from ars.world.physics.control.actions import joint_step, range_reference
from ars.world.physics.control.ik import DifferentialIK

SUBSTEPS, CONTROL_HZ, DECIMATION = 6, 100., 2


def stand_in(mode, arms=6, worlds=5, seed=0, gripper=False):
    """An RLEnv with the action fields of ``mode`` (gripper: one extra channel), no physics."""
    g = torch.Generator().manual_seed(seed)
    env = RLEnv.__new__(RLEnv)
    env.joint_mode, env.arm_actions = mode, 6 if mode == 'ee_delta' else arms
    env.arm_ch = torch.arange(arms)
    env.grip_ch = torch.tensor([arms]) if gripper else torch.zeros(0, dtype=torch.long)
    env.grip = env.grip_ch
    env.arm_range = torch.tensor([[-3., 3.]] * arms)
    if gripper:
        env.grip_range = torch.tensor([[0., .04]])
        env.grip_ref, env.grip_half = range_reference(env.grip_range[:, 0], env.grip_range[:, 1])
        env.grip_step = joint_step(torch.tensor([.05]), DECIMATION / CONTROL_HZ)   # the gripper channel's speed below
    env.scale = torch.full((arms,), .5)
    env.joint_step = joint_step(torch.full((arms,), .6), DECIMATION / CONTROL_HZ)
    target = torch.randn((worlds, arms + int(gripper)), generator=g) * .3
    if gripper:
        target[:, arms] = .02
    env.setpoints = SimpleNamespace(target=target)
    env.q_ref = target[:, :arms] + .05 * torch.randn((worlds, arms), generator=g)
    view = {'joint_q': target[:, :arms] + .01 * torch.randn((worlds, arms), generator=g)}
    env.backend = SimpleNamespace(view=lambda: view)
    if mode == 'ee_delta':
        ik = DifferentialIK.__new__(DifferentialIK)
        jac = torch.randn((worlds, 6, arms), generator=g) + 2 * torch.eye(6)
        ik.jacobian, ik._view, ik.coords = (lambda v: jac), (lambda joint_q, arm: None), torch.arange(arms)
        half = math.radians(30) / 2
        ik.mount = torch.tensor([0., 0., math.sin(half), math.cos(half)])
        ik.damping, ik.lower, ik.upper = .01, torch.full((arms,), -3.), torch.full((arms,), 3.)
        env.ee_delta, env.ee_clip = ik, False
        env.ee_scale = torch.tensor([.02, .02, .02, .1, .1, .1])
    return env, view


class ArmActionTest(unittest.TestCase):
    def test_label_reproduces_reachable_commands_in_every_mode(self):
        for mode in ('ee_delta', 'delta', 'absolute'):
            env, view = stand_in(mode)
            g = torch.Generator().manual_seed(1)
            old = env.setpoints.target[:, :6]
            desired = old + .004 * torch.randn((5, 6), generator=g)   # within one period at the speed limit
            action, achieved = bc.arm_action(env, desired, view)
            torch.testing.assert_close(achieved, desired, atol=1e-5, rtol=0, msg=mode)
            replay = env._joint_target(action, env.setpoints.target)[:, env.arm_ch]
            torch.testing.assert_close(bc._project(env, old, replay), desired, atol=1e-5, rtol=0, msg=mode)

    def test_out_of_reach_commands_give_the_feasible_action(self):
        env, view = stand_in('ee_delta')
        old = env.setpoints.target[:, :6]
        desired = old + .5     # far beyond one period at the speed limit
        action, achieved = bc.arm_action(env, desired, view)
        self.assertGreater(float((achieved - desired).abs().max()), .1)
        replay = env._joint_target(action, env.setpoints.target)[:, env.arm_ch]
        torch.testing.assert_close(bc._project(env, old, replay), achieved, atol=1e-5, rtol=0)
        self.assertLessEqual(float((achieved - old).abs().max()), float(env.joint_step.max()) + 1e-6)


class WaypointLabelTest(unittest.TestCase):
    """Exact BC labels (base.contracts.robots.control): an expert's recorded joint_target stream, labelled with
    bc.waypoint_actions and replayed through the RL action map and the same interpolation, gives the same stream."""

    def run_stream(self, setpoints, commands):
        recorded = []
        for command in commands:
            setpoints.set(command, steps=DECIMATION * SUBSTEPS)
            recorded.append(setpoints.target.clone())
            for _ in range(DECIMATION * SUBSTEPS):
                setpoints.before_substep()
        return recorded

    def test_replay_reproduces_the_recorded_joint_targets(self):
        import warp as wp
        from ars.world.physics.control.setpoints import JointSetpoints
        worlds, arms = 4, 6
        for mode in ('delta', 'absolute'):
            env, _ = stand_in(mode, arms=arms, worlds=worlds, gripper=True)
            g = torch.Generator().manual_seed(3)
            speed = np.r_[np.full(arms, .6), .05].astype(np.float32)   # the gripper channel: its own speed
            start = env.setpoints.target.clone()

            def fresh():
                ctrl = wp.array(start.reshape(-1).numpy(), dtype=float, device='cpu')
                index = np.arange(worlds * (arms + 1)).reshape(worlds, arms + 1)
                lower, upper = np.r_[np.full(arms, -3.), 0.], np.r_[np.full(arms, 3.), .04]
                return JointSetpoints(ctrl, index, speed, speed / .05, lower, upper, 1. / (CONTROL_HZ * SUBSTEPS))

            # The expert: arbitrary waypoints, some beyond one period at the speed limit (projected), inside the
            # absolute action's reach, and open/close gripper commands.
            commands = []
            for k in range(12):
                arm = env.q_ref + env.scale * (2 * torch.rand((worlds, arms), generator=g) - 1) * .9
                grip = torch.where(torch.rand((worlds, 1), generator=g) > .5, 0., .04)
                commands.append(torch.cat((arm, grip), 1))
            expert = fresh()
            recorded = self.run_stream(expert, commands)
            previous = [start] + recorded[:-1]
            labels = [bc.waypoint_actions(env, p, t) for p, t in zip(previous, recorded)]
            # full-speed steps label +-1 up to float32 rounding of the waypoint (the replay clamps)
            self.assertTrue(all(float(a.abs().max()) <= 1. + 1e-4 for a in labels), mode)
            replay = fresh()
            for label, target in zip(labels, recorded):
                env.setpoints = SimpleNamespace(target=replay.target.clone())
                replay.set(env._joint_target(label, env.setpoints.target), steps=DECIMATION * SUBSTEPS)
                again = replay.target
                self.assertLessEqual(float((again - target).abs().max()), 1e-6, mode)
                for _ in range(DECIMATION * SUBSTEPS):
                    replay.before_substep()


class DatasetTest(unittest.TestCase):
    def test_split_columns_matches_the_reset_layout(self):
        layout = StateLayout(bodies=2, coords=3, dofs=2, actuators=1)
        row = np.arange(layout.row_width, dtype=np.float32)
        cols = bc.split_columns(np.stack([row, row + 1]), layout, 'cpu')
        self.assertEqual(tuple(cols['body_q'].shape), (2, 2, 7))
        self.assertEqual(tuple(cols['body_qd'].shape), (2, 2, 6))
        self.assertEqual(tuple(cols['ctrl'].shape), (2, 1))
        self.assertEqual(float(cols['ctrl'][0, 0]), layout.row_width - 1.)
        self.assertEqual([c for c, _, _ in COLUMNS][-1], 'ctrl')

    @staticmethod
    def replay():
        """4 worlds x 4 steps: success, expert end, timeout (pointer stops after step 1), abnormal (ended at step 2)."""
        world, step = np.tile(np.arange(4), 4), np.repeat(np.arange(4), 4)
        frame = np.stack([[0, 5, 9, 9], [0, 4, 8, 12], [0, 3, 6, 6], [0, 2, 4, 6]], 1).reshape(-1)  # (step, world)
        return dict(world=world, step=step, frame=frame, outcome=np.array([0, 2, 1, 1]), ended_at=np.array([4, 4, 4, 2]))

    def test_keep_mask(self):
        arrays = self.replay()
        self.assertEqual(list(bc.world_kinds(arrays, 4)), ['success', 'expert_end', 'timeout', 'abnormal'])
        kept = bc.keep_mask(arrays, 'success,expert_end,timeout', 4)
        pairs = sorted(zip(arrays['world'][kept].tolist(), arrays['step'][kept].tolist()))
        self.assertEqual(pairs, [(0, s) for s in range(4)] + [(1, s) for s in range(4)] + [(2, 0), (2, 1)])
        self.assertEqual(int(bc.keep_mask(arrays, ['success'], 4).sum()), 4)
        with self.assertRaises(ValueError):
            bc.keep_mask(arrays, 'drift', 4)

    def test_dataset_round_trip(self):
        arrays = self.replay()
        n = len(arrays['world'])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bc.npz'
            bc.save_dataset(path, dict(arrays, obs=np.ones((n, 4), np.float32), actions=np.zeros((n, 2), np.float32),
                                       critic_obs=np.ones((n, 5), np.float32)),
                            dict(actor_fields=['joints.q'], max_episode_length=4))
            obs, actions, meta, critic = bc.load_dataset(path, 'cpu')
        self.assertEqual(tuple(obs.shape), (10, 4))
        self.assertEqual(tuple(critic.shape), (10, 5))
        self.assertEqual(meta, dict(actor_fields=['joints.q'], max_episode_length=4, pairs_total=16, pairs_kept=10))


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class PretrainTest(unittest.TestCase):
    def policy(self):
        from ars.app.learning.ppo.policy import HeteroscedasticActorCritic
        torch.manual_seed(0)
        return HeteroscedasticActorCritic(8, 8, 3, min_action_std=1e-3, max_action_std=1., init_noise_std=1.,
                                          actor_hidden_dims=[32, 32], critic_hidden_dims=[32, 32])

    def data(self, n=2048):
        g = torch.Generator().manual_seed(2)
        obs = torch.randn((n, 8), generator=g) * 3 + 1
        actions = torch.tanh(obs[:, :3] / 3) + .1 * obs[:, 3:6] / 3
        return obs, actions

    def test_pretrain_fits_the_mean_and_keeps_the_std(self):
        from rsl_rl.modules import EmpiricalNormalization
        policy, normalizer = self.policy(), EmpiricalNormalization(shape=[8])
        obs, actions = self.data()
        report = bc.pretrain(policy, normalizer, obs, actions, epochs=40, batch=256, lr=1e-3, seed=0)
        self.assertLess(report['loss_last'], .1 * report['loss_first'])
        self.assertGreater(min(report['r2_per_action']), .9)
        torch.testing.assert_close(torch.tensor(report['std_after']), torch.ones(3))
        torch.testing.assert_close(normalizer.mean, obs.mean(0))
        self.assertEqual(int(normalizer.count), len(obs))
        self.assertEqual(float(policy.actor[-1].weight[3:].abs().max()), 0.)

    def test_term_warmup_and_annealing(self):
        from rsl_rl.modules import EmpiricalNormalization
        policy, normalizer = self.policy(), EmpiricalNormalization(shape=[8])
        obs, actions = self.data(512)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        alg = SimpleNamespace(policy=policy, optimizer=optimizer, learning_rate=3e-4, max_grad_norm=1.)

        def update():   # one PPO-like minibatch: a loss on actor and critic
            x = obs[:64]
            loss = policy.actor(x).square().mean() + policy.critic(x).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        alg.update = update
        runner = SimpleNamespace(alg=alg, obs_normalizer=normalizer)
        term = bc.BCTerm(runner, obs, actions, lam0=1., critic_warmup=2, anneal=4, aux_batch=64, seed=0)
        actor = lambda: [p.detach().clone() for n, p in policy.named_parameters() if not n.startswith('critic')]
        critic = lambda: [p.detach().clone() for n, p in policy.named_parameters() if n.startswith('critic')]
        weights = []
        for it in range(8):
            a0, c0 = actor(), critic()
            optimizer.param_groups[0]['lr'] = alg.learning_rate = 1e-2 if it < 2 else alg.learning_rate
            weights.append(term.weight())
            alg.update()
            self.assertTrue(any(not torch.equal(x, y) for x, y in zip(c0, critic())))
            if it < 2:   # warm-up: the actor's own loss is dropped, only the BC loss moves it (std rows untouched)
                self.assertEqual(float(policy.actor[-1].weight[3:].abs().max()), 0.)
        self.assertEqual(weights, [1., 1., 1., .75, .5, .25, 0., 0.])
        self.assertEqual(alg.learning_rate, 3e-4)   # reset to the configured rate after the warm-up
        self.assertEqual([r['warmup'] for r in term.log], [True, True] + [False] * 6)
        self.assertIsNone(term.log[-1]['bc_loss'])

    def term(self):
        from rsl_rl.modules import EmpiricalNormalization
        policy, normalizer = self.policy(), EmpiricalNormalization(shape=[8])
        obs, actions = self.data(512)
        bc.set_normalizer(normalizer, obs)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
        alg = SimpleNamespace(policy=policy, optimizer=optimizer, learning_rate=3e-4, max_grad_norm=1.)

        def update():   # one PPO-like minibatch with a critic loss
            optimizer.zero_grad()
            policy.critic(obs[:64]).square().mean().backward()
            optimizer.step()

        alg.update = update
        runner = SimpleNamespace(alg=alg, obs_normalizer=normalizer)
        bc.BCTerm(runner, obs, actions, lam0=1., critic_warmup=0, anneal=2, aux_batch=64, seed=0)
        return alg, normalizer, len(obs)

    def test_normalizer_learns_from_rollouts(self):
        rollout = torch.randn((256, 8)) * 5 - 3
        _, normalizer, n = self.term()
        normalizer(rollout)
        self.assertEqual(int(normalizer.count), n + len(rollout))

    def test_skipped_minibatch_gets_no_bc_step(self):
        alg, _, _ = self.term()
        before = [p.detach().clone() for p in alg.policy.parameters()]
        alg.optimizer.zero_grad(set_to_none=True)   # the trainer's guard dropped every gradient of this minibatch
        alg.optimizer.step()
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, alg.policy.parameters())))
        self.assertTrue(all(p.grad is None for p in alg.policy.parameters()))
        actor = [p.detach().clone() for p in alg.policy.actor.parameters()]
        alg.update()                              # a normal minibatch still gets the BC gradient on the actor
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(actor, alg.policy.actor.parameters())))


class TrainOptionTest(unittest.TestCase):
    def test_train_cli_takes_the_bc_options(self):
        """BC warm start is an ``ars train`` option (src runner.train(bc=...)), not a playground patch."""
        import contextlib
        import io
        from ars.front.cli.main import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            main(['train', '--help'])
        self.assertIn('--init-bc', out.getvalue())
        self.assertIn('--bc-config', out.getvalue())


if __name__ == '__main__':
    unittest.main()
