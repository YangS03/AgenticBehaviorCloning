"""ppo.runner save -> restore (rl-unify S3, S2 remainder): a fresh runner restored from a checkpoint holds the same
policy, optimizer (moments and bounded learning rate), observation normalisers, SGS sampler buffers, BC term schedule
and RNG states (sha256 per part), and its next iteration is bitwise the one the original runner runs from the same
point. The real rsl_rl runner on CPU, a stateless toy env (every step ends an episode)."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import time
import unittest

import numpy as np

W, OBS = 4, 3
SGS = dict(kind='sgs', H=100, t=.5, kappa=1., eps=1e-4, T=2.)


def toy_env_class():
    import torch
    from ars.app.learning.init_state.samplers import ResetSampler
    from ars.app.learning.tasks.goal.env import RLEnv

    class Env(RLEnv):
        """Rows 0..5 (two families); obs = a fixed embedding of the sampled row; success when row % 2 == 0 and the
        action is positive. Its only state is the sampler (restored) and the current rows (handed over by the test)."""

        def __init__(self):
            self.device = torch.device('cpu')
            self.num_envs, self.num_actions, self.num_obs, self.num_privileged_obs = W, 1, OBS, OBS
            self.joint_mode = 'absolute'
            self.actor_fields = ('toy.row',)
            self.reward = SimpleNamespace(terms=['joint_vel'])
            self.sampler = ResetSampler(SGS, ['trajectory', 'reaching'] * 3, seed=3, device='cpu')
            self.table = torch.linspace(-1., 1., 6 * OBS).reshape(6, OBS)
            self.state_of = self.sampler.sample(W)
            self.episode_length_buf = torch.zeros(W, dtype=torch.long)
            self.max_episode_length = 1
            self._clear_stats()

        def get_observations(self):
            obs = self.table[self.state_of]
            return obs, {'observations': {'critic': obs}}

        def step(self, actions):
            success = (self.state_of % 2 == 0) & (actions[:, 0] > 0)
            done = torch.ones(W, dtype=torch.bool)
            self.totals[0] += 1
            self.totals[1] += W
            self.totals[2] += success.sum()
            self.sampler.record_where(done, self.state_of, success)
            self.state_of = self.sampler.sample(W)
            obs = self.table[self.state_of]
            return obs, success.float() - .1 * actions[:, 0].square(), done, {'observations': {'critic': obs}}

    return Env


def bc_dataset(path):
    from ars.app.learning.ppo.bc import save_dataset
    rng = np.random.default_rng(0)
    n = 32
    obs = rng.normal(size=(n, OBS)).astype(np.float32)
    save_dataset(path, dict(obs=obs, critic_obs=obs, actions=np.tanh(obs[:, :1]).astype(np.float32),
                            outcome=np.zeros(W, np.int64), ended_at=np.ones(W, np.int64),
                            world=np.arange(n) % W, step=np.arange(n) // W, frame=np.arange(n) // W),
                 dict(max_episode_length=8))
    return path


BC = dict(epochs=3, batch=16, critic_warmup=1, anneal=4, aux_batch=8)


def make_runner(root, name, *, dataset, pretrain_actor, seed):
    import torch
    from ars.app.learning.ppo import bc
    from ars.app.learning.ppo.runner import DEFAULT_PPO, _runner_class
    torch.manual_seed(seed)
    cfg = copy.deepcopy(DEFAULT_PPO)
    cfg.update(num_steps_per_env=4, empirical_normalization=True, save_interval=1000)
    cfg['policy'].update(actor_hidden_dims=[8], critic_hidden_dims=[8])
    cfg['algorithm'].update(num_mini_batches=2, num_learning_epochs=2)
    runner = _runner_class()(toy_env_class()(), cfg, log_dir=str(root / name), device='cpu')
    runner.ars_started, runner.ars_gpu_hours, runner.ars_sampler_every = time.time(), None, 1
    runner.ars_curves = (root / f'{name}.jsonl').open('a')
    runner.ars_bc = runner.ars_state['bc'] = bc.install(runner, dataset, BC, pretrain_actor=pretrain_actor)
    return runner


def parts(runner):
    """sha256 per checkpointed part of a runner (ppo.runner.state_digest)."""
    import torch
    from ars.app.learning.ppo.runner import state_digest
    sampler = {k: v for k, v in runner.env.sampler.state_dict().items() if k != 'generator'}
    return dict(policy=state_digest(runner.alg.policy.state_dict()), optimizer=state_digest(runner.alg.optimizer.state_dict()),
                obs_normalizer=state_digest(runner.obs_normalizer.state_dict()),
                privileged_obs_normalizer=state_digest(runner.privileged_obs_normalizer.state_dict()),
                sampler=state_digest(sampler), sampler_generator=state_digest(runner.env.sampler.generator.get_state()),
                bc=state_digest(runner.ars_bc.state_dict()), torch_rng=state_digest(torch.get_rng_state()),
                learning_rate=repr(runner.alg.learning_rate))


def close(*runners):
    for r in runners:
        if getattr(r, 'writer', None) is not None:   # rsl_rl makes it in learn()
            r.writer.close()
        r.ars_curves.close()


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class ResumeDigest(unittest.TestCase):
    def test_restored_runner_continues_bitwise(self):
        import torch
        from ars.app.learning.ppo.runner import restore
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = bc_dataset(root / 'bc.npz')
            first = make_runner(root, 'first', dataset=dataset, pretrain_actor=True, seed=0)
            first.learn(num_learning_iterations=3)
            path = root / 'model.pt'
            first.save(str(path))
            saved = parts(first)
            self.assertGreater(int(first.env.sampler.state_dict()['episodes'].sum()), 0)   # buffers hold outcomes
            self.assertEqual(first.ars_bc.iteration, 3)

            second = make_runner(root, 'second', dataset=dataset, pretrain_actor=False, seed=1)
            fresh = parts(second)
            record = restore(second, path)
            self.assertTrue(record['all_match'], json.dumps(record.get('state_sha256'), default=str)[:2000])
            self.assertTrue(record['sampler_restored'])
            self.assertEqual(record['extra_state'], ['bc'])
            self.assertEqual(second.current_learning_iteration, first.current_learning_iteration + 1)
            restored = parts(second)
            for key in saved:
                with self.subTest(part=key):
                    self.assertEqual(restored[key], saved[key])
                    if key not in ('learning_rate',):
                        self.assertNotEqual(fresh[key], saved[key])   # the restore did the work, not the seed

            # one more iteration from the same point: the uninterrupted runner and the restored one agree bitwise. The
            # torch RNG is global (one per process): both start from the restored state checked above.
            first.current_learning_iteration += 1
            second.env.state_of = first.env.state_of.clone()   # the env's current rows are not trainer state
            rng = torch.get_rng_state()
            first.learn(num_learning_iterations=1)
            torch.set_rng_state(rng)
            second.learn(num_learning_iterations=1)
            for (k, a), b in zip(first.alg.policy.state_dict().items(), second.alg.policy.state_dict().values()):
                self.assertTrue(torch.equal(a, b), k)
            self.assertEqual(parts(first), parts(second))
            close(first, second)


if __name__ == '__main__':
    unittest.main()
