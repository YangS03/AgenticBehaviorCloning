"""PPO run length: CLI values within the rl-task budget, the GPU-hour stop, and unlimited runs ended by a signal."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import unittest

from ars.app.learning.ppo.runner import _limits


class Limits(unittest.TestCase):
    def test_finite_budget_unchanged(self):
        budget = dict(iterations=100, gpu_hours=1., worlds=64)
        self.assertEqual(_limits(budget), (64, 100))
        self.assertEqual(_limits(budget, 8, 10), (8, 10))
        for worlds, iterations in ((65, None), (None, 101)):
            with self.assertRaisesRegex(ValueError, 'exceed the rl-task budget'):
                _limits(budget, worlds, iterations)

    def test_unlimited_iterations(self):
        budget = dict(iterations=None, gpu_hours=None, worlds=64)
        self.assertEqual(_limits(budget), (64, None))
        self.assertEqual(_limits(budget, None, 50_000), (64, 50_000))


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class Stops(unittest.TestCase):
    """The real runner on CPU with deterministic transitions (MJCF fleets require CUDA)."""

    def run_learn(self, gpu_hours, iterations, hours_ago=0., stop_after_steps=None):
        from types import SimpleNamespace
        import torch
        from ars.app.learning.ppo.runner import DEFAULT_PPO, _runner_class, _stop_signals
        from ars.app.learning.init_state.samplers import ResetSampler
        from ars.app.learning.tasks.goal.env import RLEnv

        class Env(RLEnv):
            def __init__(self):
                self.device = torch.device('cpu')
                self.num_envs, self.num_actions, self.num_obs = 2, 1, 1
                self.joint_mode = 'absolute'
                self.reward = SimpleNamespace(terms=['joint_vel'])
                self.sampler = ResetSampler(dict(kind='uniform'), ['trajectory'] * 2, seed=3, device='cpu',
                                            provenance=[dict(trajectory_id='test', tau=0.3)] * 2)
                self.state_of = self.sampler.sample(2)
                self.episode_length_buf = torch.zeros(2, dtype=torch.long)
                self.max_episode_length = 2
                self.steps = 0
                self._clear_stats()

            def get_observations(self):
                return self.state_of[:, None].float(), {'observations': {}}

            def step(self, actions):
                self.steps += 1
                if self.steps == stop_after_steps:
                    os.kill(os.getpid(), signal.SIGTERM)
                self.episode_length_buf += 1
                done = self.episode_length_buf == 2
                self.totals[0] += 1
                self.totals[1] += done.sum()
                won = done & torch.tensor([True, False])
                self.state_totals.index_add_(0, self.state_of, torch.stack((done, won), 1).long())
                self.episode_length_buf[done] = 0
                return self.state_of[:, None].float(), torch.zeros(2), done, {'observations': {}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = copy.deepcopy(DEFAULT_PPO)
            cfg.update(num_steps_per_env=4, empirical_normalization=False)
            cfg['policy'].update(actor_hidden_dims=[8], critic_hidden_dims=[8])
            cfg['algorithm'].update(num_mini_batches=1, num_learning_epochs=1)
            runner = _runner_class()(Env(), cfg, log_dir=str(root / 'logs'), device='cpu')
            runner.ars_started, runner.ars_gpu_hours, runner.ars_sampler_every = time.time() - hours_ago * 3600, gpu_hours, 10
            stopped = None
            try:
                with (root / 'curves.jsonl').open('w') as runner.ars_curves, _stop_signals():
                    runner.learn(num_learning_iterations=iterations)
            except Exception as exc:
                stopped = type(exc).__name__
            finally:
                runner.writer.close()
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            rows = [json.loads(line) for line in (root / 'curves.jsonl').read_text().splitlines()]
            events = EventAccumulator(str(root / 'logs')).Reload()
            self.assertEqual([(e.step, e.value) for e in events.Scalars('train_sr_bin/06')],
                             [(row['iteration'], 0.5) for row in rows])
            return stopped, len(rows)

    def test_finite_gpu_hours_stops_after_crossing_iteration(self):
        self.assertEqual(self.run_learn(1., 5, hours_ago=2.), ('_Budget', 1))
        self.assertEqual(self.run_learn(1., 3), (None, 3))

    def test_unlimited_gpu_hours_never_stops_on_time(self):
        self.assertEqual(self.run_learn(None, 3, hours_ago=1e4), (None, 3))

    def test_unlimited_iterations_run_until_signal(self):
        from ars.app.learning.ppo.runner import UNLIMITED
        stopped, lines = self.run_learn(None, UNLIMITED, hours_ago=1e4, stop_after_steps=4 * 7 + 2)
        self.assertEqual((stopped, lines), ('_Stop', 7))


if __name__ == '__main__':
    unittest.main()
