"""Automatic MuJoCo-Warp capacities for RL (ars.app.learning.ppo.capacity): sizing, the growth trigger, the capacity override
and the checkpoint round-trip of a capacity rebuild. CPU only; hand-built models and a stand-in env."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np

from ars.app.learning.ppo import capacity
from ars.world.physics.core import assembly


class Array:
    def __init__(self, values):
        self.values = np.asarray(values)

    def numpy(self):
        return self.values


def model(worlds, dofs, condim=(3,), equalities=(), tendons=0, shapes=100):
    """As test_constraint_rows: `shapes` colliding shapes on one free body in world 0."""
    import newton
    attrs = SimpleNamespace(condim=Array(condim), equality_constraint_type=Array(equalities))
    return SimpleNamespace(world_count=worlds, joint_dof_count=dofs, mujoco=attrs, custom_frequency_counts={"mujoco:tendon": tendons},
                           body_count=1, joint_count=1, joint_parent=Array([-1]), joint_child=Array([0]),
                           joint_type=Array([int(newton.JointType.FREE)]), shape_count=shapes, shape_body=Array([0] * shapes),
                           shape_flags=Array([int(newton.ShapeFlags.COLLIDE_SHAPES)] * shapes), shape_world=Array([0] * shapes))


def config(njmax=1024, nconmax=256):
    return SimpleNamespace(mujoco_njmax=njmax, mujoco_nconmax=nconmax, solver_options=None)


def counts(rows=0, contacts=0, steps=1000, njmax=1000, njmax_bound=5000, nconmax=100, nconmax_bound=400):
    return dict(row_overflow_steps=rows, contact_overflow_steps=contacts, world_steps=steps, njmax=njmax,
                njmax_bound=njmax_bound, nconmax=nconmax, nconmax_bound=nconmax_bound)


class Sizing(unittest.TestCase):
    def test_size_is_peak_times_margin_between_floor_and_bound(self):
        self.assertEqual(capacity.size(2795, margin=1.5, floor=256, bound=10_000), 4193)
        self.assertEqual(capacity.size(40, margin=1.5, floor=256, bound=10_000), 256)
        self.assertEqual(capacity.size(9000, margin=1.5, floor=256, bound=10_000), 10_000)

    def test_grow_by_factor_up_to_bound(self):
        self.assertEqual(capacity.grow(1000, factor=1.5, bound=5000), 1500)
        self.assertEqual(capacity.grow(4000, factor=1.5, bound=5000), 5000)
        self.assertEqual(capacity.grow(5000, factor=1.5, bound=5000), 5000)
        self.assertEqual(capacity.grow(1, factor=1.1, bound=10), 2)   # always moves while below the bound

    def test_options(self):
        self.assertEqual(capacity.Options.parse(None), capacity.Options())
        self.assertEqual(capacity.Options.parse(dict(mode='grow', njmax=512)).njmax, 512)
        for bad in (dict(mode='large'), dict(margin=.9), dict(factor=1.), dict(consecutive=0)):
            with self.assertRaises(ValueError):
                capacity.Options(**bad)


class Trigger(unittest.TestCase):
    def test_single_overflowed_step_never_grows(self):
        trigger = capacity.Trigger(consecutive=2, rate=1e-4)
        self.assertEqual(trigger.update(counts(rows=1, steps=10)), {})   # rate 0.1, but one world-step
        self.assertEqual(trigger.update(counts()), {})                    # streak broken
        self.assertEqual(trigger.update(counts(contacts=1, steps=10)), {})

    def test_consecutive_iterations(self):
        trigger = capacity.Trigger(consecutive=2, rate=1e-4)
        self.assertEqual(trigger.update(counts(rows=1, steps=100_000)), {})
        self.assertEqual(list(trigger.update(counts(rows=1, steps=100_000))), ['rows'])
        trigger.reset(['rows'])
        self.assertEqual(trigger.update(counts(rows=1, steps=100_000)), {})

    def test_rate(self):
        trigger = capacity.Trigger(consecutive=5, rate=1e-4)
        self.assertEqual(trigger.update(counts(rows=5, steps=100_000)), {})    # 5e-5
        trigger.reset(['rows'])
        self.assertEqual(list(trigger.update(counts(rows=10, contacts=20, steps=100_000))), ['rows', 'contacts'])

    def test_kind_at_bound_is_not_grown(self):
        trigger = capacity.Trigger(consecutive=1, rate=1e-4)
        grown = trigger.update(counts(rows=50, contacts=50, njmax=5000, njmax_bound=5000))
        self.assertEqual((list(grown), trigger.at_bound), (['contacts'], {'rows'}))

    def test_state_round_trip(self):
        trigger = capacity.Trigger(consecutive=3)
        trigger.update(counts(rows=1, steps=100_000))
        other = capacity.Trigger(consecutive=3)
        other.load_state_dict(copy.deepcopy(trigger.state_dict()))
        self.assertEqual(other.streak, trigger.streak)


class Override(unittest.TestCase):
    def test_overridden_contacts_drive_the_row_bound(self):
        # 4 worlds, 20 dofs, a weld and a tendon each, condim 6; declared share 100 contacts -> rows of 400 contacts.
        m, c = model(4, 80, condim=(3, 6), equalities=[1] * 4, tendons=4), config(nconmax=100)
        self.assertEqual(assembly.mujoco_capacity(m, c)[:2], (6 * 400 + 68, 100))
        with assembly.capacity_override(nconmax=300):   # the row bound follows the overridden share (8 x 100 shapes)
            self.assertEqual(assembly.mujoco_capacity(m, c)[:2], (6 * 800 + 68, 300))
        with assembly.capacity_override(njmax=700, nconmax='bound'):
            njmax, nconmax, source = assembly.mujoco_capacity(m, c)
        self.assertEqual((njmax, nconmax, source), (700, 800, dict(njmax='override', nconmax='override')))
        self.assertEqual(assembly.LAST_CAPACITY['njmax_bound'], 6 * 800 + 68)
        self.assertEqual(assembly.mujoco_capacity(m, c)[:2], (6 * 400 + 68, 100))   # restored on exit

    def test_report(self):
        m, c = model(4, 80, condim=(6,)), config(nconmax=100)
        report = assembly.capacity_report(m, c, nconmax=200)
        self.assertEqual((report['nconmax'], report['njmax'], report['njmax_bound']), (200, 6 * 800 + 60, 6 * 800 + 60))


class ProbeRows(unittest.TestCase):
    def reset_set(self):
        index = [dict(family='expert', provenance=dict(trajectory_id=f'T{k // 4}', t_s=float(k % 4), tau=(k % 4) / 3))
                 for k in range(8)]
        index += [dict(family='expert', provenance=dict(trajectory_id='T0', t_s=1., tau=1 / 3, rung=1)),
                  dict(family='lifted', provenance={})]
        return SimpleNamespace(manifest=dict(index=index))

    def test_stratified_rows_cover_every_family(self):
        rows, order = capacity.stratified_rows(self.reset_set(), 5)
        self.assertEqual(len(order), 10)
        families = {self.reset_set().manifest['index'][i]['family'] for i in rows}
        self.assertEqual(families, {'expert', 'lifted'})

    def test_expert_successor_is_the_next_row_of_the_same_trajectory(self):
        nxt, t = capacity.expert_successors(self.reset_set())
        self.assertEqual(nxt.tolist(), [1, 2, 3, 3, 5, 6, 7, 7, 8, 9])
        self.assertEqual(t[:4].tolist(), [0., 1., 2., 3.])


@unittest.skipUnless(importlib.util.find_spec('rsl_rl'), 'rsl_rl not installed')
class Rebuild(unittest.TestCase):
    """The real runner on CPU: an overflowing iteration pair raises _Capacity at the next iteration; the checkpoint it
    saves restores policy, optimizer, sampler and extra state into a fresh runner that continues the iteration count."""

    def test_capacity_checkpoint_round_trip(self):
        import torch
        from ars.app.learning.init_state.samplers import ResetSampler
        from ars.app.learning.ppo.runner import DEFAULT_PPO, _Capacity, _runner_class, restore
        from ars.app.learning.tasks.goal.env import RLEnv

        class Env(RLEnv):
            def __init__(self, overflow):
                self.device = torch.device('cpu')
                self.num_envs, self.num_actions, self.num_obs = 2, 1, 1
                self.joint_mode = 'absolute'
                self.reward = SimpleNamespace(terms=['joint_vel'])
                self.sampler = ResetSampler(dict(kind='uniform'), ['trajectory'] * 2, seed=3, device='cpu')
                self.state_of = self.sampler.sample(2)
                self.episode_length_buf = torch.zeros(2, dtype=torch.long)
                self.max_episode_length = 2
                self.overflow = overflow
                self.capacity = counts()
                self._clear_stats()

            def get_observations(self):
                return self.state_of[:, None].float(), {'observations': {}}

            def step(self, actions):
                self.episode_length_buf += 1
                done = self.episode_length_buf == 2
                self.totals[0] += 1
                self.totals[1] += done.sum()
                self.episode_length_buf[done] = 0
                self.state_of = self.sampler.sample(2)   # advances the sampler generator
                return self.state_of[:, None].float(), torch.zeros(2), done, {'observations': {}}

            def pop_capacity(self):
                return counts(rows=self.overflow, steps=8)

        cfg = copy.deepcopy(DEFAULT_PPO)
        cfg.update(num_steps_per_env=4, empirical_normalization=True, save_interval=1000)
        cfg['policy'].update(actor_hidden_dims=[8], critic_hidden_dims=[8])
        cfg['algorithm'].update(num_mini_batches=1, num_learning_epochs=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def make(overflow):
                runner = _runner_class()(Env(overflow), copy.deepcopy(cfg), log_dir=str(root / 'rsl_rl'), device='cpu')
                runner.ars_started, runner.ars_gpu_hours, runner.ars_sampler_every = time.time(), None, 10
                runner.ars_curves = (root / 'curves.jsonl').open('a')
                runner.ars_trigger = capacity.Trigger(consecutive=2, rate=1.)
                runner.ars_state['trigger'] = runner.ars_trigger
                return runner

            first = make(overflow=1)
            with self.assertRaises(_Capacity) as raised:
                first.learn(num_learning_iterations=10)
            self.assertEqual(list(raised.exception.args[0]), ['rows'])
            it = first.current_learning_iteration
            self.assertEqual(it, 1)   # iterations 0 and 1 overflowed; iteration 2 never acted
            path = root / 'rsl_rl' / f'model_{it}.pt'
            first.save(str(path))
            sampler = {k: v.clone() for k, v in first.env.sampler.state_dict().items()}
            policy = {k: v.clone() for k, v in first.alg.policy.state_dict().items()}
            first.writer.close()
            first.ars_curves.close()

            second = make(overflow=0)
            record = restore(second, path)
            self.assertTrue(record['all_match'])
            self.assertEqual((record['first_iteration'], second.current_learning_iteration), (2, 2))
            self.assertEqual(record['extra_state'], ['trigger'])
            self.assertTrue(record['sampler_restored'])
            for k, v in second.env.sampler.state_dict().items():
                self.assertTrue(torch.equal(v, sampler[k]), k)
            for k, v in second.alg.policy.state_dict().items():
                self.assertTrue(torch.equal(v, policy[k]), k)
            self.assertEqual(second.ars_trigger.streak['rows'], 2)
            second.ars_trigger.reset(['rows'])
            second.learn(num_learning_iterations=2)
            second.writer.close()
            second.ars_curves.close()
            lines = [json.loads(line) for line in (root / 'curves.jsonl').read_text().splitlines()]
            self.assertEqual([line['iteration'] for line in lines], [0, 1, 2, 3])
            self.assertEqual([line['capacity']['row_overflow_steps'] for line in lines], [1, 1, 0, 0])


if __name__ == '__main__':
    unittest.main()
