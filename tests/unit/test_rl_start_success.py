"""init_state.exclude_start_success (rl-unify S4c): RLEnv checks every reset row through the Backend (write the row, hold
its inputs for N policy steps, read the goal) and the sampler never draws a row whose goal holds on the row or within
those steps, so no episode starts with a free success (the stage set's final event row). Absent: every row, unchanged
(test_rl_backend_fleet_parity). CPU, the fleet parity scene with a backend whose goal is a function of the row written."""
import json
import unittest

import numpy as np
import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from . import test_rl_backend_fleet_parity as parity
    from .test_rl_confirm_hooks import Goal
else:
    import test_rl_backend_fleet_parity as parity
    from test_rl_confirm_hooks import Goal
WORLDS = 3   # 4 rows: the check runs in two chunks, the second one short


class RowGoal:
    """A FleetBackend whose goal holds at once in worlds written from row 2, and after .04 s (2 policy steps) in worlds
    written from row 1; always=True: in every world."""

    def __init__(self, fleet, table, always=False):
        self.inner, self.table, self.always = fleet, table, always
        for name in ('worlds', 'device', 'columns', 'control_hz', 'program', 'execution'):
            setattr(self, name, getattr(fleet, name))
        self.row = torch.full((fleet.worlds,), -1)

    def __getattr__(self, name):
        if name in ('actuation', 'layout', 'step', 'view', 'health', 'potential', 'reset_goal', 'capacity', 'close'):
            return getattr(self.inner, name)
        raise AttributeError(name)

    def write_rows(self, rows, *, worlds=None, mask=None):
        match = (rows['joint_q'][:, None, :] == self.table[None]).all(-1)
        written = match.float().argmax(1)
        if worlds is not None:
            self.row[worlds] = written
        else:
            self.row = torch.where(mask, written, self.row)
        return self.inner.write_rows(rows, worlds=worlds, mask=mask)

    def goal(self, view, time_s):
        success = (self.row == 2) | ((self.row == 1) & (time_s >= .04 - 1e-9)) | self.always
        return Goal(self.inner.goal(view, time_s), success)


class StartSuccess(parity.FleetParity):
    def env(self, steps, *, kind='sgs', always=False):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.backend import FleetBackend
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        fields, init_state = json.loads(json.dumps(parity.CASES['delta']))
        reset_set = ResetSet(self.reset_path, 'cpu')
        init_state = dict(init_state, sampler=dict(kind=kind), exclude_start_success=steps)
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=init_state,
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        table = reset_set.columns['joint_q']
        self.assertEqual(len(np.unique(table.numpy(), axis=0)), 4)
        b = RowGoal(FleetBackend(self.task, worlds=WORLDS, device='cpu', cache=self.ctx.cache), table, always)
        try:
            return RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                         worlds=WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=5,
                         backend=b)
        except Exception:
            b.close()
            raise

    def test_fleet_backend_matches_recorded_tensors(self):
        self.skipTest('the parity module runs it')

    def test_rows_that_start_in_the_goal_are_never_drawn(self):
        for steps, excluded in ((0, [2]), (1, [2]), (3, [1, 2])):
            for kind in ('sgs', 'uniform'):
                with self.subTest(steps=steps, kind=kind):
                    env = self.env(steps, kind=kind)
                    try:
                        self.assertEqual(torch.nonzero(env.start_success).flatten().tolist(), excluded)
                        drawn = set(env.state_of.tolist())
                        for _ in range(30):
                            env.step(torch.zeros((env.num_envs, env.num_actions)))
                            drawn |= set(env.state_of.tolist())
                        drawn |= set(env.sampler.sample(500).tolist())
                        self.assertEqual(drawn, {0, 1, 2, 3} - set(excluded))
                        self.assertEqual(env.sampler.probabilities()[excluded].tolist(), [0.] * len(excluded))
                        self.assertAlmostEqual(float(env.sampler.probabilities().sum()), 1., places=9)
                    finally:
                        env.close()

    def test_every_row_excluded_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'every reset row is excluded'):
            self.env(0, always=True)

    def test_contract(self):
        from ars.app.learning.ppo.runner import rl_task
        from ars.base.contracts.learning.rl_task import validate_rl_task
        fields, init_state = json.loads(json.dumps(parity.CASES['delta']))
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=init_state,
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        doc = json.loads(json.dumps(rl_task(json.loads(self.task_path.read_text()), spec, '0' * 64)))
        self.assertNotIn('exclude_start_success', validate_rl_task(doc)['init_state'])   # absent: the task hash stays
        doc['init_state']['exclude_start_success'] = 5
        self.assertEqual(validate_rl_task(doc)['init_state']['exclude_start_success'], 5)
        for bad in (-1, 1.5, True):
            doc['init_state']['exclude_start_success'] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'exclude_start_success'):
                validate_rl_task(doc)


if __name__ == '__main__':
    unittest.main()
