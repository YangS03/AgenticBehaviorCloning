"""A backend's deferred success check through RLEnv (rl-unify S4c): Backend.candidates(view) and Backend.confirm(worlds),
every confirm_every policy steps, at most confirm_slots worlds chosen by ConfirmQueue. A candidate whose check passes
succeeds on that step (done, success, sampler record); a failed check does not count and the world stays queued; the
queue's fair order picks the worlds (ending ones first, then the least recently tested). Without the hooks nothing
changes: test_rl_backend_fleet_parity stays bitwise. CPU, the fleet parity scene, 4 worlds."""
import json
import unittest

import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from . import test_rl_backend_fleet_parity as parity
else:
    import test_rl_backend_fleet_parity as parity
WORLDS = 4


class Goal:
    """The fleet goal with success replaced (the confirm gate is what is under test, not the goal)."""

    def __init__(self, goal, success):
        self.goal, self.success = goal, success

    def __getattr__(self, name):
        return getattr(self.goal, name)


class Checked:
    """A FleetBackend with a success check: candidates and goal success = self.candidate (set by the test); the check
    passes where self.verdict is True and logs the worlds it was asked about."""
    confirm_slots, confirm_every = 1, 2

    def __init__(self, fleet):
        self.inner = fleet
        for name in ('worlds', 'device', 'columns', 'control_hz', 'program', 'execution'):
            setattr(self, name, getattr(fleet, name))
        self.candidate = torch.zeros(fleet.worlds, dtype=torch.bool)
        self.verdict = torch.zeros(fleet.worlds, dtype=torch.bool)
        self.calls = []

    def __getattr__(self, name):
        if name in ('actuation', 'layout', 'step', 'write_rows', 'view', 'health', 'potential', 'reset_goal',
                    'capacity', 'close'):
            return getattr(self.inner, name)
        raise AttributeError(name)

    def goal(self, view, time_s):
        return Goal(self.inner.goal(view, time_s), self.candidate.clone())

    def candidates(self, view):
        return self.candidate.clone()

    def confirm(self, worlds):
        self.calls.append(worlds.tolist())
        return self.verdict[worlds]


class ConfirmHooks(parity.FleetParity):
    def env(self, backend=Checked):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.backend import FleetBackend
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        fields, init_state = json.loads(json.dumps(parity.CASES['delta']))
        fields['horizon_steps'] = 40
        reset_set = ResetSet(self.reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=dict(init_state),
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        b = backend(FleetBackend(self.task, worlds=WORLDS, device='cpu', cache=self.ctx.cache))
        try:
            return RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                         worlds=WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=5,
                         backend=b)
        except Exception:
            b.close()
            raise

    def steps(self, env, n):
        out = []
        for _ in range(n):
            _, reward, done, extras = env.step(torch.zeros((env.num_envs, env.num_actions)))
            out.append((done.clone(), extras['success'].clone(), extras['time_outs'].clone()))
        return out

    def test_fleet_backend_matches_recorded_tensors(self):
        self.skipTest('the parity module runs it')

    def test_a_confirmed_candidate_succeeds(self):
        env = self.env()
        b = env.backend
        try:
            b.candidate[1] = b.verdict[1] = True
            (done1, success1, _), (done2, success2, timeout2) = self.steps(env, 2)
            self.assertFalse(success1.any())             # no check on the first policy step: the goal does not count
            self.assertFalse(done1.any())
            self.assertEqual(b.calls, [[1]])
            self.assertEqual(success2.tolist(), [False, True, False, False])
            self.assertEqual(done2.tolist(), [False, True, False, False])   # terminate_on_success, not a time-out
            self.assertFalse(timeout2.any())
            stats = env.pop_stats()
            self.assertEqual((stats['episodes'], stats['success_rate']), (1, 1.))
        finally:
            env.close()

    def test_a_failed_check_does_not_count(self):
        env = self.env()
        b = env.backend
        try:
            b.candidate[2] = True                         # verdict False
            result = self.steps(env, 4)
            self.assertFalse(any(success.any() or done.any() for done, success, _ in result))
            self.assertEqual(b.calls, [[2], [2]])         # still queued, tested again at the next check
        finally:
            env.close()

    def test_fair_order(self):
        env = self.env()
        b = env.backend
        try:
            b.candidate[[0, 3]] = True                    # verdict False: both stay queued
            self.steps(env, 6)
            self.assertEqual(b.calls, [[0], [3], [0]])    # the tested world goes to the back: no index bias
            env.limit[0] = env.steps[0] + 2 * env.decimation   # world 0 (tested last) now times out at the next check
            self.steps(env, 2)
            self.assertEqual(b.calls[-1], [0])            # ending worlds first
        finally:
            env.close()

    def test_both_hooks_or_none(self):
        class Half(Checked):
            confirm = None
        with self.assertRaisesRegex(ValueError, r'needs both candidates\(view\) and confirm\(worlds\)'):
            self.env(Half)


if __name__ == '__main__':
    unittest.main()
