"""RLEnv on a backend without an ARS world execution (rl-unify S4b): what the shell drives and reads of the robot comes
from Backend.actuation, task observation fields from Backend.fields. A backend that hides its FleetBackend's execution
and adds one field gives the same observations, rewards and resets as the FleetBackend itself, plus that field; features
that need an ARS execution refuse it by name; a backend field may not shadow a shared one. CPU, the fleet parity scene."""
import json
import unittest

import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from . import test_rl_backend_fleet_parity as parity
else:
    import test_rl_backend_fleet_parity as parity
CASES, WORLDS, trace = parity.CASES, parity.WORLDS, parity.trace   # the class itself stays out of this module's tests


class Bare:
    """A FleetBackend seen only through the Backend protocol (no execution, no fleet), plus a 'cube.height' field."""

    def __init__(self, fleet, fields=None):
        self.inner = fleet
        for name in ('worlds', 'device', 'columns', 'control_hz', 'program'):
            setattr(self, name, getattr(fleet, name))
        cube = fleet.execution.snapshots()[0]['body_names'].index('cube')
        self._fields = fields or {'cube.height': ('world', lambda view: view['body_q'][:, cube, 2:3])}

    def __getattr__(self, name):
        if name in ('actuation', 'layout', 'step', 'write_rows', 'view', 'health', 'goal', 'potential', 'reset_goal',
                    'capacity', 'close'):
            return getattr(self.inner, name)
        raise AttributeError(name)

    def fields(self):
        return self._fields


class BackendHooks(parity.FleetParity):
    def env(self, name, *, critic_extra=(), backend=None):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.backend import FleetBackend
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        fields, init_state = json.loads(json.dumps(CASES[name]))
        fields['observation']['critic']['fields'] += list(critic_extra)
        reset_set = ResetSet(self.reset_path, 'cpu')
        spec = dict(schema='ars.rl-task.v3', task=fields, init_state=dict(init_state),
                    method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
        if backend is not None:
            backend = backend(FleetBackend(self.task, worlds=WORLDS, device='cpu', cache=self.ctx.cache))
        try:
            return RLEnv(self.task, rl_task(json.loads(self.task_path.read_text()), spec, reset_set.sha256), reset_set,
                         worlds=WORLDS, device='cpu', cache=self.ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=5,
                         backend=backend)
        except Exception:
            if backend is not None:
                backend.close()
            raise

    def test_fleet_backend_matches_recorded_tensors(self):
        self.skipTest('the parity module runs it')

    def test_bare_backend_runs_like_the_fleet_backend(self):
        fleet = self.env('delta')
        try:
            want = trace(fleet, seed=11)
        finally:
            fleet.close()
        env = self.env('delta', critic_extra=['cube.height'], backend=Bare)
        try:
            self.assertIsNone(env.execution)
            self.assertEqual(env.field_tags['cube.height'], 'world')
            got = trace(env, seed=11)
            cube = env.backend.inner.execution.snapshots()[0]['body_names'].index('cube')
            height = env.backend.view()['body_q'][:, cube, 2:3]
            torch.testing.assert_close(env.observe(['cube.height']), height, rtol=0, atol=0)
            torch.testing.assert_close(env.critic_obs[:, -1:], height, rtol=0, atol=0)   # the last critic column
        finally:
            env.close()
        for key in ('obs0', 'obs', 'reward', 'done', 'time_outs', 'success', 'rows', 'rows0'):
            with self.subTest(key=key):
                torch.testing.assert_close(torch.as_tensor(got[key]), torch.as_tensor(want[key]), rtol=0, atol=0)
        for key in ('critic0', 'critic'):
            with self.subTest(key=key):
                torch.testing.assert_close(torch.as_tensor(got[key][..., :-1]), torch.as_tensor(want[key]), rtol=0, atol=0)

    def test_features_needing_an_execution_refuse_it(self):
        with self.assertRaisesRegex(ValueError, 'fixed_body_pose needs a backend with an ARS world execution'):
            self.env('absolute', backend=Bare)

    def test_backend_fields_do_not_shadow_shared_ones(self):
        with self.assertRaisesRegex(ValueError, r"backend fields \['joints.q'\] clash"):
            self.env('delta', backend=lambda fleet: Bare(fleet, {'joints.q': ('proprio', lambda view: view['joint_q'])}))


if __name__ == '__main__':
    unittest.main()
