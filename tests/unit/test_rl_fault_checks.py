"""The shared env's abnormal ends (rl-unify S3, SGS): one step with a fault injected per world through the Backend seam.
A non-finite state, a robot joint at 51 rad/s (diverged), a contact 3.1 mm deep, a robot joint at 2.1 x its rated
speed and a backend extra_faults hit (a cloth vertex at 21 m/s) end the episode abnormal; a 2.9 mm contact is a
statistic only. A dropped goal object (outside the workspace) is an SGS failure under reward kind 'sgs' (episode ends,
-1) and a statistic only under kind 'terms'."""
from pathlib import Path
import json
import tempfile
import unittest

import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from .test_rl_backend_fleet_parity import ROOT, build_reset_set, scene_files
else:
    from test_rl_backend_fleet_parity import ROOT, build_reset_set, scene_files
from ars.app.learning.tasks.goal.backend import FleetBackend

POLICY = dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint')
CASES = ('clean', 'nonfinite', 'qd_51', 'depth_3.1mm', 'depth_2.9mm', 'rated_2.1x', 'drop', 'vertex_21mps')
ABNORMAL = {'nonfinite', 'qd_51', 'depth_3.1mm', 'rated_2.1x', 'vertex_21mps'}


class InjectingBackend(FleetBackend):
    """FleetBackend whose view/health carry the injected faults while ``armed``; extra_faults reports the cloth case."""

    armed, inject = False, None

    def view(self):
        view = super().view()
        if not self.armed:
            return view
        view = {k: v.clone() for k, v in view.items()}
        for key, world, index, value in self.inject['view']:
            view[key][(world, *index)] = value
        return view

    def health(self):
        health = super().health()
        if not self.armed:
            return health
        health = {k: v.clone() for k, v in health.items()}
        for key, world, value in self.inject['health']:
            health[key][world] = value
        return health

    def extra_faults(self, view):
        hit = torch.zeros(self.worlds, dtype=torch.bool, device=self.device)
        if self.armed:
            hit[CASES.index('vertex_21mps')] = torch.tensor(21.) > 20.    # the backend's own vertex speed bound
        return hit


class FaultChecks(unittest.TestCase):
    def test_abnormal_ends(self):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        from ars.app.evaluation.fleet import FleetEnv
        from ars.base.records.artifacts import RunContext
        from ars.base.tasks.definition import load_task
        worlds = len(CASES)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = RunContext.create(task_id='rl-faults', candidate_commit='0' * 40, repository=ROOT)
            task_path = scene_files(root)
            task = load_task(task_path)
            fleet = FleetEnv(task, num_worlds=2, device='cpu', cache=ctx.cache)
            try:
                reset_path = build_reset_set(task, fleet, root / 'set')
            finally:
                fleet.close()
            reset_set = ResetSet(reset_path, 'cpu')
            def spec(kind):
                return dict(schema='ars.rl-task.v3',
                            task=dict(horizon_steps=50, decimation=2, reward=dict(kind=kind),
                                      action=dict(POLICY, joint=dict(mode='delta', max_delta_rad=.05)),
                                      observation=dict(actor=dict(tags=['proprio'], privileged=[], fields=['joints.q']),
                                                       critic=dict(tags=['proprio'], fields=['joints.q']))),
                            init_state=dict(sampler=dict(kind='uniform')),
                            method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=worlds)))
            unresolved = rl_task(json.loads(task_path.read_text()), spec('terms'), reset_set.sha256)
            del unresolved['task']['reward']['kind']           # a run's rl_task.json from before reward kinds
            with self.assertRaisesRegex(ValueError, 'no kind'):
                RLEnv(task, unresolved, reset_set, worlds=worlds, device='cpu', cache=ctx.cache, gamma=.99, seed=1)
            for kind in ('terms', 'sgs'):
                backend = InjectingBackend(task, worlds=worlds, device='cpu', cache=ctx.cache)
                env = RLEnv(task, rl_task(json.loads(task_path.read_text()), spec(kind), reset_set.sha256), reset_set,
                            worlds=worlds, device='cpu', cache=ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=1,
                            backend=backend)
                try:
                    dof = int(env.reward.dofs[0])
                    rated = float(env.reward.limit[0])
                    cube = int(env.objects[0])
                    self.assertTrue(rated < 50 / 2.1, rated)       # 2.1 x rated stays below the divergence bound
                    c = CASES.index
                    abnormal = ABNORMAL | {'drop'} if kind == 'sgs' else ABNORMAL
                    backend.inject = dict(
                        view=[('joint_qd', c('nonfinite'), (dof,), float('nan')), ('joint_qd', c('qd_51'), (dof,), 51.),
                              ('joint_qd', c('rated_2.1x'), (dof,), 2.1 * rated), ('body_q', c('drop'), (cube, 2), -5.)],
                        health=[('max_contact_depth', c('depth_3.1mm'), .0031), ('max_contact_depth', c('depth_2.9mm'), .0029)])
                    totals = env.totals.clone()
                    backend.armed = True
                    _, reward, done, extras = env.step(torch.zeros((worlds, env.num_actions)))
                    backend.armed = False
                    for w, case in enumerate(CASES):
                        with self.subTest(kind=kind, case=case):
                            self.assertEqual(bool(done[w]), case in abnormal)
                            self.assertFalse(bool(extras['time_outs'][w]))
                            self.assertFalse(bool(extras['success'][w]))
                            if case in abnormal:
                                self.assertLess(float(reward[w]), float(reward[c('clean')]) - .5)   # the abnormal term
                    if kind == 'sgs':    # Eq. 5: -1 for the failure, zero action / arm-velocity penalties at rest
                        self.assertAlmostEqual(float(reward[c('drop')]), -1., places=3)
                    # terms: the drop is counted as outside (when its episode ends), never as abnormal
                    self.assertEqual(int((env.totals - totals)[4]), len(abnormal))     # done & abnormal
                finally:
                    env.close()


if __name__ == '__main__':
    unittest.main()
