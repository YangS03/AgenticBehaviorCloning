"""Backend extra reset columns (rl-unify S4): a states.npz array beyond the shared columns (a tie's lock, a screw's logic
time) is loaded into ResetSet.extra and handed to Backend.write_rows with the row each reset world drew, at the first
reset and at reset_where; a backend column the set lacks is refused. FleetBackend (no extra columns) is unchanged. CPU."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import torch

if __package__:   # python -m unittest tests.unit.<module> (the gate) and discover -s tests/unit alike
    from .test_rl_backend_fleet_parity import ROOT, build_reset_set, scene_files
else:
    from test_rl_backend_fleet_parity import ROOT, build_reset_set, scene_files
from ars.app.learning.tasks.goal.backend import FleetBackend

POLICY = dict(schema='ars.agent-policy.v1', robot='arm', action_space='joint')
WORLDS = 4


class ExtraBackend(FleetBackend):
    """FleetBackend that also restores 'lock' and 'time' (kept here; the shared columns go to the fleet)."""

    columns = FleetBackend.columns + ('lock', 'time')
    writes = None

    def write_rows(self, rows, *, worlds=None, mask=None):
        rows = dict(rows)
        extra = {c: rows.pop(c) for c in ('lock', 'time')}
        (self.writes if self.writes is not None else []).append(dict(worlds=worlds, mask=mask, **extra))
        super().write_rows(rows, worlds=worlds, mask=mask)


class Missing(ExtraBackend):
    columns = FleetBackend.columns + ('lock', 'plastic')


def add_arrays(path):
    """The reset set at path with lock (4, 4) float32 = row * 10 + column and time (4, 1) float64 = row + 0.25 added."""
    from ars.app.learning.init_state.reset_sets import write_npz
    manifest = json.loads(path.read_text())
    states = path.parent / manifest['states']['path']
    with np.load(states) as data:
        arrays = {k: data[k] for k in data.files}
    rows = len(manifest['index'])
    arrays['lock'] = (np.arange(rows)[:, None] * 10. + np.arange(4)).astype(np.float32)
    arrays['time'] = (np.arange(rows, dtype=np.float64) + .25)[:, None]
    manifest['states']['sha256'] = write_npz(states, arrays)
    path.write_text(json.dumps(manifest))
    return path


class ResetExtraColumns(unittest.TestCase):
    def test_extra_columns_follow_the_drawn_rows(self):
        from ars.app.learning.ppo.runner import DEFAULT_PPO, rl_task
        from ars.app.learning.tasks.goal.env import ResetSet, RLEnv
        from ars.app.evaluation.fleet import FleetEnv
        from ars.base.records.artifacts import RunContext
        from ars.base.tasks.definition import load_task
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx = RunContext.create(task_id='rl-extra-columns', candidate_commit='0' * 40, repository=ROOT)
            task_path = scene_files(root)
            task = load_task(task_path)
            fleet = FleetEnv(task, num_worlds=2, device='cpu', cache=ctx.cache)
            try:
                reset_path = add_arrays(build_reset_set(task, fleet, root / 'set'))
            finally:
                fleet.close()
            reset_set = ResetSet(reset_path, 'cpu')
            self.assertEqual(sorted(reset_set.extra), ['lock', 'time'])
            self.assertEqual(reset_set.extra['time'].dtype, torch.float64)
            self.assertEqual(reset_set.extra['lock'].dtype, torch.float32)
            spec = dict(schema='ars.rl-task.v3',
                        task=dict(horizon_steps=50, decimation=2, action=dict(POLICY, joint=dict(mode='delta', max_delta_rad=.05)),
                                  observation=dict(actor=dict(tags=['proprio'], privileged=[], fields=['joints.q']),
                                                   critic=dict(tags=['proprio'], fields=['joints.q']))),
                        init_state=dict(sampler=dict(kind='uniform')),
                        method=dict(kind='ppo', budget=dict(iterations=1, gpu_hours=.1, worlds=WORLDS)))
            rl = rl_task(json.loads(task_path.read_text()), spec, reset_set.sha256)
            kwargs = dict(worlds=WORLDS, device='cpu', cache=ctx.cache, gamma=DEFAULT_PPO['algorithm']['gamma'], seed=3)

            missing = Missing(task, worlds=WORLDS, device='cpu', cache=ctx.cache)
            try:
                with self.assertRaisesRegex(ValueError, 'plastic'):
                    RLEnv(task, rl, reset_set, backend=missing, **kwargs)
            finally:
                missing.close()

            backend = ExtraBackend(task, worlds=WORLDS, device='cpu', cache=ctx.cache)
            backend.writes = []
            env = RLEnv(task, rl, reset_set, backend=backend, **kwargs)
            try:
                first = backend.writes[0]
                self.assertTrue(torch.equal(first['worlds'], torch.arange(WORLDS)))
                rows = env.state_of
                torch.testing.assert_close(first['lock'], reset_set.extra['lock'][rows], rtol=0, atol=0)
                torch.testing.assert_close(first['time'], reset_set.extra['time'][rows], rtol=0, atol=0)

                backend.writes.clear()
                before = env.state_of.clone()
                mask = torch.tensor([True, False, True, False])
                env._reset_where(mask)
                (write,) = backend.writes
                self.assertTrue(torch.equal(write['mask'], mask))
                after = env.state_of
                self.assertTrue(torch.equal(after[~mask], before[~mask]))
                torch.testing.assert_close(write['lock'][mask], reset_set.extra['lock'][after[mask]], rtol=0, atol=0)
                torch.testing.assert_close(write['time'][mask], reset_set.extra['time'][after[mask]], rtol=0, atol=0)
            finally:
                env.close()

    def test_fleet_backend_has_no_extra_columns(self):
        from ars.app.learning.tasks.goal.env import STATE_SHAPES
        self.assertEqual(set(FleetBackend.columns), set(STATE_SHAPES))


if __name__ == '__main__':
    unittest.main()
