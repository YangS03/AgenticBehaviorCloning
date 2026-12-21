"""Fixture: the data store's yam-screw-expert-cs-v2/derived/rl-unify-parity-v1 (the first 1400 samples of raw/nominal-0,
a stages file for that slice, the lineage builder's outputs, its compiled model as model.mjb, the finger and object
body ids and stack channel names in meta.json; make/ has the scripts). The rows come from the task's own Recorded
(examples/playground/yam-screw/recorded.py, rl-unify S5). ARS_EXPERIMENT_DATA names the data store
and is optional; skipped without it. CPU, MuJoCo C."""
import json
import os
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

DATA = Path(os.environ.get('ARS_EXPERIMENT_DATA', 'data'))
FIXTURE = DATA / 'yam-screw-expert-cs-v2/derived/rl-unify-parity-v1'
TASK = Path(__file__).resolve().parents[2] / 'examples/playground/yam-screw'
LOGIC = ('logic_f', 'screw_in', 't_engage', 'magnet')


def screw_rows(old):
    """The task's Recorded (examples/playground/yam-screw/recorded.py) on the fixture's compiled scene, checked against
    the fixture's finger / object bodies and stack channels."""
    import mujoco
    task_dir = TASK.resolve()
    for name in (path.stem for path in task_dir.glob('*.py')):
        mod = sys.modules.get(name)
        mod_file = getattr(mod, '__file__', None)
        if mod is not None and (not mod_file or Path(mod_file).resolve().parent != task_dir):
            sys.modules.pop(name, None)
    if str(TASK) not in sys.path:
        sys.path.insert(0, str(TASK))
    import params as P
    from recorded import ScrewRecorded
    meta = json.loads((old / "meta.json").read_text())
    lineage = json.loads((old / "reset_set.json").read_text())
    task = ScrewRecorded(mujoco.MjModel.from_binary_path(str(old / "model.mjb")), P.nominal(0),
                         scene_sha256=lineage["scene_sha256"])
    assert (task.fingers, task.objects, task.control_channels) == (meta["fingers"], meta["objects"], meta["control_channels"])
    return task, meta


@unittest.skipUnless(FIXTURE.exists(), f'{FIXTURE} (ARS_EXPERIMENT_DATA) not on this host')
class ResetBuildScrew(unittest.TestCase):
    def check(self, old, **kwargs):
        from ars.app.learning.init_state.recordings import build
        from ars.app.learning.tasks.goal.env import ResetSet
        task, meta = screw_rows(old)
        want = json.loads((old / 'reset_set.json').read_text())
        with tempfile.TemporaryDirectory() as tmp, np.load(old / 'states.npz') as was:
            got = build(tmp, [FIXTURE / 'recordings/nominal-0'], task, every_s=.2, events=True, **kwargs)
            self.assertEqual(got['states']['count'], want['states']['count'])
            for a, b in zip(got['index'], want['index']):
                p, q = a['provenance'], dict(b['provenance'])
                q['grid'] = {'5hz': 'grid'}.get(q['grid'], q['grid'])
                self.assertEqual({k: p[k] for k in q}, q)
            self.assertEqual(got['validation'], want['validation'])
            self.assertEqual(got['families']['trajectory']['params']['extra_columns'],
                             ['eq_active', *LOGIC, 'time', 'qacc_warmstart'])
            with np.load(Path(tmp) / 'states.npz') as now:
                self.assertEqual(set(now.files), set(was.files) | {'control_channels'})
                for k in was.files:
                    with self.subTest(column=k):
                        old_k = was[k].transpose(0, 2, 1) if k == 'control_state' else was[k]
                        self.assertEqual(now[k].dtype, old_k.dtype)
                        np.testing.assert_array_equal(now[k], old_k)
            rs = ResetSet(Path(tmp) / 'reset_set.json', 'cpu')
            self.assertEqual(sorted(rs.extra), sorted(['eq_active', *LOGIC, 'time', 'qacc_warmstart']))
            self.assertEqual(str(rs.extra['time'].dtype), 'torch.float64')
            return got

    def test_whole_task_rows_equal_the_lineage_builder(self):
        got = self.check(FIXTURE / 'old-events')
        grids = [r['provenance']['grid'] for r in got['index']]
        self.assertGreater(grids.count('event'), 0)
        self.assertEqual(got['index'][-1]['provenance']['tau'], 1.)

    def test_stage_rows_equal_the_lineage_builder(self):
        got = self.check(FIXTURE / 'old-stage', stage=dict(name='place_screw0', dir=str(FIXTURE / 'stages')))
        last = got['index'][-1]['provenance']
        self.assertEqual((last['grid'], last['sample'], last['tau']), ('stage_event', 1132, 1.))
        # the stage starts after t = 0: row limits count to its event (t_end_s), not to t_s / tau
        from ars.app.learning.init_state.time_limit import expert_steps_left
        first = got['index'][0]['provenance']
        self.assertGreater(first['t0_s'], 0.)
        self.assertEqual(last['t_end_s'], last['t_s'])
        left = expert_steps_left(got, .1)
        self.assertAlmostEqual(left[-1], 0., places=9)
        self.assertAlmostEqual(left[0], (last['t_s'] - first['t_s']) / .1, places=6)


if __name__ == '__main__':
    unittest.main()
