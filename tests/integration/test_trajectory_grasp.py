"""Recorded grasp reset acceptance on CPU and CUDA, with identical thresholds."""
import json
from contextlib import closing
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.learning.reset_set import COLUMNS
from ars.app.learning.init_state.reset_sets import Builder, PENETRATION_M, REST_M, REST_DEG, build
from ars.app.learning.init_state.trajectories import GraspSources
from ars.app.learning.init_state.reset_sets import DEFAULTS
from test_reset_sets import scene_files


class TrajectoryGrasp(unittest.TestCase):
    def test_random_apertures(self):
        from ars.app.learning.init_state.samplers import ResetSampler
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = scene_files(root)
            fixture = Path(__file__).parents[1] / 'fixtures/trajectory-grasp.json'
            params = dict(trajectories=[str(fixture)], require_success=False, relax_steps=500,
                          gripper='random', open_fraction=.12, count=12)
            build(task, dict(seed=4, attempts=50, families={'trajectory_grasp': params}),
                  root / 'set', device=device, cache=root / 'cache')
            index = json.loads((root / 'set/reset_set.json').read_text())['index']
            sampler = ResetSampler(dict(kind='uniform'), [r['family'] for r in index], seed=0, device='cpu',
                                   provenance=[r['provenance'] for r in index])
            self.assertEqual(set(sampler.strata), {'trajectory_grasp/open', 'trajectory_grasp/closed'})
            with closing(Builder(task, {}, device=device, cache=root / 'cache')) as b, np.load(root / 'set/states.npz') as arrays:
                for record in index:
                    if record['provenance']['aperture'] == 'open':
                        i = record['id']
                        b.source(np.concatenate([arrays[c][i] for c, _, _ in COLUMNS]))
                        self.assertEqual(b.held([b.objects[0]]), [])
                        for name, value in b.open.items():
                            self.assertEqual(arrays['ctrl'][i, b.actuators.index(b.binding.actuators[name])], value)

    def test_generated_states_keep_contact_and_support(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = scene_files(root)
            fixture = Path(__file__).parents[1] / 'fixtures/trajectory-grasp.json'
            # The default ±2 cm / ±11° TCP perturbation: 3 states take 81 candidates on CPU and CUDA. With the fingers
            # written at the recorded closed width, 1000 candidates gave 5 states (initial penetration).
            params = dict(DEFAULTS['trajectory_grasp'], trajectories=[str(fixture)], require_success=False, relax_steps=500)
            spec = dict(seed=4, attempts=50, families=dict(trajectory_grasp=dict(params, count=3)))
            report = build(task, spec, root / 'set', device=device, cache=root / 'cache')
            self.assertEqual(report['counts']['trajectory_grasp'], 3, report)
            manifest = json.loads((root / 'set/reset_set.json').read_text())
            with closing(Builder(task, {}, device=device, cache=root / 'cache')) as b:
                sources = GraspSources(b, params, 1, 1, root)
                moment = sources.moments[0]
                b.source_poses, b.allowed_supports = moment['rest_poses'], moment['supports']
                with np.load(root / 'set/states.npz') as arrays:
                    for record in manifest['index']:
                        i, provenance = record['id'], record['provenance']
                        row = np.concatenate([arrays[c][i] for c, _, _ in COLUMNS])
                        measures = b.validate(row)
                        self.assertLessEqual(measures['penetration_m'], PENETRATION_M)
                        self.assertLessEqual(measures['moved_m'], REST_M)
                        self.assertLessEqual(measures['turned_deg'], REST_DEG)
                        body = moment['body']
                        self.assertTrue(any(b.supports(c, body) for c in b.contacts()))
                        b.plausible(b.body_q(), b.contacts())
                        self.assertEqual(b.held([body]), [body])
                        b.goal_verdict('trajectory_grasp', b.e.snapshot(), params)
                        q = np.asarray(b.e.snapshot()['joint_q'])[b.arm_q]
                        self.assertTrue(np.all(q >= b.lower) and np.all(q <= b.upper))
                        self.assertEqual(provenance['source'], 'trajectory_grasp')
                        self.assertEqual(provenance['grasp_t_s'], 3.8)
                        self.assertEqual(len(provenance['perturbation']['tcp_translation_m']), 3)
                        for name, value in b.closed.items():
                            self.assertEqual(arrays['ctrl'][i, b.actuators.index(b.binding.actuators[name])], value)


if __name__ == '__main__':
    unittest.main()
