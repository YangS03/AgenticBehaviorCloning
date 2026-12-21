"""Health rows from a live Execution on the selected MuJoCo lane."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.sim.health import Thresholds
from ars.world.physics.core.execution.health import grade_records, row_from_json
from ars.base.records.state import validate_state
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene


DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class SingleWorld(unittest.TestCase):
    def run_box(self, drop_z, steps=200, checkpoints=False):
        temporary = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        path = root / 'scene.json'
        path.write_text(json.dumps(dict(
            schema_version=1, solver='mujoco', control_hz=100, substeps=2,
            solver_iterations=100, gravity=-9.81, ground_height=0., contact_gap=0.,
            bodies=[dict(name='box', position=[0., 0., drop_z], half_extents=[.025] * 3,
                         density=1000., friction=.5)])))
        e = compile_scene(load_project(path)[0], device=DEVICE, use_cuda_graph=False, cache=root / 'cache', checkpoints=checkpoints)
        self.addCleanup(e.close)
        samples = []
        for _ in range(steps):
            e.step()
            samples.append(e.snapshot())
        return e, samples

    def test_dropped_box_rests_and_grades_ok(self):
        e, samples = self.run_box(.045)
        rows = [s['run_health'] for s in samples]
        self.assertTrue(all(r['nonfinite'] == 0 for r in rows))
        self.assertTrue(any(r['max_contact_depth'] > 0 for r in rows))
        self.assertLess(max(r['max_contact_depth'] for r in rows if r['time_s'] >= 1.), .001)
        self.assertTrue(all(r['overflow_events'] == 0 for r in rows))
        self.assertEqual(rows[-1]['det_downgraded'], DEVICE != 'cpu')
        if DEVICE == 'cpu':
            self.assertEqual(rows[-1]['contact_capacity'], 0)
        self.assertGreater(rows[-1]['contact_count'], 0)
        self.assertLess(rows[-1]['energy_j'], rows[0]['energy_j'] + 1e-6)
        self.assertLess(abs(rows[-1]['max_body_speed']), .01)
        self.assertGreaterEqual(rows[-1]['deepest_pair'][0], 0)
        report = grade_records(samples, Thresholds(settle_s=1.))
        self.assertEqual(report['severity'], 'OK', report)
        self.assertEqual(report['worlds'], 1)
        self.assertEqual(report['samples'], len(samples))
        validate_state(samples[-1])

    def test_buried_box_grades_invalid(self):
        e, samples = self.run_box(-.005, steps=60)
        report = grade_records(samples)
        self.assertEqual(report['severity'], 'INVALID', report)
        self.assertIn(report['first_failure']['flag'], ('PEN_FAIL', 'SPEED_FAIL'))

    def test_one_way_snapshot_reads_rigid_solver(self):
        temporary = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        scene = Path(__file__).resolve().parents[2] / 'examples/soft-goods/deformables/press/cloth.json'
        e = compile_scene(load_project(scene)[0], device=DEVICE, use_cuda_graph=False, cache=root / 'cache')
        self.addCleanup(e.close)
        e.step(3)
        row = e.snapshot()['run_health']
        self.assertEqual(row['step'], 3)
        self.assertEqual(row['nonfinite'], 0)
        self.assertEqual(row['solver_iterations_cap'], e.solver.rigid.mj_model.opt.iterations)

    def test_health_readback_allows_checkpoint_restore(self):
        e, samples = self.run_box(.1, steps=3, checkpoints=True)
        checkpoint = e.capture_checkpoint()
        e.step(2)
        e.snapshot()
        e.restore_checkpoint(checkpoint)
        self.assertEqual(e.snapshot()['run_health']['step'], samples[-1]['run_health']['step'])
        self.assertIsNone(e._fault)

    def test_row_json_roundtrip(self):
        e, samples = self.run_box(.1, steps=3)
        row = row_from_json(samples[-1]['run_health'])
        for key, value in row.items():
            self.assertEqual(np.asarray(value).shape[0], 1, key)
        self.assertEqual(np.asarray(row['deepest_pair']).shape, (1, 2))


if __name__ == '__main__':
    unittest.main()
