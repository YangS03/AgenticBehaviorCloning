import importlib.util
import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator

EXAMPLE = Path(__file__).resolve().parents[2]/'examples/fluids-granular/tilted-film/run.py'


class TiltedFilmTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', 'cuda:0').startswith('cuda'), 'CUDA scene')
    def test_tilt_spill_and_restore(self):
        spec = importlib.util.spec_from_file_location('tilted_film', EXAMPLE)
        demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demo)
        with tempfile.TemporaryDirectory() as tmp:
            e, layer = demo.cup('cuda:0', Path(tmp))
            try:
                self.assertTrue(e.captured, e.capture_error)
                initial = e.snapshot()['surface_fluids']['latte']['volume_nl']
                p = layer.profile
                level0 = p.at_volume(initial*1e-12)[0]
                critical = math.atan((p.rim-level0)/p.r[-1])
                foam = layer.foam.numpy()
                y, x = (np.indices(foam.shape) + .5)*2/layer.spec.dye_n - 1
                pattern_weight = (1-x*x-y*y)[foam > .5].mean()
                first_spill = None
                for i in range(241):
                    demo.drive(e, i)
                    spilled = int(layer.motion.spilled.numpy()[0])
                    if spilled and first_spill is None:
                        first_spill = i
                        pose = e.state_0.body_q.numpy()[layer.cavity.body]
                        active = np.flatnonzero(e.model.particle_flags.numpy() & 1)
                        local = Rotation.from_quat(pose[3:]).inv().apply(e.state_0.particle_q.numpy()[active]-pose[:3])
                        self.assertTrue(np.all(local[:, p.a1] > p.c1[-1]))
                        self.assertTrue(np.all(local[:, p.up]*p.sign >= p.rim))
                    if i in (0, 90, 240):
                        snap = e.snapshot()['surface_fluids']['latte']
                        active = np.flatnonzero(e.model.particle_flags.numpy() & 1)
                        self.assertEqual(initial, snap['volume_nl'] + int(layer.motion.quantum[active].sum()))
                        self.assertEqual(initial + snap['absorbed_nl'], snap['volume_nl'] + spilled)
                        expected = p.r[-1]*math.tan(math.radians(40)*min(i/180, 1))
                        self.assertAlmostEqual(snap['rim_rise_m'], expected, delta=.0013)
                        if i == 90:
                            # Pre-spill, integrating the first-mode horizontal flux gives the tracer shift.
                            shift = pattern_weight*p.r[-1]*expected/(2*(level0-p.floor))
                            self.assertAlmostEqual(snap['centroid_mm'][0]*.001, shift,
                                                   delta=4*p.r[-1]/layer.spec.dye_n)
                    if i == 180:
                        cp = e.capture_checkpoint()
                self.assertAlmostEqual(first_spill*40/180, math.degrees(critical), delta=2)
                capacity = np.interp(p.rim-expected, p.z, p.vol)
                self.assertLess(abs(snap['volume_nl'] - capacity*1e12), 2.5e6)
                self.assertGreater(spilled, 0)
                goal = Goal.parse(dict(kind='surface_pattern', subject='latte', metric='spilled_nl',
                                       lower=spilled, upper=spilled))
                goal.bind(e.config)
                self.assertTrue(GoalEvaluator(goal)(e.snapshot()).success)
                foam = layer.foam.numpy().copy()
                e.restore_checkpoint(cp)
                for i in range(181, 241):
                    demo.drive(e, i)
                self.assertEqual(layer.snapshot(), snap)
                np.testing.assert_array_equal(layer.foam.numpy(), foam)
                e.reset()
                self.assertEqual(layer.snapshot()['volume_nl'], initial)
                self.assertEqual(layer.snapshot()['spilled_nl'], 0)
            finally:
                e.close()
