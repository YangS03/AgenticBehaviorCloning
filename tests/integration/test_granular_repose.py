"""Free heaps from a scripted outlet and a released cylindrical sand column."""
from dataclasses import replace
import os
import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ars.base.project.loading import load_project
from ars.world.physics.core.particles.registry import REGISTRY
from ars.world.scene.compiler import compile_scene

DEMO = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                          'examples/fluids-granular/free-heap/pour.py'))


@unittest.skipUnless(os.getenv('ARS_TEST_DEVICE', '').startswith('cuda'), 'CUDA granular MPM')
class GranularRepose(unittest.TestCase):
    def test_rice_heap_indirect_support(self):
        sim = DEMO['build']('rice_repose', 16)
        self.addCleanup(sim.close)
        sim.step(DEMO['POUR_FRAMES'] + 150)
        row = sim.snapshot()['particle_regions']['sample']
        q = sim.state_0.particle_q.numpy()
        self.assertGreater(np.median(q[:, 2]), sim.solver.pbf.mpm.voxel_size)
        self.assertEqual(row['fractions']['spilled'], 1.)
        self.assertAlmostEqual(row['heap_angle_deg'], 32.6, delta=3.)

    def test_heap_and_halved_timestep(self):
        for name, target in [('rice', 32.6), ('sugar', 32.4), ('cereal', 23.), ('sand', 34.)]:
            angles = []
            for substeps in (16, 32):
                with self.subTest(material=name, substeps=substeps):
                    sim = DEMO['build'](name + '_repose', substeps)
                    try:
                        self.assertEqual(sim.particle_report['total_substeps'], substeps)
                        sim.step(DEMO['POUR_FRAMES'])
                        sim.step(150)
                        angle, speed = DEMO['readout'](sim)
                        print(name, substeps, angle, speed, flush=True)
                        self.assertLess(speed, .001)
                        self.assertAlmostEqual(angle, target, delta=3.)
                        angles.append(angle)
                    finally:
                        sim.close()
            if len(angles) == 2:
                with self.subTest(material=name):
                    self.assertLess(abs(angles[0] - angles[1]), 2.)

    def test_column_and_checkpoint(self):
        sim = DEMO['build']('sand_repose', 16, column=True)
        self.addCleanup(sim.close)
        sim.step(3)
        saved = sim.capture_checkpoint()
        sim.step(57)
        def radius():
            return DEMO['column_runout'](sim.state_0.particle_q.numpy())
        first = radius()
        sim.restore_checkpoint(saved)
        self.assertEqual(saved, sim.capture_checkpoint())
        sim.step(57)
        second = radius()
        print('sand column normalized runout, replay', first, second, flush=True)
        self.assertAlmostEqual(first, second, delta=.01)
        # Lube et al. (2004), 74.5 mm sand cylinder. Resolve the front to one particle pitch.
        expected = 1.24 * DEMO['COLUMN_HEIGHT'] / DEMO['COLUMN_RADIUS']
        self.assertAlmostEqual(first, expected, delta=DEMO['SPACING'] / DEMO['COLUMN_RADIUS'])
        self.assertLess(np.percentile(np.linalg.norm(sim.state_0.particle_qd.numpy(), axis=1), 95), .001)

    def test_paused_heap_pour_replays(self):
        sim = DEMO['build']('rice_repose', 16)
        self.addCleanup(sim.close)
        sim.step()
        point = sim.capture_checkpoint()
        sim.step()
        expected = sim.state_0.particle_q.numpy().copy()
        sim.step()
        sim.restore_checkpoint(point)
        self.assertEqual(np.count_nonzero(sim.model.particle_flags.numpy()), 32)
        sim.step()
        np.testing.assert_array_equal(sim.state_0.particle_q.numpy(), expected)


class LegacyRicePour(unittest.TestCase):
    def test_v1_rice_cup_first_frame(self):
        path = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/granular-pour/scene.json'
        config, _ = load_project(path)

        def first_frame():
            e = compile_scene(config, device='cpu', use_cuda_graph=False,
                              cache=Path(os.environ['ARS_CACHE_ROOT']))
            try:
                e.step()
                return e.state_0.particle_q.numpy().copy()
            finally:
                e.close()

        current = first_frame()
        rice = REGISTRY['rice']
        old = replace(rice, params=dict(rice.params, friction=.710, wall_friction=.35))
        with patch.dict(REGISTRY, rice=old):
            expected = first_frame()
        np.testing.assert_array_equal(current, expected)
