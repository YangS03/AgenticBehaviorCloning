"""A scripted temperature field on a butter cube resting on a plane."""
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.base.tasks.definition import Goal
from ars.base.tasks.measures import measure
from ars.world.scene.compiler import compile_scene


SCENE = Path(__file__).resolve().parents[2]/'examples/fluids-granular/thermal-material/scene.json'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


@unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA cube')
class MeltingCube(unittest.TestCase):
    def test_hold_slump_flow_and_replay(self):
        cfg, _ = load_project(SCENE)
        e = compile_scene(cfg, device=DEVICE, use_cuda_graph=True, checkpoints='boundaries',
                          cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(e.close)
        self.assertIsNotNone(e._graph, e.capture_error)
        footprint = Goal.parse(dict(kind="particles_in_region", subject="cube", stat="fraction",
                                    region={"box": [.04, .04, .10]}, lower=0., upper=1.))
        heights, widths, retained = [], [], []
        self.assertIs(e.state_0.particle_temperature, e.state_1.particle_temperature)
        for temperature in (278.15, 293.15, 308.15):
            e.reset()
            np.testing.assert_array_equal(e.state_0.particle_temperature.numpy(), 293.15)
            e.state_0.particle_temperature.fill_(278.15)
            e.step(3)
            e.state_0.particle_temperature.fill_(temperature)
            for _ in range(30):
                e.step()
                q = e.state_0.particle_q.numpy()
                speed = np.linalg.norm(e.state_0.particle_qd.numpy(), axis=1)
                self.assertTrue(np.isfinite(q).all())
                self.assertLess(speed.max(), (2.*9.81*.08)**.5)
                self.assertGreater(q[:,2].min(), -.002)
            retained.append(measure(footprint, e.snapshot(), {}))
            heights.append(float(q[:,2].max()))
            widths.append(float(np.ptp(q[:,0])))
        self.assertEqual(retained[0], 1.)
        self.assertLess(retained[2], .5)
        self.assertGreater(heights[0], .077)
        self.assertLess(heights[1], heights[0]-.001)
        self.assertGreater(heights[1], .85*heights[0])
        self.assertGreater(widths[1], widths[0]+.001)
        self.assertLess(heights[2], .5*heights[0])
        self.assertGreater(widths[2], 1.5*widths[0])
        saved = e.capture_checkpoint()
        e.step()
        expected = e.state_0.particle_q.numpy().copy()
        e.state_0.particle_temperature.fill_(278.15)
        e.step()
        e.restore_checkpoint(saved)
        np.testing.assert_array_equal(e.state_0.particle_temperature.numpy(), 308.15)
        e.step()
        np.testing.assert_allclose(e.state_0.particle_q.numpy(), expected, atol=2.e-5, rtol=0.)
