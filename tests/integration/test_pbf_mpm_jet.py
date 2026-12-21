"""Water jet on a free dough block. No external force during the momentum measurement."""
import os
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene


SCENE = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/jet-on-dough/scene.json'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


@unittest.skipUnless(DEVICE.startswith('cuda'), 'composite CUDA graph')
class WaterJet(unittest.TestCase):
    def test_momentum_penetration_and_replay(self):
        config, _ = load_project(SCENE)
        for substeps in (config.substeps, 2 * config.substeps):
            with self.subTest(substeps=substeps):
                self.run_jet(replace(config, substeps=substeps))

    def run_jet(self, config):
        sim = compile_scene(config, device=DEVICE, use_cuda_graph=True,
                            cache=Path(os.environ['ARS_CACHE_ROOT']), checkpoints='boundaries')
        self.addCleanup(sim.close)
        self.assertTrue(sim.captured, sim.capture_error)
        (_, a, b), (_, c, d) = sim.particle_spans
        mass = sim.model.particle_mass.numpy()[:, None]
        spacing = config.particles[1].spacing_m
        inlet_momentum = []
        initial = sim.state_0.particle_q.numpy()
        max_depth = 0.
        for frame in range(12):
            sim.step()
            q = sim.state_0.particle_q.numpy()
            v = sim.state_0.particle_qd.numpy()
            active = sim.model.particle_flags.numpy()[a:b].astype(bool)
            faces = ConvexHull(q[c:d]).equations
            # Offset the hull of the solid centres by one radius to get its surface.
            depth = spacing / 2 - (q[a:b][active] @ faces[:, :3].T + faces[:, 3]).max(axis=1)
            max_depth = max(max_depth, depth.max(initial=0.))
            water = (mass[a:b][active] * v[a:b][active]).sum(axis=0)
            solid = (mass[c:d] * v[c:d]).sum(axis=0)
            if active.all():
                inlet_momentum.append(water + solid)
            if frame == 4:
                checkpoint = sim.capture_checkpoint()
        p0 = inlet_momentum[0]
        drift = np.linalg.norm(np.array(inlet_momentum) - p0, axis=1).max() / np.linalg.norm(p0)
        self.assertLess(drift, .02)
        self.assertGreater(solid[0], .1 * p0[0])
        self.assertLessEqual(max_depth, spacing)
        self.assertGreater(q[c:d, 0].mean() - initial[c:d, 0].mean(), spacing)
        diverted = sim.snapshot()['particle_regions']['water']['emitter']['target_ml']
        self.assertGreater(diverted, 0.)
        sim.restore_checkpoint(checkpoint)
        for _ in range(7):
            sim.step()
        np.testing.assert_array_equal(sim.state_0.particle_q.numpy(), q)
        np.testing.assert_array_equal(sim.state_0.particle_qd.numpy(), v)
        sim.reset()
        np.testing.assert_array_equal(sim.state_0.particle_q.numpy(), initial)
        print(f'jet substeps={config.substeps} solid_px={solid[0]:.7f} drift={drift:.5f} '
              f'depth_mm={1000*max_depth:.3f} diverted_ml={diverted:.3f}')
