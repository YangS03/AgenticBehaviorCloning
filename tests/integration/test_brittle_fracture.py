"""Near-threshold hollow shell drops and restore during impact."""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from trimesh.proximity import closest_point_naive

from ars.base.contracts.scene.geometry import StaticShape
from ars.base.project.loading import load_project
from ars.base.contracts.physics.effects import effect
import warp as wp
from ars.world.scene.compiler import compile_scene, cuda_graph_supported

SCENE = Path(__file__).resolve().parents[2] / 'examples/articulated/special-objects/brittle-egg/scene.json'


class BrittleDrop(unittest.TestCase):
    def build(self, height, hz, substeps, **settings):
        scene = load_project(SCENE)[0]
        egg = replace(scene.cuttables[0], position=(0, 0, height))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ex = compile_scene(replace(scene, cuttables=(egg,), control_hz=hz, substeps=substeps, **settings),
                           device=os.environ.get('ARS_TEST_DEVICE', 'cpu'), checkpoints='boundaries',
                           use_cuda_graph=False, cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)))
        self.addCleanup(ex.close)
        return ex

    def test_energy_and_timestep(self):
        # Release heights for nominal mgh = 0.95, 1.05 and 4.1 times the shell energy.
        for height, count in ((.12104, 1), (.13146, 3), (.44942, 6)):
            for substeps in (10, 20):
                with self.subTest(height=height, substeps=substeps):
                    ex = self.build(height, 100, substeps)
                    mass = ex.model.body_mass.numpy().sum()
                    ex.step(40)
                    self.assertEqual(len(ex.snapshot()['pieces']['egg']), count)
                    np.testing.assert_allclose(ex.model.body_mass.numpy().sum(), mass, rtol=2e-6)
                    if count > 1:
                        for part in ex.geometry.parts.values():
                            self.assertTrue(part.mesh.volume < .25 * part.mesh.convex_hull.volume)
                            # No cut face enters the central cavity.
                            _, distance, _ = closest_point_naive(part.mesh, [[0., 0., 0.]])
                            self.assertGreater(distance[0], .021)

    def test_checkpoint_during_compression(self):
        # A compliant support spreads the impact over several checkpoint boundaries.
        pad = StaticShape('pad', 'box', (0., 0., -.02), half_extents=(.15, .15, .02),
                          contact_ke=40000., contact_kd=400.)
        ex = self.build(.13146, 1000, 2, implicit_ground=False, statics=(pad,))
        ex.step(130)
        while ex.step_count < 160 and not effect(ex, 'cutting').events:
            ex.step()
        self.assertTrue(effect(ex, 'cutting').events)
        before = ex.capture_checkpoint()
        ex.step(20)
        self.assertEqual(len(ex.geometry.parts), 3)
        history = ex.geometry.history.copy()
        pose = ex.state_0.body_q.numpy().copy()
        after = ex.capture_checkpoint()
        ex.restore_checkpoint(before)
        self.assertEqual(list(ex.geometry.parts), ['egg'])
        self.assertTrue(effect(ex, 'cutting').events)
        ex.step(20)
        self.assertEqual(ex.geometry.history, history)
        np.testing.assert_allclose(ex.state_0.body_q.numpy(), pose, atol=2e-5)
        ex.reset()
        self.assertEqual(effect(ex, 'cutting').events, {})
        ex.restore_checkpoint(after)
        np.testing.assert_array_equal(ex.state_0.body_q.numpy(), pose)

    @unittest.skipUnless(wp.is_cuda_available(), 'CUDA unavailable')
    def test_cuda_graph_parity_and_checkpoint(self):
        from ars.base.contracts.scene.config import SolverOptions
        scene = replace(load_project(SCENE)[0], solver_options=SolverOptions(deterministic='run_to_run'))
        self.assertTrue(cuda_graph_supported(scene, 'cuda:0'))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cache = Path(os.environ.get('ARS_CACHE_ROOT', tmp.name))
        ex_g = compile_scene(scene, device='cuda:0', use_cuda_graph=True, checkpoints='boundaries', cache=cache)
        ex_e = compile_scene(scene, device='cuda:0', use_cuda_graph=False, cache=cache)
        self.addCleanup(ex_g.close)
        self.addCleanup(ex_e.close)
        self.assertTrue(ex_g.captured)
        ex_g.step(25)
        ex_e.step(25)
        self.assertEqual(ex_g.steps_replayed, 25)
        self.assertEqual(ex_g.steps_eager, 0)
        ckpt = ex_g.capture_checkpoint()
        ex_g.step(25)
        ex_e.step(25)
        # Rebuilt post-fracture topology also replays CUDA graphs.
        self.assertTrue(ex_g.captured)
        self.assertGreater(ex_g.steps_replayed, 0)
        self.assertEqual(ex_g.steps_eager, 0)
        self.assertEqual(len(ex_g.geometry.parts), len(ex_e.geometry.parts))
        self.assertGreater(len(ex_g.geometry.parts), 1)
        for field in ('body_q', 'body_qd'):
            a, b = getattr(ex_g.state_0, field).numpy(), getattr(ex_e.state_0, field).numpy()
            scale = np.maximum(1.0, np.maximum(np.abs(a), np.abs(b)))
            self.assertLessEqual(float(np.max(np.abs(a - b) / scale)), 1e-6, field)
        ref_q = ex_g.state_0.body_q.numpy().copy()
        ex_g.restore_checkpoint(ckpt)
        self.assertEqual(list(ex_g.geometry.parts), ['egg'])
        ex_g.step(25)
        np.testing.assert_allclose(ex_g.state_0.body_q.numpy(), ref_q, rtol=1e-6, atol=1e-6)
