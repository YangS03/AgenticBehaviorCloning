"""Scripted pressure and valve dispensing through the two-way particle coupler."""
import os
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]/'examples/fluids-granular/emitters'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class Dispensing(unittest.TestCase):
    def test_milk_cohort_spread(self):
        config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco',
            control_hz=60, substeps=4, particles=[dict(name='milk', material='milk', spacing_m=.0025,
                fill=dict(volume_ml=8., emitter=dict(pos=[0, 0, .2], radius_m=.0085, flow_ml_s=32.)))],
            particle_options=dict(min_rtf=.001)))
        sim = compile_scene(config, device=DEVICE, use_cuda_graph=DEVICE.startswith('cuda'),
                            cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(sim.close)
        start = 0
        for _ in range(12):
            sim.step()
            stop = sim.snapshot()['particle_regions']['milk']['emitter']['emitted_count']
            self.assertIn(stop-start, (34, 35))
            self.assertGreater(np.ptp(sim.state_0.particle_q.numpy()[start:stop, 2]), .001)
            start = stop

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'CUDA graph checkpoints')
    def test_checkpoint_follows_own_graph_changes(self):
        """A graph the execution drops or recaptures itself keeps checkpoints valid; a foreign graph does not."""
        config = SceneConfig.from_dict(dict(schema_version=1, bodies=[], solver='mujoco',
            control_hz=60, substeps=4, particles=[dict(name='milk', material='milk', spacing_m=.0025,
                fill=dict(volume_ml=8., emitter=dict(pos=[0, 0, .2], radius_m=.0085, flow_ml_s=32.)))],
            particle_options=dict(min_rtf=.001)))
        e = compile_scene(config, device=DEVICE, use_cuda_graph=True, checkpoints='boundaries',
                          cache=Path(os.environ['ARS_CACHE_ROOT']))
        self.addCleanup(e.close)

        def advance(count):
            for _ in range(count):
                e.step()
            return e.state_0.particle_q.numpy().copy()
        advance(4)
        e.invalidate_graph()
        self.assertFalse(e.captured)
        pending = e.capture_checkpoint()  # dropped, not captured again yet
        expected = advance(5)
        self.assertTrue(e.captured)
        point = e.capture_checkpoint()  # captured again
        later = advance(3)
        e.restore_checkpoint(point)
        np.testing.assert_array_equal(advance(3), later)
        e.restore_checkpoint(pending)
        np.testing.assert_array_equal(advance(5), expected)
        graph, e._graph = e._graph, object()
        try:
            with self.assertRaisesRegex(ValueError, 'graph owner'):
                e.restore_checkpoint(point)
        finally:
            e._graph = graph

    def replay(self, name, first, end):
        drive = runpy.run_path(str(ROOT/'run.py'))['drive']
        config, _ = load_project(ROOT/name/'scene.json')
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(tmp.cleanup)
        e = compile_scene(config, device=DEVICE, use_cuda_graph=DEVICE.startswith('cuda'),
                          checkpoints='boundaries', cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)))
        self.addCleanup(e.close)
        def advance(a, b):
            for i in range(a, b):
                drive(e, name, i)
            row = e.snapshot()['particle_regions'][config.particles[0].name]
            return row, e.state_0.particle_q.numpy().copy(), e.solver.feed.array.numpy().copy()
        before = advance(0, first)
        if name == "bottle":
            z = before[1][:before[0]["active"], 2]
            self.assertLess(np.diff(np.sort(z)).max(), .006)
        point = e.capture_checkpoint()
        row, q, force = advance(first, end)
        self.assertTrue(np.any(force))
        e.restore_checkpoint(point)
        if DEVICE.startswith('cuda'):
            import warp as wp
            from ars.world.physics.core.render_export import export_particle_surface, export_render_scene
            splat, = export_render_scene(e).particle_splats
            self.assertEqual(splat[5], 'refractive_surface')
            self.assertEqual(splat[6], name == "tap")
            mesh = export_particle_surface(splat, e.model.device)
            vertices = wp.zeros(mesh.max_verts, dtype=wp.vec3, device=DEVICE)
            indices = wp.zeros(mesh.max_tris*3, dtype=int, device=DEVICE)
            _, triangles = mesh.write(e.model, e.state_0, vertices, indices)
            self.assertGreater(triangles, 0)
        replay, q2, force2 = advance(first, end)
        self.assertEqual(row, replay)
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(force, force2)
        self.assertGreater(row['emitter']['target_ml'], before[0]['emitter']['target_ml'])
        self.assertLessEqual(row['emitter']['target_ml'], row['emitter']['emitted_ml'])
        if name == 'tap' and DEVICE.startswith('cuda'):
            drops, positions, _ = advance(end, 83)
            last = positions[drops['active']-39:drops['active']].reshape(3, 13, 3)
            self.assertLess(np.ptp(last, axis=1).max(), .007)
            self.assertGreater(np.diff(last[:, :, 2].mean(axis=1)).min(), .008)
            final = advance(83, 105)[0]
            self.assertGreater(final['volumes_ml']['rig/glass'], 90.)
            self.assertEqual(final['fractions']['rig/glass'], 1.)
        e.reset()
        self.assertEqual(advance(0, first)[0], before[0])
        return row, q[:row['active']]

    @unittest.skipUnless(DEVICE.startswith('cuda'), 'implicit MPM on CUDA')
    def test_pressure(self):
        row, q = self.replay('bottle', 20, 84)
        self.assertGreater(row['emitter']['target_ml'], 11.)
        self.assertGreater(q[:, 2].max(), .028)

    def test_valve(self):
        row, q = self.replay('tap', 5, 16)
        self.assertGreater(row['volumes_ml']['rig/glass'], 3.)

        def width(z):
            band = q[np.abs(q[:, 2]-z) < .009, :2]
            return np.linalg.norm(band.std(axis=0))
        self.assertLess(width(.135), .94*width(.19))
