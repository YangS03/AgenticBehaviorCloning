"""Shared topology and neutral axes, independent of the viewport GPU."""
from pathlib import Path
import tempfile
import unittest

import numpy as np


class SegmentedStrip(unittest.TestCase):
    def test_bent_skin_and_restore(self):
        import warp as wp
        from ars.base.contracts.scene.config import SceneConfig
        from ars.base.contracts.scene.robots import ModelRobotInstance
        from ars.world.assets.build.pack import build
        from ars.world.assets.mjcf.strip import segmented_strip
        from ars.world.render.deformables import Surfaces
        from ars.world.render.scene import render_scene
        from ars.world.scene.compiler import compile_scene

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / 'source'
            folder.mkdir()
            (folder / 'model.xml').write_text(segmented_strip(
                [.033, .035, .038], [.035, .058, .08, .03], .0048, mass=.02,
                stiffness=.034, damping=.00048, limit=1.05, rgb=(.8, .7, .6)))
            report = build(root / 'scene', 'sole', dict(kind='mjcf', dir=str(folder), entry='model.xml'))
            obj = ModelRobotInstance('sole', str(root / 'scene' / report['pack']), report['pack_sha256'],
                                     str(root / 'scene'), position=(0., 0., .3), initial_joints={'bend1': 1.05})
            scene = SceneConfig(bodies=(), objects=(obj,), solver='mujoco')
            execution = compile_scene(scene, device='cpu', use_cuda_graph=False, cache=root / 'cache', checkpoints=True)
            surfaces = Surfaces(render_scene(execution), 'cpu')
            (_, count, faces, _, _), = surfaces.rows
            edges = np.vstack([faces[:, [i, (i+1) % 3]] for i in range(3)])
            self.assertEqual(sorted(map(tuple, edges)), sorted(map(tuple, edges[:, ::-1])))
            self.assertEqual(count - len(edges)//2 + len(faces), 2)
            vertices = wp.empty(count, dtype=wp.vec3, device='cpu')

            def draw():
                with execution.read_state() as state:
                    surfaces.write(execution.model, state, vertices)
                return vertices.numpy().copy()

            initial = draw()
            ring = initial[12:16]
            np.testing.assert_allclose(ring.mean(0), [0., .033, .3], atol=1e-7)
            np.testing.assert_allclose(ring[2]-ring[1], .0024*np.array([0, -np.sin(1.05), 1+np.cos(1.05)]), atol=1e-7)
            saved = execution.capture_checkpoint()
            execution.step(3)
            self.assertGreater(np.max(abs(draw()-initial)), 1e-6)
            execution.restore_checkpoint(saved)
            np.testing.assert_allclose(draw(), initial, atol=1e-7)
            execution.reset()
            np.testing.assert_allclose(draw(), initial, atol=1e-7)
