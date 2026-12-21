import os
from dataclasses import replace
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2]/'examples/fluids-granular/contained-release'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class ReleaseReplay(unittest.TestCase):
    def test_gate_outflow(self):
        config, _ = load_project(SCENE/'scene.json')
        advance = run_path(str(SCENE/'drive.py'))['advance']
        for substeps in (4, 8):
            e = compile_scene(replace(config, substeps=substeps), device=DEVICE,
                              use_cuda_graph=DEVICE.startswith('cuda'), checkpoints='boundaries',
                              cache=Path(os.environ['ARS_CACHE_ROOT']))
            try:
                def row():
                    return e.snapshot()['particle_regions']['content']

                e.step()
                self.assertEqual(row()['active'], 0)
                sealed = e.capture_checkpoint()
                for replay in range(2):
                    if replay:
                        e.restore_checkpoint(sealed)
                    self.assertEqual(row()['emitter']['remaining_nl'], 12345678)
                    for _ in range(16):
                        advance(e)
                        if row()['active']:
                            break
                    state = row()
                    self.assertEqual(state['emitter']['emitted_nl'], 12345678)
                    self.assertEqual(state['emitter']['remaining_nl'], 0)
                    self.assertEqual(state['active'], e.model.particle_count)
                    q = e.state_0.particle_q.numpy()
                    self.assertTrue((np.abs(q[:, :2]) < .022).all())
                    self.assertTrue(((q[:, 2] > .13) & (q[:, 2] < .17)).all())
                    opened = e.capture_checkpoint()
                    for trial in range(2):
                        if trial:
                            e.restore_checkpoint(opened)
                        for _ in range(6):
                            advance(e)
                        positions = e.state_0.particle_q.numpy()
                        self.assertTrue((positions[:, 2] < .127).all())
                        self.assertTrue((np.abs(positions[:, :2]) < .022).all())
                        if not replay and not trial:
                            expected = positions.copy()
                        else:
                            np.testing.assert_array_equal(positions, expected)
                e.reset()
                self.assertEqual(row()['active'], 0)
            finally:
                e.close()
