import json
import os
import unittest
from pathlib import Path
import tempfile

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene


class BoilingCheckpoint(unittest.TestCase):
    def test_boiling_rate_and_replay(self):
        raw = json.loads((Path(__file__).resolve().parents[2] / "examples/fluids-granular/boiling/scene.json").read_text())
        cache = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(cache.cleanup)
        for hz in (60, 120):
            raw['control_hz'] = hz
            ex = compile_scene(SceneConfig.from_dict(raw), device=os.environ.get('ARS_TEST_DEVICE', 'cpu'),
                               use_cuda_graph=False, checkpoints='boundaries', cache=Path(os.environ.get('ARS_CACHE_ROOT', cache.name)))
            try:
                ledger = ex.solver.lifecycle
                phase = ledger.extensions['water']
                ex.step(5 * hz)
                cool_vapor = int(ledger.evaporated_q.numpy()[0])
                self.assertGreater(cool_vapor, 0)
                self.assertLess(cool_vapor, 500)
                ex.reset()
                phase.temperature_c.fill_(100.)
                for _ in range(hz // 12):
                    ex.step()
                saved = ex.capture_checkpoint()
                for _ in range(hz // 12):
                    ex.step()
                vapor = int(ledger.evaporated_q.numpy()[0])
                self.assertAlmostEqual(vapor, 500_000, delta=1)
                self.assertEqual(ledger.rem_q.numpy().sum() + vapor, ledger.init_vol_q_host.sum())
                self.assertAlmostEqual(phase.vapor_mass_kg, 0.0005, delta=1e-9)
                row = ex.snapshot()['particle_regions']['water']
                self.assertAlmostEqual(row['volumes_ml']['@evaporated'], vapor * 1e-6)
                end = ex.capture_checkpoint()
                ex.reset()
                self.assertTrue(np.all(phase.temperature_c.numpy() == 20.))
                self.assertEqual(int(ledger.evaporated_q.numpy()[0]), 0)
                ex.restore_checkpoint(saved)
                for _ in range(hz // 12):
                    ex.step()
                self.assertEqual(end.fields, ex.capture_checkpoint().fields)
                print(f'{hz} Hz cool={cool_vapor} vapor={vapor} ledger_error_nl=0')
            finally:
                ex.close()
