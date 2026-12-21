import math
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.state import validate_state
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2]/'examples/fluids-granular/thermal-pan/scene.json'
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')


class ThermalField(unittest.TestCase):
    def test_pan(self):
        cache = os.environ.get('ARS_CACHE_ROOT') or self.enterContext(tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')))
        for material in (('water', 'dough') if DEVICE.startswith('cuda') else ('water',)):
            with self.subTest(material=material):
                raw = json.loads(SCENE.read_text())
                raw['particles'][0]['material'] = material
                config = SceneConfig.from_dict(raw)
                e = compile_scene(config, device=DEVICE, cache=Path(cache),
                                  use_cuda_graph=False, checkpoints='boundaries')
                try:
                    field = effect(e, 'thermal')
                    e.step()
                    saved = e.capture_checkpoint()
                    e.step()
                    row = e.snapshot()
                    expected = 350. - 60.*math.exp(-2./config.control_hz)
                    validate_state(row)
                    goal = Goal.parse(dict(kind='temperature', subject='block', lower=expected-1.e-7, upper=expected+1.e-7))
                    self.assertTrue(GoalEvaluator(goal)(row).success)
                    self.assertAlmostEqual(row['temperature_k']['block'], expected)
                    np.testing.assert_allclose(field.particle_temperature.numpy(), expected, atol=1.e-8, rtol=0)
                    energy = row['thermal_energy_j']
                    self.assertAlmostEqual(energy['heater']-energy['ambient_loss'], energy['stored_change'])
                    e.restore_checkpoint(saved)
                    e.step()
                    self.assertEqual(field.snapshot(), {key: row[key] for key in field.snapshot()})
                    e.reset()
                    np.testing.assert_array_equal(field.particle_temperature.numpy(), 290.)
                finally:
                    e.close()
