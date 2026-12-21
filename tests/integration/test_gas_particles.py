"""A passive plume under a free lid in gravity-free rigid dynamics."""
import json
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.state import validate_state
from ars.world.scene.compiler import compile_scene

SCENE = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/gas-lid/scene.json'


class GasLid(unittest.TestCase):
    def test_ledger_and_replay(self):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        means = []
        for hz in (40, 80):
            scene = SceneConfig.from_dict({**json.loads(SCENE.read_text()), 'control_hz': hz})
            e = compile_scene(scene, device=device, use_cuda_graph=device != 'cpu',
                              cache=Path(os.environ['ARS_TEST_TMP']), checkpoints='boundaries')
            self.addCleanup(e.close)
            gas = effect(e, 'gas')
            start = e.state_0.body_q.numpy().copy()
            e.step(hz)
            saved = e.capture_checkpoint()
            for _ in range(2*hz):
                e.step()
                p, _, fade, _ = gas.cloud_splats()
                inside = (abs(p[:, 0]) < .10) & (abs(p[:, 1]) < .07)
                self.assertFalse((inside & (p[:, 2] > .194001) & (p[:, 2] < .205999)).any())
            ledger = validate_state(e.snapshot())['gas']
            self.assertEqual(ledger['lifetime_s'], 2.)
            self.assertEqual([ledger[k] for k in ('emitted', 'live', 'expired')], [480, 320, 160])
            self.assertGreater(np.ptp(p[(abs(p[:, 2]-.194) < .002), 0]), .08)
            self.assertGreater(np.count_nonzero(~inside & (p[:, 2] > .22)), 30)
            np.testing.assert_array_equal(e.state_0.body_q.numpy(), start)
            self.assertLess(fade[0], .01)
            self.assertEqual(fade[-1], 1.)
            means.append(p[:, 2].mean())
            e.restore_checkpoint(saved)
            e.step(2*hz)
            np.testing.assert_array_equal(gas.cloud_splats()[0], p)
            self.assertEqual(gas.snapshot()['gas'], ledger)
            e.reset()
            self.assertEqual(gas.snapshot()['gas']['emitted'], 0)
            print(hz, ledger, 'mean height', means[-1])
        self.assertLess(abs(means[1]-means[0]), .02)
