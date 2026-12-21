"""Grasp acceptance of whole-robot packs with a built-in gripper (content/robots, Menagerie source) on the Panda/2F-85 rig."""
import json
import tempfile
from pathlib import Path
import unittest
import numpy as np
from test_panda_2f85_acceptance import Panda2F85Acceptance, run, DEVICE, cuda_available


class BuiltinAcceptance(Panda2F85Acceptance):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run(DEVICE, cls.pack, cls.closed, cls.quaternion, cls.open_ctrl)
        line = json.dumps(cls.metrics, sort_keys=True)
        print(cls.pack + ' ACCEPTANCE ' + line, flush=True)
        Path(tempfile.gettempdir(), cls.pack + '-' + DEVICE.replace(':', '-') + '.json').write_text(line + '\n')

    def test_sweep(self):
        curve = np.asarray(self.metrics['curve_ctrl_gap_mm'])
        self.assertLessEqual(abs(curve[0, 1] - self.open_mm), 2.)
        self.assertLessEqual(abs(curve[-1, 1]), 2.)
        self.assertTrue(np.all(np.diff(curve[:, 1]) <= .1))


@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class FrankaHandAcceptance(BuiltinAcceptance):
    # Franka Hand travel span 80 mm (product manual 1.0); ctrl 255 opens, 0 closes.
    pack, closed, open_ctrl, open_mm, quaternion = 'franka-panda', 0., 255., 80., [1., 0., 0., 0.]

    def test_five_second_hold(self):
        self.assertLess(self.metrics["grasp"]["hold_slip_m"], .00025)  # peak TCP-relative travel, m


@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class Z1GripperAcceptance(BuiltinAcceptance):
    # Jaw closing along world y, pitched 20 degrees toward the base: a top-down jaw at x .45 is outside the Z1 wrist
    # range. Open gap: the model's stator-to-mover pad distance at the -87.7 degree jaw limit (Unitree gives only 90 deg).
    pack, closed, open_ctrl, open_mm = 'unitree-z1-gripper', .0129, -1.53134, 99.4
    quaternion = [-0.57922797, 0.40557979, 0.40557979, 0.57922797]


del BuiltinAcceptance, Panda2F85Acceptance
