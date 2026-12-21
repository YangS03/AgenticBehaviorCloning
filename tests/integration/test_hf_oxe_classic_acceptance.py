"""HF/OXE component acceptance; no dataset files are downloaded."""
import json
import os
import tempfile
from pathlib import Path
import unittest
import numpy as np
from test_panda_2f85_acceptance import Panda2F85Acceptance, run, DEVICE, cuda_available

class EmbodimentAcceptance(Panda2F85Acceptance):
    @classmethod
    def setUpClass(cls):
        cls.metrics = run(DEVICE, cls.pack, cls.closed, [1., 0., 0., 0.])
        line = json.dumps(cls.metrics, sort_keys=True)
        print(cls.pack + ' ACCEPTANCE ' + line, flush=True)
        Path(tempfile.gettempdir(), cls.pack + '-' + DEVICE.replace(':', '-') + '.json').write_text(line + '\n')

    def test_sweep(self):
        curve = np.asarray(self.metrics['curve_ctrl_gap_mm'])
        self.assertLessEqual(abs(curve[0, 1] - self.open_mm), 2.)
        self.assertLessEqual(abs(curve[-1, 1]), 2.)
        self.assertTrue(np.all(np.diff(curve[:, 1]) <= .1))

@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class Gen3Acceptance(EmbodimentAcceptance):
    pack, closed, open_mm = 'kinova-gen3-robotiq-2f85', 255., 85.

@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class IiwaAcceptance(EmbodimentAcceptance):
    pack, closed, open_mm = 'kuka-iiwa-14-robotiq-2f85', 255., 85.

@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class RizonAcceptance(EmbodimentAcceptance):
    pack, closed, open_mm = 'flexiv-rizon4-dh-ag95', .6396, 95.

@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class Gen3SixAcceptance(EmbodimentAcceptance):
    pack, closed, open_mm = 'kinova-gen3-6dof-robotiq-2f85', 255., 85.


@unittest.skipIf(DEVICE != 'cpu' and not cuda_available(), 'CUDA unavailable')
class JacoAcceptance(EmbodimentAcceptance):
    pack, closed, open_mm = 'kinova-jaco2-j2n6s200', 1., 175.


del EmbodimentAcceptance, Panda2F85Acceptance
