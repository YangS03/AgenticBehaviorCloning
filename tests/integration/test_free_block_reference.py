"""The free-block grasp check compares the compiled pack with a native reference under the same scene contracts."""
import os
from pathlib import Path
import tempfile
import unittest

from ars.app.evaluation.robots.free_block import free_block
from ars.base.project.loading import load_project
from ars.base.contracts.robots.acceptance import CLAMP_JOINT, CLAMP_OBJECT_M

REPO = Path(__file__).resolve().parents[2]


class FreeBlockReferenceTests(unittest.TestCase):
    def test_franka_fingers_track_the_native_reference(self):
        # The native side once kept MuJoCo's contact defaults while the compiled scene applied the ARS ones
        # (solref/solimp, free-body condim and angular friction): the fingers diverged by ~2e-3 rad at contact.
        config, _ = load_project(REPO / 'tests/fixtures/franka-panda.json')
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as tmp:
            result = free_block(config, Path(tmp), None, 'cpu')
        self.assertEqual(result['status'], 'PASS', result.get('failed', result['joint_max']))
        self.assertLessEqual(result['joint_max'], CLAMP_JOINT)
        self.assertLessEqual(result['object_position_max_m'], CLAMP_OBJECT_M)


if __name__ == '__main__':
    unittest.main()
