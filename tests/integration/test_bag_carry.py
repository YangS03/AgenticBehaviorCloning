"""Load transfer through the handles or the sliding hem, including a mid-flight replay."""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.records.artifacts import RunContext

EXAMPLE = Path(__file__).resolve().parents[2]/'examples/soft-goods/bags/run.py'


@unittest.skipUnless(os.environ.get('ARS_TEST_DEVICE', '').startswith('cuda') and importlib.util.find_spec('uipc'),
                     'CUDA and pyuipc required')
class BagCarryTest(unittest.TestCase):
    def carry(self, style):
        spec = importlib.util.spec_from_file_location('bag_carry', EXAMPLE)
        example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(example)
        ctx = RunContext.create(task_id='bag-carry', candidate_commit='0'*40)
        with tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP')) as folder:
            result = example.run(Path(folder), style, ctx.cache)
        self.assertTrue(result['arrival']['carried'])
        self.assertEqual(result['retained'], 3)
        self.assertEqual(result['intersections'], 0)
        self.assertAlmostEqual(result['load_N'], 6.35 if style == 'drawstring' else 3.56, delta=.1)
        self.assertLess(result['replay_error'], .0005)
        self.assertLess(result['reset_error'], 1e-6)
        return result

    def test_handles(self):
        self.carry('loops')

    def test_drawstring(self):
        result = self.carry('drawstring')
        self.assertTrue(result['arrival']['closed'])
        self.assertLess(result["arrival"]["width"], .02)
        self.assertGreater(result['released']['width'], .13)
