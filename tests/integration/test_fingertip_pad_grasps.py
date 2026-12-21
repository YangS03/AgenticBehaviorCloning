"""The library's curved Sharpa fingertips and flat LEAP tips hold the Station 4 needle."""
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PaddedPinchTests(unittest.TestCase):
    def test_synthesized_needle_lifts(self):
        trial = runpy.run_path(str(ROOT / 'examples/mechanics/fingertip-pads/pinch.py'))['trial']
        for name in ('leap-hand-right', 'sharpa-wave-left', 'sharpa-wave-right'):
            with self.subTest(pack=name):
                result = trial(ROOT / "content/robots/hands" / name, 'needle')
                self.assertTrue(any(check['passed'] for check in result['checks']), result)
