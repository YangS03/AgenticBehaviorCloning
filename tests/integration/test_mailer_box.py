"""The playground mailer box (MuJoCo 4 springyield creases) through ARS on MuJoCo C (cpu) and MuJoCo-Warp (cuda:0).

Both blanks are folded the same way by scripted paddles, then released. Plastic creases must keep their folds (spring
rest = peak - yield angle, every panel still near upright) and the closed box must stay closed (lid flat, held by the
contact-only tuck lock); the elastic twin must spring open."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import warp as wp

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('mailer_box_example', ROOT / 'examples/articulated/mailer-box/run.py')
EXAMPLE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EXAMPLE)


class MailerBox(unittest.TestCase):
    def check(self, device):
        with tempfile.TemporaryDirectory() as tmp:
            report = EXAMPLE.run(tmp, device=device)
        plastic, elastic, yield_deg = report['plastic'], report['elastic'], report['yield_deg']
        for name, crease in plastic['creases'].items():
            with self.subTest(crease=name):
                self.assertAlmostEqual(crease['rest_deg'], crease['peak_deg'] - yield_deg, delta=.1)   # ideal plasticity
                self.assertGreater(crease['final_deg'], 80.)              # the fold is kept
                self.assertLess(crease['springback_deg'], 15.)
        self.assertGreater(plastic['tuck_depth_mm_final'], 40.)          # tuck still inside the front wall
        self.assertLess(plastic['lid_gap_mm']['max_after'], 3.)          # the tuck lock keeps the lid flat
        self.assertLess(elastic['creases']['lid']['final_deg'], 45.)     # the elastic lid springs open
        self.assertLess(elastic['tuck_depth_mm_final'], 0.)              # and its tuck comes out
        self.assertGreater(elastic['lid_gap_mm']['final'], 100.)
        self.assertLess(elastic['creases']['inner_l']['final_deg'], 30.)
        self.assertLess(elastic['creases']['inner_r']['final_deg'], 30.)

    def test_cpu(self):
        self.check('cpu')

    @unittest.skipUnless(wp.get_cuda_device_count(), 'CUDA unavailable')
    def test_cuda(self):
        self.check('cuda:0')


if __name__ == '__main__':
    unittest.main()
