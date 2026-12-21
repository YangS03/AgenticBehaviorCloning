"""Plastic soft material (dough) on Newton's implicit MPM: a plate presses a block and lifts off; the block keeps the dent."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
DEMO = Path(__file__).resolve().parents[2] / 'examples/fluids-granular/dough-press/press.py'
spec = importlib.util.spec_from_file_location('dough_press', DEMO)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class DoughPress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        cls.addClassCleanup(tmp.cleanup)
        config, _ = load_project(demo.SCENE)
        e = compile_scene(config, device=DEVICE, use_cuda_graph=False,
                          cache=Path(os.environ.get('ARS_CACHE_ROOT', tmp.name)))
        cls.addClassCleanup(e.close)
        cls.m = demo.press(e)
        print(json.dumps(cls.m))

    def test_press_leaves_a_dent(self):
        m = self.m
        # Plate face reached 9.9 mm below the block top (servo lag ~0.1 mm); limits 9-11 mm.
        self.assertAlmostEqual(m['pressed_m'], .01, delta=.001, msg=m)
        # Permanent dent after release, relative to the rim: measured 8.0 mm (81 % of the press; the rest springs
        # back elastically). Limits 6-9.5 mm.
        self.assertGreater(m['dent_m'], .006, m)
        self.assertLess(m['dent_m'], .0095, m)
        # The rim stays put: measured 1.4 mm lower (bulge flattening); limit 3 mm.
        self.assertLess(m['rim_drop_m'], .003, m)

    def test_volume_is_kept(self):
        # Plastic flow is isochoric: mean det(F) measured 0.9996; limit 1 %.
        self.assertAlmostEqual(self.m['volume_ratio'], 1., delta=.01, msg=self.m)

    def test_healthy_and_at_rest(self):
        m = self.m
        self.assertEqual(m['nonfinite'], 0, m)
        self.assertEqual(m['pass_through'], 0, m)
        self.assertEqual(m['particles'], 3072, m)
        # Lowest particle centre measured 0.5 mm above the ground; nothing below -0.5 mm.
        self.assertGreater(m['lowest_z_m'], -.0005, m)
        # Settled 0.6 s after lift-off: fastest particle measured 0.03 mm/s; limit 5 mm/s.
        self.assertLess(m['speed_max_mps'], .005, m)


if __name__ == '__main__':
    unittest.main()
