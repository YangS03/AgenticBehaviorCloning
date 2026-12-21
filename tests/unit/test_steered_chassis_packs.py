from pathlib import Path
import unittest

import mujoco
import numpy as np


PACKS = Path(__file__).resolve().parents[2]/'content/robots/mobile_bases'


class ChassisPacks(unittest.TestCase):
    def test_kmp_housing_visible_above_wheels(self):
        pack = PACKS/'kuka-kmp-200'
        model = mujoco.MjModel.from_xml_path(str(pack/'kuka-kmp-200/model.xml'))
        hull=model.geom('hull2').id
        visual=model.geom('visual_hull2').id
        self.assertEqual(model.geom_bodyid[visual],model.geom_bodyid[hull])
        self.assertEqual(model.geom_contype[visual],0)
        self.assertEqual(model.geom_conaffinity[visual],0)
        self.assertGreater(model.geom_rgba[visual,3],0.)
        np.testing.assert_allclose(model.geom_size[visual],model.geom_size[hull])
        np.testing.assert_allclose(model.geom_pos[visual],model.geom_pos[hull])
