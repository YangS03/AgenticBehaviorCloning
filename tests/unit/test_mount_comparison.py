from types import SimpleNamespace
import unittest

import mujoco

from ars.world.scene.mounts import compare_mounts


class MountComparison(unittest.TestCase):
    def test_two_mounts_with_obstacle(self):
        model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body name="wall" pos="0 0 1"><geom size=".1"/></body>
          <body name="base"><body name="tip"><joint name="slide" type="slide" axis="1 0 0" range="-.5 .5"/>
          <geom size=".05"/><site name="tcp"/></body></body></worldbody></mujoco>""")
        scene = SimpleNamespace(model=model, data=mujoco.MjData(model))
        rows = compare_mounts(scene, base='base', joints=['slide'], site='tcp',
                              mounts=[[0,0,1,0,0,0,1], [0,1,1,0,0,0,1]], targets=[[0,0,1],[.3,1,1,0,0,0,1]])
        self.assertEqual([(r['mount'], r['target']) for r in rows], [(0,0),(0,1),(1,0),(1,1)])
        self.assertEqual(rows[0]['obstacles'], ['wall'])
        self.assertEqual(rows[2]['obstacles'], [])
        self.assertGreater(rows[2]['position_error_m'], .9)
        self.assertLess(rows[3]['orientation_error_rad'], 1e-6)
        self.assertLess(rows[3]['position_error_m'], 1e-6)
