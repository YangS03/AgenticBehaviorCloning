"""Strategy choice on a finite support."""
import unittest

import mujoco
from ars.world.robots.grasp import extract_object_geometry
from ars.world.robots.grasp.thin_motion import ThinSupport


class StrategyTests(unittest.TestCase):
    def test_edge_drag_limit_and_stop(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <geom name="desk" type="box" size=".3 .2 .02" pos="0 0 -.02" friction=".3"/>
              <geom name="rail" type="box" size=".3 .01 .01" pos="0 .142 .01"/>
              <body name="part" pos="0 .176 .003"><freejoint/>
                <geom type="cylinder" mass=".015" size=".022 .003"/>
              </body>
            </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        obj = extract_object_geometry(model, data, 'part')
        support = ThinSupport.from_scene(model, data, obj, 'desk', wall='rail')
        self.assertEqual(support.direction, (0, 1))
        self.assertEqual(list(support.strategies(obj)), ['edge'])
        obj.mass_kg = .2
        self.assertEqual(list(support.strategies(obj)), ['rim'])
