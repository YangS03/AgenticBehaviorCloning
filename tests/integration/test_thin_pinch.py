"""Contact lift of a supported disk and mid-slide replay."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

from ars.world.robots.grasp import extract_object_geometry, introspect_hand
from ars.world.robots.grasp.thin_motion import PinchRun, ThinSupport
from ars.world.robots.grasp.thin_pinch import synthesize_thin_pinch


class ThinPinchTests(unittest.TestCase):
    def disk_scene(self, half_height):
        pack = Path(__file__).resolve().parents[2]/'content/robots/hands/wonik-allegro-right'
        xml = str(pack/json.loads((pack/'manifest.json').read_text())['entry'])
        model = mujoco.MjModel.from_xml_path(xml)
        hand = introspect_hand(model, json.loads((pack/'semantics.json').read_text()), model_xml=xml)
        m = mujoco.MjModel.from_xml_string(f"""
          <mujoco><worldbody><body name="disk" pos="0 0 {half_height}"><freejoint/>
            <geom type="cylinder" mass=".015" size=".022 {half_height}" friction=".45 .001 .0001"/>
          </body></worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        obj = extract_object_geometry(m, d, 'disk')
        return model, hand, obj

    def test_rim_lift_uses_stock_pads(self):
        model, hand, obj = self.disk_scene(.003)
        plan, world, result = next(synthesize_thin_pinch(model, hand, obj, ThinSupport()))
        for f in hand.select_fingers(plan.fingers):
            tip = model.body(f.tip_body_id)
            self.assertEqual(world.mj_model.body(tip.name).geomnum[0], tip.geomnum[0])
        self.assertTrue(result['passed'])

    def test_stock_hand_slide_lift_and_restore(self):
        model, hand, obj = self.disk_scene(.0015)
        support = ThinSupport(edge_m=.024)
        plan, world, result = next(synthesize_thin_pinch(model, hand, obj, support))
        run = PinchRun(model, world, plan)
        for _ in range(360):
            run.step()
        saved = run.checkpoint()
        self.assertGreater(run.data.xpos[world.obj_bid, 0], .003)
        self.assertTrue(run.execute()['passed'])
        end = run.data.qpos.copy()
        run.restore(saved)
        self.assertAlmostEqual(run.execute()['lift_m'], result['lift_m'])
        np.testing.assert_allclose(run.data.qpos, end, atol=1e-8)
