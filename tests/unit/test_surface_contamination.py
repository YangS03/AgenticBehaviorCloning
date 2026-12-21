import json
import unittest
from unittest.mock import AsyncMock

import numpy as np

from ars.front.agent_terminal.backend import tags
from ars.front.agent_terminal.tools.core import ArsTools
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.effects.common.wiping.contamination import Stroke, SurfaceField
from ars.base.tasks.definition import Goal


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.field = SurfaceField({}, np.array([[0,0,0],[.2,0,0],[.2,.2,0],[0,.2,0]]),
                                  np.array([[0,1,2],[0,2,3]]), np.array([[0,0],[1,0],[1,1],[0,1]]))
        self.tool = {"class":"sponge","min_load":.2,"reference_load":2.,"rate":40.,"radius":.012}

    def stroke(self, distance, load):
        self.field.wipe(Stroke(np.array([.155,.105,0]),np.array([distance,0,0]),np.array([0,0,1]),load),self.tool)

    def test_stroke_cleans_swept_texels(self):
        self.stroke(.1,2.)
        x,y,_ = self.field.xyz.transpose(2,0,1)
        middle = (x>.055)&(x<.155)&(abs(y-.105)<.008)
        self.assertTrue(middle.any())
        np.testing.assert_array_equal(self.field.mask[middle],0.)
        np.testing.assert_array_equal(self.field.mask[abs(y-.105)>.02],1.)

    def test_stationary(self):
        self.stroke(0.,2.)
        np.testing.assert_array_equal(self.field.mask,self.field.initial)

    def test_low_load(self):
        self.stroke(.1,.1)
        np.testing.assert_array_equal(self.field.mask,self.field.initial)

    def test_published_mask_tracks_surface_revision(self):
        import base64
        import zlib
        from ars.app.runtime.session.bus import SimBus
        from ars.world.physics.effects.common.wiping.wiping import Wiping

        self.field.spec["name"] = "panel"
        wiping = Wiping.__new__(Wiping)
        wiping.fields, wiping._snapshots = {0: self.field}, {}
        bus = SimBus()

        def publish(step):
            bus.publish(dict(generation=0, step=step, **wiping.snapshot()))
            return bus.wait_for_publish(after=step, timeout=0)[1]["surface_state"]["panel"]

        first = publish(0)
        steady = publish(1)
        self.assertNotIn("mask", steady)
        self.assertEqual(steady["remaining"], first["remaining"])
        self.stroke(.1, 2.)
        changed = publish(2)
        self.assertGreater(changed["revision"], first["revision"])
        pixels = np.frombuffer(zlib.decompress(base64.b64decode(changed["mask"])), dtype=np.uint8)
        np.testing.assert_array_equal(pixels, np.rint(self.field.mask.ravel() * 255))
        publish(3)
        self.assertEqual(bus.wait_for_publish(after=1, timeout=0)[1]["surface_state"]["panel"], changed)

    def test_goal_threshold(self):
        goal = Goal.parse(dict(kind="surface_clean",surface="panel",region="edge",threshold=.2))
        evaluate = GoalEvaluator(goal)
        for fraction, success in ((.20001,False),(.2,True),(.1,True)):
            state = {"surface_state":{"panel":{"remaining":1.,"regions":{"edge":fraction}}}}
            self.assertEqual(evaluate(state).success,success)


class SurfaceToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_tiers(self):
        bridge = AsyncMock()
        bridge.state.return_value = {"generation":1}
        data = dict(surfaces=[dict(surface="panel",remaining=.3,regions={"edge":.2},mask_png="abc")],soft_contact_reason=None)
        bridge.read.return_value = dict(status="APPLIED",data=data)
        tools = ArsTools(bridge,AsyncMock())
        for tier in (1,2):
            output, failed = await tools.call("ars_surface_state",{"mask":True},tags.access(tier))
            self.assertFalse(failed,output)
            self.assertEqual(json.loads(output),data)
        self.assertNotIn("ars_surface_state",{t["name"] for t in tools.catalogue(tags.access(3))})
        _, failed = await tools.call("ars_surface_state",{},tags.access(3))
        self.assertTrue(failed)
        self.assertEqual(bridge.read.await_count,2)
