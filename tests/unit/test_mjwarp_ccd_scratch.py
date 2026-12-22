"""Convex collision scratch of MuJoCo-Warp: one set per contact buffer, results as with fresh arrays."""
import gc
import unittest
import unittest.mock

SCENE = """
<mujoco><option timestep="0.002"/><worldbody>
  <geom type="plane" size="1 1 .1"/>
  <body pos="0 0 .049"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
  <body pos=".01 .02 .147" euler="10 0 20"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
  <body pos=".2 0 .05" euler="80 5 0"><freejoint/><geom type="cylinder" size=".05 .04"/></body>
  <body pos=".29 .01 .05"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
</worldbody></mujoco>
"""


class CcdScratch(unittest.TestCase):
    def setUp(self):
        from mujoco_warp._src import collision_convex, collision_driver
        from ars.world.physics.backends.mujoco import mjwarp_ccd_scratch
        self.convex, self.driver, self.patch = collision_convex, collision_driver, mjwarp_ccd_scratch
        current = collision_convex.prepare_convex_context
        self.upstream = getattr(current, '__wrapped__', current)
        self.addCleanup(self.use, current)

    def use(self, function):
        self.convex.prepare_convex_context = self.driver.prepare_convex_context = function

    def roll(self, between=lambda data: None):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        with wp.ScopedDevice('cpu'):
            host = mujoco.MjModel.from_xml_string(SCENE)
            model, data = mjw.put_model(host), mjw.make_data(host, nconmax=64, njmax=256)
            for _ in range(20):
                mjw.step(model, data)
                between(data)
            return data, data.qpos.numpy().tobytes(), int(data.nacon.numpy()[0])

    def spoil(self, data):
        """Leftovers of a pass must not reach the next one."""
        (arrays,) = self.patch._KEPT[data.contact.dist].values()
        for value in arrays.values():
            value.fill_(7)

    def test_same_results_with_one_set_per_buffer(self):
        self.use(self.upstream)
        _, expected, contacts = self.roll()
        self.assertGreater(contacts, 4)
        self.patch.install()
        self.patch.install()  # idempotent
        before = len(self.patch._KEPT)
        data, result, _ = self.roll(self.spoil)
        self.assertEqual(result, expected)
        self.assertEqual(len(self.patch._KEPT), before + 1)
        del data
        gc.collect()
        self.assertEqual(len(self.patch._KEPT), before)

    def test_large_scratch_is_not_kept(self):
        self.use(self.upstream)
        self.patch.install()
        with unittest.mock.patch.object(self.patch, 'KEEP_BYTES', 0):
            data, _, _ = self.roll()
        self.assertEqual(self.patch._KEPT[data.contact.dist], {})


if __name__ == '__main__':
    unittest.main()
