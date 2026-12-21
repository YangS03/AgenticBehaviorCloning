"""control.raw: the control stack's pack limits and gravity feed-forward on a bare MuJoCo model (no Execution)."""
import unittest

import numpy as np

XML = """<mujoco><worldbody>
  <body name="link" gravcomp="1"><joint name="j1" type="hinge" axis="0 1 0"/>
    <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="1"/>
    <body name="finger" pos="0.3 0 0"><joint name="slide" type="slide" axis="0 0 1" range="0 0.04"/>
      <geom type="box" size="0.01 0.01 0.01" mass="0.1"/></body></body></worldbody>
  <tendon><fixed name="width"><joint joint="slide" coef="2"/></fixed></tendon>
  <actuator><position name="arm" joint="j1" kp="100" gear="2" ctrlrange="-3 3"/>
    <position name="grip" tendon="width" kp="50" ctrlrange="0 255"/></actuator></mujoco>"""
ROWS = [{'joint': 'j1', 'max_speed': {'value': 2.}, 'speed_unit': 'rad/s'},
        {'tendon': 'width', 'max_speed': {'value': 40.}, 'speed_unit': 'mm/s', 'stroke': {'value': 80., 'unit': 'mm'}}]


class RawControlTest(unittest.TestCase):
    def setUp(self):
        import mujoco
        self.mj = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.mj)

    def test_channel_limits_follow_the_actuator_law(self):
        from ars.base.contracts.robots.control import ACCEL_RAMP_S
        from ars.world.physics.control.raw import channel_limits
        speed, accel = channel_limits(self.mj, [0, 1], ROWS, fraction=0.5)
        self.assertAlmostEqual(speed[0], 0.5 * 2. * 2.)  # gear 2: input moves twice the joint
        self.assertAlmostEqual(speed[1], 0.5 * 0.04 * 255. / 0.08)
        self.assertAlmostEqual(accel[0], speed[0] / ACCEL_RAMP_S)

    def test_stroke_on_a_joint_row_scales_the_input_range(self):
        # A jaw on a hinge whose datasheet gives a linear opening speed (e.g. DH AG-95: 136 mm/s over 95 mm): the same
        # stroke rule as a tendon row, input span / stroke, on the Execution path and the raw path alike.
        from ars.world.physics.control.raw import channel_limits
        from ars.world.physics.control.stack import row_input_speed
        row = {'joint': 'j1', 'max_speed': {'value': 136.}, 'speed_unit': 'mm/s', 'stroke': {'value': 95.}}
        self.assertAlmostEqual(row_input_speed(row, 0., (-3., 3.)), 0.136 * 6. / 0.095)
        speed, _ = channel_limits(self.mj, [0], [row], fraction=1.)
        self.assertAlmostEqual(speed[0], 0.136 * 6. / 0.095, places=6)

    def test_refuses_a_row_without_speed(self):
        from ars.world.physics.control.raw import channel_limits
        with self.assertRaises(ValueError):
            channel_limits(self.mj, [0], [{'joint': 'j1'}])

    def test_gravity_feedforward_is_additive(self):
        import mujoco
        from ars.world.physics.control.raw import GravityFeedForward
        self.data.qpos[0] = 0.4
        mujoco.mj_forward(self.mj, self.data)
        feed = GravityFeedForward(self.mj, {'j1': 1.5, 'slide': 1.})
        self.data.qfrc_applied[:] = 0.25
        feed.apply(self.data)
        feed.apply(self.data)
        expected = 0.25 + 0.5 * self.data.qfrc_gravcomp[0]
        self.assertNotEqual(self.data.qfrc_gravcomp[0], 0.)
        np.testing.assert_allclose(self.data.qfrc_applied, [expected, 0.25])
        self.data.qfrc_applied[:] = 0.
        feed.forget()
        feed.apply(self.data)
        np.testing.assert_allclose(self.data.qfrc_applied[0], 0.5 * self.data.qfrc_gravcomp[0])


    def test_mujoco_ik_reaches_a_forward_kinematics_pose(self):
        import mujoco
        import torch
        from ars.world.physics.control.ik import MujocoDifferentialIK
        mj = mujoco.MjModel.from_xml_string("""<mujoco><compiler angle="radian"/><worldbody><body name="a">
          <joint name="s" type="hinge" axis="0 0 1" range="-3 3"/><geom type="capsule" size="0.02" fromto="0 0 0 0.3 0 0"/>
          <body name="b" pos="0.3 0 0"><joint name="e" type="hinge" axis="0 1 0" range="-2 2"/>
            <geom type="capsule" size="0.02" fromto="0 0 0 0.25 0 0"/><site name="tcp" pos="0.25 0 0"/></body></body></worldbody></mujoco>""")
        ik = MujocoDifferentialIK(mj, 'tcp', ['s', 'e'])
        goal = torch.tensor([[0.7, -0.5]])
        target, _ = ik._evaluate(np.zeros(mj.nq), goal)
        q, position, orientation, _ = ik.solve(np.zeros(mj.nq), torch.tensor([[0.2, 0.1]]), target)
        self.assertLess(float(position), 1e-4)
        self.assertLess(float(orientation), 1e-3)
        np.testing.assert_allclose(q.numpy(), goal.numpy(), atol=1e-3)


if __name__ == '__main__':
    unittest.main()
