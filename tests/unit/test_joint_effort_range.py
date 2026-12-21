import unittest

import mujoco
import numpy as np

from ars.world.physics.probes.joint_torques import joint_effort_range


def model(joint='', actuators=''):
    return mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><body><joint name="j" axis="0 1 0" {joint}/>
        <geom size=".1" mass="1"/></body></worldbody><actuator>{actuators}</actuator></mujoco>''')


class JointEffortRange(unittest.TestCase):
    def saturated(self, m, sign):
        d = mujoco.MjData(m)
        d.ctrl[:] = sign * 1e6
        mujoco.mj_forward(m, d)
        return float(d.qfrc_actuator[0])

    def check(self, m, expected):
        self.assertEqual(joint_effort_range(m, 0), expected)
        if expected is not None and m.nu:
            low, high = sorted((self.saturated(m, -1), self.saturated(m, 1)))
            self.assertAlmostEqual(low, expected[0])
            self.assertAlmostEqual(high, expected[1])

    def test_joint_actuatorfrcrange_only(self):
        self.check(model('actuatorfrcrange="-87 87"', '<motor joint="j"/>'), (-87., 87.))

    def test_actuator_forcerange_scaled_by_gear(self):
        self.check(model('', '<motor joint="j" gear="2" forcerange="-12 10"/>'), (-24., 20.))
        self.check(model('', '<motor joint="j" gear="-2" forcerange="-12 10"/>'), (-20., 24.))

    def test_both_clamps_apply(self):
        self.check(model('actuatorfrcrange="-50 50"', '<motor joint="j" forcerange="-87 30"/>'), (-50., 30.))

    def test_driving_actuators_are_summed(self):
        self.check(model('', '<motor joint="j" forcerange="-3 3"/><motor joint="j" forcerange="-4 5"/>'), (-7., 8.))

    def test_unlimited(self):
        self.check(model('', '<motor joint="j"/>'), None)
        self.check(model(''), None)
        # one unlimited actuator leaves the joint unbounded unless the joint itself is limited
        self.check(model('', '<motor joint="j" forcerange="-3 3"/><motor joint="j"/>'), None)
        self.check(model('actuatorfrcrange="-9 9"', '<motor joint="j" forcerange="-3 3"/><motor joint="j"/>'), (-9., 9.))

    def test_newton_default_joint_range_is_undeclared(self):
        m = model('actuatorfrcrange="-1e6 1e6"', '<motor joint="j" forcerange="-12 12"/>')
        self.assertEqual(joint_effort_range(m, 0, unlimited=1e6), (-12., 12.))
        self.assertIsNone(joint_effort_range(model('actuatorfrcrange="-1e6 1e6"'), 0, unlimited=1e6))
        self.assertEqual(joint_effort_range(model('actuatorfrcrange="-87 87"'), 0, unlimited=1e6), (-87., 87.))

    def test_position_servo_menagerie_style(self):
        m = model('', '<position joint="j" kp="4500" kv="450" forcerange="-87 87"/>')
        self.assertEqual(joint_effort_range(m, 0), (-87., 87.))
        self.assertTrue(np.isfinite(self.saturated(m, 1)))


if __name__ == '__main__':
    unittest.main()
