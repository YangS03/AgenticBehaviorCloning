"""Initial position servo targets and explicit controls."""
import unittest

import mujoco
import numpy as np

from ars.base.contracts.scene.initial_state import initial_keyframe


def arm(gear=1):
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0"/>
      <worldbody>
        <body><joint name="j1" axis="0 0 1"/><geom size=".05"/>
          <body pos=".3 0 0"><joint name="j2" axis="0 0 1"/><geom size=".05"/>
            <site name="tip" pos=".3 0 0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="a1" joint="j1" kp="100" kv="10" gear="{gear}" ctrlrange="-1 1"/>
        <position name="a2" joint="j2" kp="100" kv="10"/>
      </actuator>
      <keyframe><key name="home" qpos="0 0" ctrl="0 0"/></keyframe>
    </mujoco>""")


class InitialState(unittest.TestCase):
    def test_position_targets_hold(self):
        for gear in (1, 2):
            with self.subTest(gear=gear):
                model = arm(gear)
                data = initial_keyframe(model, "home", {"j1": .3, "j2": -.2})
                np.testing.assert_allclose(data.ctrl, [.3 * gear, -.2])
                mujoco.mj_forward(model, data)
                start = data.site_xpos.copy()
                for _ in range(200):
                    mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)
                self.assertLess(float(np.linalg.norm(data.site_xpos - start)), .001)

    def test_explicit_ctrl_wins(self):
        data = initial_keyframe(arm(), "home", {"j1": .3}, ctrl={"a1": .1})
        self.assertAlmostEqual(data.ctrl[0], .1)

    def test_clamp_is_reported(self):
        with self.assertWarnsRegex(RuntimeWarning, "initial ctrl clamped: a1: 1.2 -> 1.0"):
            data = initial_keyframe(arm(2), "home", {"j1": .6})
        self.assertEqual(data.ctrl[0], 1.)

    def test_joint_equality_dependents_follow_their_driver(self):
        """A mimic finger (joint1 = -joint2, PiPER X style) follows a driver set alone; an explicit value is kept."""
        model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody><body>
            <body><joint name="f1" type="slide" range="0 .05"/><geom size=".01"/></body>
            <body><joint name="f2" type="slide" range="-.05 0"/><geom size=".01"/></body>
            <body><joint name="f3" type="slide" range="0 .1"/><geom size=".01"/></body>
          </body></worldbody>
          <equality><joint joint1="f2" joint2="f1" polycoef="0 -1 0 0 0"/><joint joint1="f3" joint2="f2" polycoef="0 -2 0 0 0"/></equality>
          <keyframe><key name="home" qpos="0 -.04 0"/></keyframe>
        </mujoco>""")
        data = initial_keyframe(model, "home", {"f1": .03})
        np.testing.assert_allclose(data.qpos, [.03, -.03, .06])
        data = initial_keyframe(model, "home", {"f1": .03, "f2": -.01})
        np.testing.assert_allclose(data.qpos, [.03, -.01, .02])


if __name__ == "__main__":
    unittest.main()
