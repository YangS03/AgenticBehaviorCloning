"""Check the effective mecanum hinge against its mounting frame over drive phase."""
import unittest

import mujoco
import numpy as np

from ars.world.robots.drives.mecanum import EquivalentRollers


class MecanumContactFrame(unittest.TestCase):
    def test_roller_handedness_through_wheel_revolution(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco><worldbody><body name="mount" euler="13 -17 28">
            <body><joint name="spin" axis="0 1 0"/><geom type="sphere" size=".04"/>
              <body><joint name="roller" axis="1 -1 0"/><geom type="sphere" size=".04"/></body>
            </body>
          </body></worldbody></mujoco>""")
        data = mujoco.MjData(model)
        contact = EquivalentRollers(model, ["spin"], ["roller"])
        for phase in np.linspace(-np.pi, np.pi, 9):
            data.qpos[:] = [phase, .61]
            contact.update(model, data)
            mujoco.mj_forward(model, data)
            mount = data.body("mount").xmat.reshape(3, 3)
            axis = mount.T @ data.xaxis[model.joint("roller").id]
            np.testing.assert_allclose(axis, np.array([1, -1, 0]) / np.sqrt(2), atol=1e-12)
            np.testing.assert_allclose(data.qpos, [phase, .61])
