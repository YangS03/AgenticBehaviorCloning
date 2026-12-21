"""Contact force on each Franka Hand finger at full close over the usable stroke."""
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ars.world.robots.library.catalog import library_pack
from ars.world.robots.manager import RobotManager


def slab_forces(xml, width):
    spec = mujoco.MjSpec.from_file(str(xml))
    home = spec.compile()
    pose = mujoco.MjData(home)
    mujoco.mj_resetDataKeyframe(home, pose, home.key("home").id)
    mujoco.mj_forward(home, pose)
    palm = pose.body("hand")
    centre = palm.xpos + palm.xmat.reshape(3, 3) @ [0, 0, .1034]
    spec.worldbody.add_geom(name="slab", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=centre, quat=palm.xquat, size=[.01, width / 2, .008])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.ctrl[model.actuator("actuator8").id] = 0
    slab = model.geom("slab").id
    fingers = [model.body(name).id for name in ("left_finger", "right_finger")]
    mujoco.mj_step(model, data, nstep=round(2 / model.opt.timestep))
    normal = np.zeros(2)
    wrench = np.zeros(6)
    for _ in range(50):
        mujoco.mj_step(model, data)
        for i, contact in enumerate(data.contact):
            if slab in contact.geom:
                other = contact.geom[1] if contact.geom[0] == slab else contact.geom[0]
                body = model.geom_bodyid[other]
                if body in fingers:
                    mujoco.mj_contactForce(model, data, i, wrench)
                    normal[fingers.index(body)] += wrench[0]
    return normal / 50


class FrankaGraspForceTests(unittest.TestCase):
    def test_contact_force_across_widths(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as cache:
            xml = RobotManager(root / "third_party/mujoco_menagerie", Path(cache)).prepare(
                library_pack("franka-panda") / "manifest.json").xml
            for mm in (2.5, 5, 10, 20, 30, 50, 70):
                with self.subTest(width_mm=mm):
                    np.testing.assert_allclose(slab_forces(xml, mm / 1000), 70, atol=4, rtol=0)
