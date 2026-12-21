"""Gripper pads act as finite-area pads: robot hand geoms that override an object's contact parameters (MuJoCo: the
higher priority wins) carry torsional friction and a solref the 2*dt clamp applies to; a 2F-85 point pinch resists a twist."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACKS = sorted(p.parent for p in (ROOT / "content/robots").rglob("manifest.json"))
# Menagerie entries stay byte-identical to the vendor files, whose priority-1 pads are condim 3. An object that needs
# its own contact parameters there sets a higher priority (the scene write receipt and the rec commit report show it).
VENDOR_CONDIM3 = {"ufactory-xarm7", "koch-v1-1", "low-cost-robot-arm"}


def hand_geoms(pack):
    """(model, collidable finger geoms: on bodies strictly below the common ancestor of the gripper/hand joints, so not
    the palm)."""
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    semantics = json.loads((pack / manifest["semantics"]).read_text(encoding="utf-8"))
    hand = lambda key: any(t in key.lower() for t in ("grip", "hand", "finger"))
    names = [j for k, g in semantics.get("joint_groups", {}).items() if hand(k) for j in g]
    actuators = [a for k, c in semantics.get("channels", {}).items() if hand(k) for a in c.get("actuators", [])]
    if not names and not actuators:
        return None, []
    root = ROOT / "third_party/mujoco_menagerie" if manifest.get("source") == "mujoco_menagerie" else pack
    model = mujoco.MjModel.from_xml_path(str(root / manifest["entry"]))
    joints = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in names}
    for a in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in actuators):
        if a >= 0 and model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            joints.add(int(model.actuator_trnid[a, 0]))
        elif a >= 0 and model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            t = int(model.actuator_trnid[a, 0])
            joints |= {int(model.wrap_objid[w]) for w in range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t])
                       if model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT}

    def chain(body):
        out = [body]
        while body > 0:
            body = int(model.body_parentid[body])
            out.append(body)
        return out
    chains = [chain(int(model.jnt_bodyid[j])) for j in joints if j >= 0]
    top = next(b for b in chains[0] if all(b in c for c in chains))
    top = top if len(chains) > 1 else int(model.body_parentid[top])
    return model, [g for g in range(model.ngeom) if (model.geom_contype[g] or model.geom_conaffinity[g])
                   and top in chain(int(model.geom_bodyid[g]))[1:]]


class PadContactParams(unittest.TestCase):
    def test_priority_pads_have_torsional_friction_and_a_clamped_solref(self):
        checked = set()
        for pack in PACKS:
            with self.subTest(pack.name):
                model, geoms = hand_geoms(pack)
                for g in (g for g in geoms if model.geom_priority[g] > 0):
                    checked.add(pack.name)
                    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"#{g}"
                    # a direct (negative) solref skips refsafe's 2*dt clamp: stiff enough to eject objects at 5 ms
                    self.assertGreater(model.geom_solref[g, 0], 0, f"{name}: direct solref")
                    if pack.name not in VENDOR_CONDIM3:
                        self.assertGreaterEqual(model.geom_condim[g], 4, f"{name}: no torsional friction")
                        self.assertGreater(model.geom_friction[g, 1], 0, f"{name}: zero torsional coefficient")
        self.assertTrue({"robotiq-2f85", "kinova-gen3-robotiq-2f85", "agilex-piper-x"} <= checked, checked)


class PinchTwist(unittest.TestCase):
    def test_2f85_point_pinch_resists_a_twist_about_the_pinch_axis(self):
        """A ball pinched between the pads touches each pad box at one point: only torsional friction holds a twist
        (condim 3 pads: 0.009 Nm, condim 4: 0.29 Nm)."""
        spec = mujoco.MjSpec.from_file(str(ROOT / "content/robots/grippers/robotiq-2f85/robotiq-2f85/model.xml"))
        spec.option.gravity = [0, 0, 0]
        model, radius = spec.compile(), .015
        data = mujoco.MjData(model)
        act = model.actuator("fingers_actuator").id
        pad = lambda side: np.mean([data.geom(f"{side}_pad{i}").xpos for i in (1, 2)], 0)
        data.ctrl[act] = 255
        mujoco.mj_forward(model, data)
        # close empty until the pad faces are one ball diameter apart: the ball goes there
        while mujoco.mj_geomDistance(model, data, model.geom("left_pad1").id, model.geom("right_pad1").id, 1, None) > 2 * radius:
            mujoco.mj_step(model, data)
        axis = (pad("right") - pad("left")) / np.linalg.norm(pad("right") - pad("left"))
        body = spec.worldbody.add_body(name="ball", pos=((pad("left") + pad("right")) / 2).tolist())
        body.add_freejoint(name="ball_free")
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0], mass=.1)
        model = spec.compile()
        data = mujoco.MjData(model)
        data.ctrl[act] = 255
        for _ in range(int(1.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        ball = model.body("ball").id
        q0, torque = data.xquat[ball].copy(), 0.
        while torque < .5:
            torque += .5 * model.opt.timestep
            data.xfrc_applied[ball, 3:] = axis * torque
            mujoco.mj_step(model, data)
            dq = np.zeros(3)
            mujoco.mju_subQuat(dq, data.xquat[ball], q0)
            if abs(dq @ axis) > np.radians(2):
                break
        self.assertGreater(torque, .1)


if __name__ == "__main__":
    unittest.main()
