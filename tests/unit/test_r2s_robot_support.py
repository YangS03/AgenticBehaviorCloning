import json
import unittest

from r2s_support import Sandbox, run_modules, run_rec
from ars.agent_workflows_verified.scene_tools import lib

# Fixed base 0.5 m along x; the palm rides a slide that gravity pulls to its lower limit unless it is held. The palm top
# is at 0.21 + lift: initial_joints lift=0.3 puts it at 0.51 m. The rest probe holds a robot only by its own actuators
# (never pinned), so the lift servo is stiff enough to carry palm and cube within the rest limits: 5.8 N on
# kp 20000 sags 0.3 mm (kp 50 sagged 116 mm and the cube fell with it).
HAND = ('<mujoco model="hand"><worldbody><body name="base"><geom name="base" type="box" size="0.05 0.05 0.05" pos="0 0 0.05"/>'
        '<body name="palm" pos="0 0 0.2"><joint name="lift" type="slide" axis="0 0 1" range="0 0.5"/>'
        '<geom name="palm" type="box" size="0.1 0.1 0.01" mass="0.5"/></body></body></worldbody>'
        '<actuator><position name="lift" joint="lift" kp="20000" dampratio="1"/></actuator></mujoco>')
# The cube rests on its jointed shell; its root (core) sits inside and touches nothing outside the cube.
OBJECTS = {"cube": ((0.5, 0.0, 0.53), '<body name="core"><freejoint name="root"/><geom name="core" type="sphere" size="0.005" mass="0.01"/>'
                    '<body name="shell"><joint name="turn" type="hinge" axis="0 0 1"/>'
                    '<geom name="shell" type="box" size="0.02 0.02 0.02" mass="0.08"/></body></body>'),
           "float": ((-0.5, 0.0, 0.4), '<body name="float"><freejoint name="root"/><geom name="float" type="box" size="0.02 0.02 0.02"/></body>')}


class RobotSupport(unittest.TestCase):
    def setUp(self):
        self.box = Sandbox()
        self.addCleanup(self.box.cleanup)
        self.scene = self.box.init("scene")

    def verdicts(self, objects):
        scene = self.scene
        data = json.loads((scene / "scene.json").read_text())
        data["bodies"], data["objects"] = [], []
        for name in objects:
            position, body = OBJECTS[name]
            (scene / name).mkdir()
            (scene / name / f"{name}.xml").write_text(f'<mujoco model="{name}"><worldbody>{body}</worldbody></mujoco>\n')
            lib.write_pack(scene, name, f"{name}/{name}.xml")
            data["objects"].append({"name": name, "pack": f"packs/{name}/manifest.json", "pack_sha256": "0" * 64,
                                    "source_root": ".", "position": list(position), "quaternion": [0, 0, 0, 1]})
        (scene / "hand").mkdir()
        (scene / "hand" / "hand.xml").write_text(HAND + "\n")
        lib.write_pack(scene, "hand", "hand/hand.xml")
        data["robots"] = [{"name": "solver", "pack": "packs/hand/manifest.json",
                           "source_root": ".", "position": [0.5, 0, 0], "quaternion": [0, 0, 0, 1], "initial_joints": {"lift": 0.3}}]
        (scene / "scene.json").write_bytes(json.dumps(data, indent=1).encode())
        lib.refresh_scene_hashes(scene / "scene.json")
        code, _, err = run_rec("edit", "-m", "robot support scene", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        return {v["id"]: v for v in run_modules(scene, "mj")[1] if v["id"] in ("PHY-02a", "PHY-11")}

    def test_object_resting_on_the_held_robot_passes(self):
        rows = self.verdicts(["cube"])
        self.assertEqual(rows["PHY-02a"]["verdict"], "pass", rows["PHY-02a"]["measure"])
        self.assertIsNone(rows["PHY-02a"]["reason"])
        self.assertEqual(rows["PHY-11"]["verdict"], "pass", rows["PHY-11"]["measure"])

    def test_unsupported_object_still_fails(self):
        rows = self.verdicts(["cube", "float"])
        self.assertEqual(rows["PHY-02a"]["verdict"], "fail")
        self.assertIn("float falls", rows["PHY-02a"]["reason"])
        self.assertEqual(rows["PHY-11"]["verdict"], "fail")
        self.assertEqual([r["part"] for r in rows["PHY-11"]["measure"]["floating"]], ["float/float"])


if __name__ == "__main__":
    unittest.main()
