import json
import unittest

import mujoco

from r2s_support import Sandbox, run_modules, run_rec
from ars.agent_workflows_verified.scene_tools import lib
from ars.agent_workflows_verified.checks.mj import floating_parts


def lathe(quill_x, wheel_x):
    """Bed on the floor; the tailstock slides on the bed; quill and handwheel hang off the tailstock's barrel box
    (x faces at -0.05 and +0.05): quill_x and wheel_x place them."""
    return ('<body name="bed"><geom name="bed" type="box" size="0.4 0.1 0.05" pos="0 0 0.05"/>'
            '<body name="tailstock" pos="0.2 0 0.14"><joint name="tail_slide" type="slide" axis="1 0 0" range="-0.1 0.05"/>'
            '<geom name="barrel" type="box" size="0.05 0.05 0.04"/>'
            f'<body name="quill" pos="{quill_x} 0 0"><joint name="quill_slide" type="slide" axis="1 0 0" range="0 0.01"/>'
            '<geom name="quill" type="box" size="0.015 0.015 0.015"/></body>'
            f'<body name="wheel" pos="{wheel_x} 0 0"><joint name="wheel_turn" type="hinge" axis="1 0 0" range="-3.14 3.14"/>'
            '<geom name="rim" type="cylinder" size="0.04 0.005" zaxis="1 0 0"/></body></body></body>')


BROKEN = {
    "lathe": ((0.0, 0.0, 0.0), lathe(quill_x=-0.08, wheel_x=0.079)),  # quill 15 mm short of the barrel, wheel 24 mm off
    "wrench": ((-0.2, 0.0, 0.11), '<body name="wrench"><freejoint/><geom name="wrench" type="box" size="0.05 0.01 0.01"/></body>'),
    "chart": ((0.0, 0.5, 0.3), '<body name="chart"><geom name="panel" type="box" size="0.1 0.005 0.1"/></body>'),  # 0.2 m up
}


def compose(objects):
    world = mujoco.MjSpec()
    world.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
    for name, (position, body) in objects.items():
        spec = mujoco.MjSpec.from_string(f'<mujoco model="{name}"><worldbody>{body}</worldbody></mujoco>')
        world.attach(spec, frame=world.worldbody.add_frame(pos=list(position)), prefix=f"{name}/")
    m = world.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d, {name: [b for b in range(m.nbody) if m.body(b).name.startswith(f"{name}/")] for name in objects}


class LatheFloating(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Sandbox()
        scene = cls.box.init("scene")
        data = json.loads((scene / "scene.json").read_text())
        data["bodies"], data["objects"] = [], []
        for name, (position, body) in BROKEN.items():
            (scene / name).mkdir()
            (scene / name / f"{name}.xml").write_text(f'<mujoco model="{name}"><worldbody>{body}</worldbody></mujoco>\n')
            lib.write_pack(scene, name, f"{name}/{name}.xml")
            data["objects"].append({"name": name, "pack": f"packs/{name}/manifest.json", "pack_sha256": "0" * 64,
                                    "source_root": ".", "position": list(position), "quaternion": [0, 0, 0, 1]})
        (scene / "scene.json").write_bytes(json.dumps(data, indent=1).encode())
        lib.refresh_scene_hashes(scene / "scene.json")
        code, _, err = run_rec("edit", "-m", "lathe scene", "--scene", str(scene))
        assert code == 0, err
        cls.verdicts = run_modules(scene, "mj")[1]

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_parts_apart_from_their_holders_fail_with_a_fix_hint(self):
        [verdict] = [v for v in self.verdicts if v["id"] == "PHY-11"]
        self.assertEqual((verdict["verdict"], verdict["threshold"]), ("fail", 0.003))
        floating = {r["part"]: (r["held_by"], r["gap_m"], r["state"]) for r in verdict["measure"]["floating"]}
        self.assertEqual(floating, {"lathe/wheel": ("lathe/tailstock", 0.024, "closed"),
                                    "lathe/quill": ("lathe/tailstock", 0.015, "closed"),
                                    "chart/chart": ("ground or another object", 0.1, "closed")})
        self.assertEqual(verdict["measure"]["checked"], 6)  # bed, tailstock, quill, wheel, wrench, chart
        self.assertIn("add the geometry that joins them", verdict["reason"])

    def test_touching_parts_pass(self):
        m, d, objects = compose({"lathe": ((0.0, 0.0, 0.0), lathe(quill_x=-0.065, wheel_x=0.055)), "wrench": BROKEN["wrench"]})
        rows = floating_parts(m, d, objects)
        self.assertEqual({r["part"] for r in rows}, {"lathe/bed", "lathe/tailstock", "lathe/quill", "lathe/wheel", "wrench/wrench"})
        self.assertEqual([r for r in rows if r["gap_m"] > 0.003], [])


if __name__ == "__main__":
    unittest.main()
