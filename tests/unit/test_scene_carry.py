"""Scene reload carry contract, classification and identities (no physics engine)."""
from copy import deepcopy
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

from ars.base.contracts.protocol.commands import Command
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.reload import MAX_LABEL, carry_label, validate_carry
from ars.app.runtime.session.scene_carry import _regenerate, classify, entity_identities, joint_table

ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 64


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entity(name, identity=SHA, kind="object", position=(0., 0., 0.), joints=()):
    return {"name": name, "kind": kind, "identity": identity,
            "pose": {"position": list(position), "quaternion": [0., 0., 0., 1.]},
            "joints": [{"label": label, "type": "revolute", "root": False, "q": [q], "qd": [0.]} for label, q in joints],
            "control": {"actuators": {}, "joint_target_q": {}, "tcp_goals": None}}


def carry(*entities):
    return {"schema": "ars.scene-carry.v1", "config_sha256": SHA, "generation": 0, "step": 10, "time_s": .1,
            "playing": False, "entities": list(entities)}


class Contract(unittest.TestCase):
    def test_valid_document_round_trips(self):
        value = carry(entity("door", joints=[("model/hinge", .6)]))
        self.assertIs(validate_carry(value), value)
        command = Command.from_dict({"schema": "ars.command.v1", "request_id": "c1", "generation": 0,
                                     "name": "scene_carry", "payload": {"carry": value}})
        self.assertEqual(command.payload["carry"], value)

    def test_rejections(self):
        good = carry(entity("door", joints=[("model/hinge", .6)]))
        cases = [
            lambda v: v.update(schema="ars.scene-carry.v0"),
            lambda v: v.update(config_sha256="xyz"),
            lambda v: v.update(step=-1),
            lambda v: v.update(playing=1),
            lambda v: v.update(extra=1),
            lambda v: v["entities"].append(deepcopy(v["entities"][0])),  # duplicate name
            lambda v: v["entities"][0].update(kind="cloud"),
            lambda v: v["entities"][0].update(identity="nothex"),
            lambda v: v["entities"][0].pop("control"),
            lambda v: v["entities"][0]["joints"][0].update(q=[float("nan")]),
            lambda v: v["entities"][0]["joints"][0].update(q=[0.] * 8),
            lambda v: v["entities"][0]["joints"].append(deepcopy(v["entities"][0]["joints"][0])),
            lambda v: v["entities"][0]["joints"][0].update(root="yes"),
            lambda v: v["entities"][0]["control"].update(tcp_goals=[1]),
            lambda v: v["entities"][0]["control"]["actuators"].update(a1="x"),
            lambda v: v["entities"][0]["pose"].update(position=[0., 0.]),
        ]
        for index, mutate in enumerate(cases):
            value = deepcopy(good)
            mutate(value)
            with self.subTest(case=index), self.assertRaises(ValueError):
                validate_carry(value)
        with self.assertRaises(ValueError):
            Command.from_dict({"schema": "ars.command.v1", "request_id": "c2", "generation": 0,
                               "name": "scene_carry", "payload": {"carry": good, "extra": 1}})


class LongLabels(unittest.TestCase):
    LINKS = 60

    def chain(self):
        import newton
        geom = '<geom type="capsule" size="0.004 0.01" mass="0.001"/>'
        xml = ('<mujoco model="cord"><worldbody><body name="lead"><freejoint/>' + geom
               + "".join(f'<body name="strand{i:02d}" pos="0.02 0 0"><joint name="bend{i:02d}" type="hinge" axis="0 0 1"/>{geom}'
                         for i in range(1, self.LINKS + 1))
               + "</body>" * (self.LINKS + 1) + "</worldbody></mujoco>")
        with tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as tmp:
            path = Path(tmp) / "cord.xml"
            path.write_text(xml, encoding="utf-8")
            part = newton.ModelBuilder()
            part.add_mjcf(str(path))
            builder = newton.ModelBuilder()
            builder.add_builder(part, label_prefix="cord")
            return builder.finalize(device="cpu")

    def test_rule(self):
        self.assertEqual(carry_label("model/hinge"), "model/hinge")
        long_a, long_b = "a/" * 300 + "joint", "b/" * 300 + "joint"
        for label in (long_a, long_b, "x\nhinge", ""):
            key = carry_label(label)
            self.assertTrue(0 < len(key) <= MAX_LABEL and key.isprintable(), label)
            self.assertEqual(carry_label(label), key)  # the same label keys the same in every revision
        self.assertTrue(carry_label(long_a).endswith("#sha256:" + __import__("hashlib").sha256(long_a.encode()).hexdigest()[:16]))
        self.assertNotEqual(carry_label(long_a), carry_label(long_b))  # same tail, different label

    def test_deep_mjcf_chain_exports(self):
        model = self.chain()
        rows = joint_table(model, {"cord"})["cord"]
        self.assertEqual(len(rows), self.LINKS + 1)
        self.assertGreater(max(len(r["name"]) for r in rows), MAX_LABEL)  # Newton's labels for this chain
        self.assertTrue(rows[-1]["name"].endswith("/bend60"))  # the full label still names the MJCF joint
        joints = [{"label": r["label"], "type": r["type"], "root": r["root"], "q": [0.] * r["q"][1], "qd": [0.] * r["qd"][1]}
                  for r in rows]
        value = carry(dict(entity("cord"), joints=joints))
        self.assertIs(validate_carry(value), value)
        self.assertEqual([r["label"] for r in joint_table(model, {"cord"})["cord"]], [j["label"] for j in joints])


class Classification(unittest.TestCase):
    def test_table(self):
        new = {"same": {"kind": "object", "identity": SHA, "pose": entity("same")["pose"]},
               "moved": {"kind": "object", "identity": SHA, "pose": entity("moved", position=(1., 0., 0.))["pose"]},
               "edited": {"kind": "object", "identity": "b" * 64, "pose": entity("edited")["pose"]},
               "rekinded": {"kind": "body", "identity": SHA, "pose": entity("rekinded")["pose"]},
               "cloth": {"kind": "deformable", "identity": None, "pose": None},
               "added": {"kind": "object", "identity": SHA, "pose": entity("added")["pose"]}}
        old = carry(entity("same"), entity("moved"), entity("edited"), entity("rekinded"), entity("gone"),
                    entity("cloth", identity=None, kind="deformable"))
        classes, removed = classify(new, old)
        self.assertEqual(classes, {"same": "unchanged", "moved": "moved", "edited": "changed", "rekinded": "changed",
                                   "cloth": "changed", "added": "new"})
        self.assertEqual(removed, ["gone"])

    def test_tcp_goal_generation_is_restamped(self):
        goal = {"pose": [0.] * 7, "generation": 3, "inputs": {"a": 1.}, "frames": {"pinch": {"generation": 3, "inputs": {}}}}
        out = _regenerate(goal, 0)
        self.assertEqual((out["generation"], out["frames"]["pinch"]["generation"]), (0, 0))
        self.assertEqual(goal["generation"], 3)  # input untouched


class Identity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        self.addCleanup(temp.cleanup)
        self.fx = fixtures()
        self.f = self.fx.build(Path(temp.name))
        self.source = Path(self.f["source_root"])

    def identities(self, **fields):
        config = SceneConfig.from_dict(self.fx.scene(**fields))
        return entity_identities(config)

    def test_kinds_poses_and_look_only_edits(self):
        crate = {"name": "crate", "position": [0., 0., .05], "half_extents": [.05, .05, .05]}
        fields = dict(model_robots=[self.fx.instance(self.f, "neutral-arm", "arm")], bodies=[crate],
                      objects=[self.fx.instance(self.f, "mesh-wedge", "wedge", (.4, 0., .2))])
        base = self.identities(**fields)
        self.assertEqual({n: v["kind"] for n, v in base.items()}, {"arm": "model_robot", "wedge": "object", "crate": "body"})
        self.assertEqual(base["wedge"]["pose"]["position"], [.4, 0., .2])
        # A pose change is not an identity change.
        moved = dict(fields, bodies=[dict(crate, position=[1., 0., .05])],
                     objects=[self.fx.instance(self.f, "mesh-wedge", "wedge", (.9, 0., .2))])
        self.assertEqual({n: v["identity"] for n, v in self.identities(**moved).items()}, {n: v["identity"] for n, v in base.items()})
        # Textures and MTL in the model directory only change the look (decision 7).
        (self.source / "mesh_wedge" / "wedge.mtl").write_text("newmtl m\nKd 1 0 0\n", encoding="utf-8")
        (self.source / "mesh_wedge" / "textures").mkdir()
        (self.source / "mesh_wedge" / "textures" / "m_base.png").write_bytes(b"\x89PNG")
        self.assertEqual(self.identities(**fields)["wedge"]["identity"], base["wedge"]["identity"])
        # A collision mesh edit is a physics change.
        (self.source / "mesh_wedge" / "wedge.obj").write_text(self.fx.WEDGE_OBJ.replace("0.03 -0.02", "0.04 -0.02"), encoding="utf-8")
        after = self.identities(**fields)
        self.assertNotEqual(after["wedge"]["identity"], base["wedge"]["identity"])
        self.assertEqual(after["arm"]["identity"], base["arm"]["identity"])
        # Box declarations hash everything but the pose.
        heavier = self.identities(**dict(fields, bodies=[dict(crate, density=2000.)]))
        self.assertNotEqual(heavier["crate"]["identity"], base["crate"]["identity"])


if __name__ == "__main__":
    unittest.main()
