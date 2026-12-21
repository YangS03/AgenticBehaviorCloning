"""Scene initial joint format and MJCF validation."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.world.robots.manager import RobotManager

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("joint_fixture", ROOT / "tests/fixtures/scene_joint_state.py")
fx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fx)

class SceneJointFormat(unittest.TestCase):
    def test_roundtrip_and_invalid_joints(self):
        root = Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP")))
        path = fx.build(root / "scene")
        scene = json.loads(path.read_text())
        scene["objects"][0]["initial_joints"] = {"drawer_slide": .15}
        path.write_text(json.dumps(scene))
        fx.git(path.parent, "add", "scene.json")
        fx.git(path.parent, "commit", "-qm", "initial state")
        config, _ = load_project(path)
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))).to_dict(), config.to_dict())
        item = config.objects[0]
        manager = RobotManager(item.source_root, root / "cache")
        prepared = manager.prepare(item.pack, passive=True, initial_joints=item.initial_joints)
        home = next(k for k in prepared.ir.keyframes if k["name"] == prepared.ir.semantics["home"])
        self.assertEqual(home["qpos"], [.15])
        for positions, error in (({"missing": .1}, "unknown initial joint"), ({"drawer_slide": .31}, "outside range")):
            with self.subTest(positions=positions), self.assertRaisesRegex(ValueError, error):
                manager.prepare(item.pack, passive=True, initial_joints=positions)
        from ars.world.assets.build.pack import build
        box = build(root / "box", "box", fx.BOX)
        fx.git(root / "box", "init", "-q")
        fx.git(root / "box", "add", "-A")
        fx.git(root / "box", "commit", "-qm", "box")
        with self.assertRaisesRegex(ValueError, "free joint"):
            RobotManager(root / "box", root / "cache").prepare(root / "box" / box["pack"], passive=True,
                                                               initial_joints={"box_free": .1})

    def test_scene_object_loads_from_a_changing_scene_tree(self):
        # A scene object (source "agent", source_root ".") is pinned by its manifest and file digests, not by Git: a
        # parallel tool call that leaves the scene tree dirty must not refuse it. Upstream Git checkouts stay pinned to a
        # clean HEAD.
        import shutil
        from ars.world.assets.build.pack import build
        root = Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP")))
        scene = root / "scene"
        box = build(scene / "stage", "box", fx.BOX)
        for name in ("box", "packs"):
            shutil.move(str(scene / "stage" / name), str(scene / name))
        fx.git(scene, "init", "-q")
        fx.git(scene, "add", "-A")
        fx.git(scene, "commit", "-qm", "box")
        (scene / "notes.md").write_text("parallel evidence write")
        manager = RobotManager(scene, root / "cache")
        first = manager.prepare(scene / box["pack"], box["pack_sha256"], passive=True)
        xml = scene / box["entry"]
        xml.write_text(xml.read_text().replace(".025", ".03"))
        second = manager.prepare(scene / box["pack"], box["pack_sha256"], passive=True)
        self.assertNotEqual(first.ir.source["revision"], second.ir.source["revision"])
        manifest = json.loads((scene / box["pack"]).read_text())
        (scene / box["pack"]).write_text(json.dumps({**manifest, "source": "mujoco_menagerie"}))
        with self.assertRaisesRegex(ValueError, "local changes"):
            manager.prepare(scene / box["pack"], passive=True)

if __name__ == "__main__":unittest.main()
