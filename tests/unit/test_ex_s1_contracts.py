"""EX-S1 contracts: objects, solver_options and preserved rejections; no engine imports."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.solver import SolverOptions
from ars.base.project.loading import load_project
from ars.world.robots.model import RobotModelIR
from ars.world.robots.validation import validate_semantics

ROOT = Path(__file__).resolve().parents[2]
BOX = {"name": "crate", "position": [0., 0., .1], "half_extents": [.05, .05, .05]}
SOFT = {"name": "pad", "position": [0, 0, 0], "size": [.1, .1, .02], "cells": [2, 2, 1], "density": 60, "young": 8000,
        "poisson": .25, "stiffness_damping": 0, "particle_radius": .002}


def fixtures():
    spec = importlib.util.spec_from_file_location("ex_s1_fixtures", ROOT / "tests/fixtures/ex_s1_fixtures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scene(**fields):
    return SceneConfig.from_dict({"schema_version": 1, "bodies": [], "solver": "mujoco", **fields})


class ObjectContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.fx = fixtures()
        cls.f = cls.fx.build(Path(cls.directory.name) / "fixtures")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def item(self, pack="free-box", name="crate", **kw):
        return self.fx.instance(self.f, pack, name, **kw)

    def test_objects_roundtrip_and_identity(self):
        config = scene(objects=[self.item(position=(.1, .2, .3))])
        self.assertEqual(config.objects[0].position, (.1, .2, .3))
        data = config.to_dict()
        self.assertNotIn("attachments", data["objects"][0])
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(data))).sha256, config.sha256)
        moved = scene(objects=[self.item(position=(.1, .2, .4))])
        self.assertNotEqual(moved.sha256, config.sha256)

    def test_absent_extensions_keep_legacy_fingerprint(self):
        config = scene(bodies=[BOX])
        data = config.to_dict()
        self.assertNotIn("objects", data)
        self.assertNotIn("solver_options", data)
        self.assertEqual(scene(bodies=[BOX], objects=[], solver_options={}).sha256, config.sha256)
        self.assertEqual(scene(bodies=[BOX], solver_options={"nonfinite": "continue"}).sha256, config.sha256)

    def test_objects_with_one_way_cloth(self):
        cloth = {"name": "sheet", "position": [0, 0, .5], "size": [.2, .2], "cells": [2, 2], "areal_density": .1,
                 "particle_radius": .01, "tri_ke": 1., "tri_ka": 1., "tri_kd": 0., "edge_ke": 1., "edge_kd": 0.}
        config = scene(objects=[self.item()], cloths=[cloth], one_way={}, self_contact={})
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(config.to_dict()))), config)
        with self.assertRaisesRegex(ValueError, "objects with cloths require fba"):
            scene(objects=[self.item()], cloths=[cloth])

    def test_object_rules(self):
        cases = {
            "objects require explicit mujoco solver": dict(solver="xpbd", objects=[self.item()]),
            "duplicate entity name": dict(bodies=[BOX], objects=[self.item()]),
            "object: unknown fields": dict(objects=[{**self.item(), "attachments": []}]),
            "objects currently require a MuJoCo rigid scene": dict(objects=[self.item()], host={}),
            r"one_way requires MuJoCo rigid bodies \(bodies, model_robots or objects\) driving cloths or softs, without legacy robots or rods": dict(objects=[self.item()], one_way={}),
            "objects with softs require fba": dict(objects=[self.item()], softs=[SOFT]),
        }
        for message, data in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                scene(**data)
        static = {"name": "table", "kind": "box", "position": [0, 0, -.1], "half_extents": [.5, .5, .1]}
        self.assertEqual(len(scene(objects=[self.item()], statics=[static]).statics), 1)
        self.assertEqual(len(scene(objects=[self.item(), self.item(name="crate2")]).objects), 2)
        soft = scene(objects=[self.item()], softs=[SOFT], fba={}, fba_coupling={"direction": "two_way"})
        self.assertEqual(soft.softs[0].name, "pad")
        one_way = scene(objects=[self.item()], softs=[SOFT], fba={}, fba_coupling={"direction": "one_way"})
        self.assertEqual(one_way.fba_coupling.direction, "one_way")
        cloth = dict(name="towel", position=[0, 0, .2], size=[.1, .1], cells=[2, 2], areal_density=.1, particle_radius=.002,
                     tri_ke=1, tri_ka=1, tri_kd=0, edge_ke=1, edge_kd=0)
        with self.assertRaisesRegex(ValueError, "objects with cloths require compliant fba.contact_stiffness"):
            scene(objects=[self.item()], cloths=[cloth], fba={}, fba_coupling={"direction": "two_way"})

    def test_load_project_round_trips_object_restitution(self):
        folder = Path(self.directory.name) / "restitution"
        folder.mkdir(exist_ok=True)
        item = {**self.item(), "restitution": .6}
        (folder / "scene.json").write_text(json.dumps({"schema_version": 1, "bodies": [], "solver": "mujoco", "objects": [item]}), encoding="utf-8")
        config, _ = load_project(folder / "scene.json")
        self.assertEqual(config.objects[0].restitution, .6)
        self.assertEqual(config.restitution, ("crate",))
        (folder / "again.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
        again, _ = load_project(folder / "again.json")
        self.assertEqual(again.objects[0].restitution, .6)
        self.assertEqual(again.sha256, config.sha256)
        with self.assertRaisesRegex(ValueError, "restitution must be in"):
            load_project(folder / "scene.json", overrides={"objects": [{**item, "restitution": 1.5}]})

    def test_load_project_resolves_relative_object_paths(self):
        folder = Path(self.directory.name) / "project"
        folder.mkdir(exist_ok=True)
        pack, sha = self.f["packs"]["free-box"]
        item = {"name": "crate", "pack": "../fixtures/packs/free-box/manifest.json",
                "pack_sha256": sha, "source_root": "../fixtures/source", "position": [0, 0, .2]}
        (folder / "scene.json").write_text(json.dumps({"schema_version": 1, "bodies": [], "solver": "mujoco", "objects": [item]}), encoding="utf-8")
        config, origins = load_project(folder / "scene.json")
        self.assertEqual(Path(config.objects[0].pack), Path(pack).resolve())
        self.assertEqual(Path(config.objects[0].source_root), Path(self.f["source_root"]).resolve())
        self.assertEqual(origins["objects"], str((folder / "scene.json").resolve()))
        with self.assertRaisesRegex(ValueError, "CLI object paths must be absolute"):
            load_project(folder / "scene.json", overrides={"objects": [item]})
        with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
            load_project(folder / "scene.json", overrides={"objects": [{**item, "pack": pack, "source_root": self.f["source_root"], "pack_sha256": "0" * 64}]})


class SolverOptionContract(unittest.TestCase):
    def test_whitelist_and_identity(self):
        base = scene(bodies=[BOX])
        declared = scene(bodies=[BOX], solver_options={"cone": "elliptic", "impratio": 2, "disable": ["warmstart", "midphase"]})
        self.assertNotEqual(declared.sha256, base.sha256)
        self.assertEqual(declared.solver_options.disable, ("midphase", "warmstart"))
        self.assertEqual(declared.solver_options.impratio, 2.)
        self.assertEqual(declared.to_dict()["solver_options"], {"cone": "elliptic", "impratio": 2., "disable": ("midphase", "warmstart"), "nonfinite": "continue"})
        self.assertEqual(SceneConfig.from_dict(json.loads(json.dumps(declared.to_dict()))).sha256, declared.sha256)

    def test_rejections(self):
        cases = {
            "solver_options: unknown fields": {"njmax": 10},
            "solver_options.cone": {"cone": "round"},
            "solver_options.constraint_solver": {"constraint_solver": "pgs"},
            "solver_options.impratio": {"impratio": 0},
            "solver_options.ls_iterations": {"ls_iterations": 1.5},
            "solver_options.disable": {"disable": ["contact"]},
            "solver_options.nonfinite": {"nonfinite": "ignore"},
        }
        for message, options in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                scene(bodies=[BOX], solver_options=options)
        with self.assertRaisesRegex(ValueError, "MuJoCo settings require explicit mujoco solver"):
            scene(bodies=[BOX], solver="xpbd", solver_options={"cone": "elliptic"})
        self.assertEqual(scene(bodies=[BOX], solver="xpbd", solver_options={"nonfinite": "fault"}).solver_options.nonfinite, "fault")
        self.assertEqual(SolverOptions(disable=["warmstart"]).disable, ("warmstart",))


class PreservedRejections(unittest.TestCase):
    """EX-00 baseline texts; S2 EX-02 must keep these outcomes."""

    def test_baseline_messages(self):
        cloth = {"name": "sheet", "position": [0, 0, .5], "size": [.2, .2], "cells": [2, 2], "areal_density": .1,
                 "particle_radius": .01, "tri_ke": 1., "tri_ka": 1., "tri_kd": 0., "edge_ke": 1., "edge_kd": 0.}
        cases = {
            "model robots require explicit mujoco solver": dict(solver="xpbd", model_robots=[{"name": "arm", "pack": str(Path(ROOT).anchor + "pack.json"), "pack_sha256": "0" * 64, "source_root": str(Path(ROOT).anchor)}]),
            "scene requires an entity": dict(),
            "host supports exactly one deformable actor": dict(bodies=[BOX], host={}),
            "self_contact is qualified for VBD cloths only": dict(bodies=[BOX], self_contact={}),
            "particles currently require explicit vbd": dict(cloths=[cloth]),
            r"one_way requires MuJoCo rigid bodies \(bodies, model_robots or objects\) driving cloths or softs, without legacy robots or rods": dict(bodies=[BOX], one_way={}),
            "substeps: must be even to keep captured buffer identity stable": dict(bodies=[BOX], substeps=3),
            "unsupported MuJoCo integrator": dict(bodies=[BOX], mujoco_integrator="pgs"),
        }
        for message, data in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, "^" + message):
                scene(**data)


class PassiveSemantics(unittest.TestCase):
    def ir(self, semantics, actuators=(), keyframes=({"name": "default"},)):
        return RobotModelIR("ars.robot-model.v2", {}, semantics, (), (), (), (), tuple(actuators), (), (), (), (), tuple(keyframes), {}, {}, {}, ())

    def test_object_semantics(self):
        validate_semantics(self.ir({}), passive=True)
        validate_semantics(self.ir({"home": "default"}), passive=True)
        with self.assertRaisesRegex(ValueError, "missing initial keyframe"):
            validate_semantics(self.ir({}))
        for semantics, actuators, message in (({"channels": {}}, (), "object semantics: unknown fields"),
                                              ({"home": "rest"}, (), "unknown object initial keyframe"),
                                              ({}, ({"name": "motor"},), "objects are passive")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                validate_semantics(self.ir(semantics, actuators), passive=True)

    def test_offline_imports(self):
        code = "import sys; import ars.base.contracts.scene.config, ars.base.project.loading; assert not any(n in sys.modules for n in ('newton','warp','mujoco'))"
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
