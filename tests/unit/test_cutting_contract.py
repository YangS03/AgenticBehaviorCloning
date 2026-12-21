"""Regression coverage for rigid-cut rebuild boundaries."""

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.robots import JointControl, JointLink, RobotDefinition, RobotInstance
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene
from ars.base.tasks.definition import Goal

SCENE = Path(__file__).resolve().parents[2] / "examples/articulated/special-objects/radish-cut/scene.json"


class CuttingContract(unittest.TestCase):
    def test_cutting_exclusions(self):
        from unittest.mock import patch

        cfg = load_project(SCENE)[0]
        for field in (
            "solver",
            "fba",
            "host",
            "one_way",
            "cloths",
            "softs",
            "rods",
            "num_worlds",
        ):
            with self.subTest(field=field), patch(
                "ars.world.scene.cutting.CuttingExecution", side_effect=AssertionError("reached model construction")
            ):
                values = vars(cfg).copy()
                options = {}
                if field == "num_worlds":
                    options[field] = 2
                else:
                    values[field] = "fba" if field == "solver" else object()
                with self.assertRaisesRegex(ValueError, "rigid cutting"):
                    compile_scene(
                        SimpleNamespace(**values), device="cpu", cache=None, use_cuda_graph=False, **options
                    )

    def test_declared_names_and_unknown_fields(self):
        cfg = load_project(SCENE)[0]
        joint = JointLink("slide", "prismatic", (1.0, 0.0, 0.0), (0.01, 0.01, 0.01), -0.04, 0.04)
        robot = RobotInstance(
            "probe",
            "probe",
            RobotDefinition("probe", (joint,)),
            JointControl((10.0,), (0.4,)),
            (0.1, 0.15, 0.1),
        )
        with self.subTest(case="probe and static"), self.assertRaisesRegex(ValueError, "statics: solver mujoco"):
            replace(cfg, robots=(robot,))
        with self.subTest(case="robot name"), self.assertRaisesRegex(ValueError, "duplicate"):
            replace(cfg, statics=(), robots=(replace(robot, name="radish"),))
        for name in ("board", "knife"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "duplicate"):
                replace(cfg, cuttables=(replace(cfg.cuttables[0], name=name),))
        for name in ("cuttables", "blades"):
            raw = json.loads(json.dumps(cfg.to_dict()))
            raw[name][0]["typo"] = 0
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "typo"):
                SceneConfig.from_dict(raw)

    def test_goal_references(self):
        cfg = load_project(SCENE)[0]
        for kind, subject, valid in [
            ("piece_count", "radish", True),
            ("piece_volume", "radish/2", True),
            ("piece_count", "radish/1", False),
            ("piece_volume", "radish/01", False),
            ("piece_volume", "radish/0", False),
            ("piece_volume", "radish/x", False),
            ("piece_volume", "missing/2", False),
        ]:
            with self.subTest(subject=subject):
                goal = Goal.parse(dict(kind=kind, subject=subject, lower=0, upper=4))
                if valid:
                    goal.bind(cfg)
                else:
                    with self.assertRaises(ValueError):
                        goal.bind(cfg)
