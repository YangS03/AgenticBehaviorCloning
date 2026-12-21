"""Neutral evidence fixture: bounded motion, exceeded model limits and unknowns."""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified.checks import task
from ars.agent_workflows_verified.checks.common import guarded
from ars.agent_workflows_verified.scene_tools.lib import sha256_file
from ars.agent_workflows_verified.driver import trial as driver_trial
from ars.agent_workflows_verified.flows.real2sim import flow as r2s_flow


class Feasibility(unittest.TestCase):
    def test_current_policy_keeps_feasibility_diagnostic(self):
        items = Rubric().by_id
        self.assertEqual(items["TSK-04"]["level"], "hint")
        self.assertEqual(items["TSK-01"]["level"], "warning")

    def test_step_evidence_and_limits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def ref(name, value):
                path = root / name
                path.write_text(json.dumps(value), encoding="utf-8")
                return {"path": name, "sha256": sha256_file(path)}
            scene_ref = ref("scene.json", {"robots": []})
            ctx = SimpleNamespace(ws=SimpleNamespace(root=root, scene_json=root / "scene.json"),
                scene={"robots": [{"name": "robot", "pack": "model.json"}]})
            model = {"matches": True, "sha256": "b" * 64,
                "joints": [{"name": "axis", "type": 2, "limited": True, "range": [-1., 1.]}],
                "actuators": [{"name": "drive", "ctrllimited": True, "ctrlrange": [-2., 2.]}]}
            source = ref("measurements.json", {"scope": "fixture measurements"})
            report = {"scene_sha256": scene_ref["sha256"], "step_id": "s1",
                "coverage": {"actions_complete": True, "key_pose_indices": [0]},
                "robots": {"robot": {"model_sha256": model["sha256"], "joints": {"axis": [-.2, .4]},
                                     "actuators": {"drive": [-.3, .5]}}},
                "conditions": [{"kind": kind, "status": "pass", "reason": "fixture condition measured", "evidence": source}
                               for kind in ("execution", "precondition")]}
            raw = {"steps": [{"id": "s1", "key_poses": [{"robot": "robot"}], "evidence": {}}]}
            report["step_sha256"] = hashlib.sha256(json.dumps(raw["steps"][0], sort_keys=True,
                separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            data = {"robots": {"robot": {"ir": ref("model.json", model)}}}
            with patch.object(task, "plan", return_value=raw), patch.object(task, "probe", return_value=model):
                cases = [("feasible", "unknown"), ("joint_limit", "fail"), ("control_limit", "fail"),
                         ("condition_failed", "fail"), ("missing", "unknown"), ("coverage", "unknown"),
                         ("condition_unknown", "unknown"), ("missing_source", "unknown"), ("identity", "unknown"), ("stale_step", "unknown"), ("joint_and_source_missing", "fail"),
                         ("joint_and_status_missing", "fail"), ("joint_and_actuator_missing", "fail"),
                         ("condition_and_other_missing", "fail"), ("untrusted_and_limit", "unknown")]
                for case, expected in cases:
                    with self.subTest(case=case):
                        value = copy.deepcopy(report)
                        if case == "joint_limit": value["robots"]["robot"]["joints"]["axis"] = [-.2, 1.1]
                        if case == "control_limit": value["robots"]["robot"]["actuators"]["drive"] = [-.3, 2.1]
                        if case == "condition_failed": value["conditions"][0]["status"] = "fail"
                        if case == "coverage": value["coverage"]["key_pose_indices"] = []
                        if case == "condition_unknown": value["conditions"][0]["status"] = "unknown"
                        if case == "missing_source": value["conditions"][0]["evidence"]["path"] = "absent.json"
                        if case == "stale_step": value["step_sha256"] = "d" * 64
                        if case == "identity": value["robots"]["robot"]["model_sha256"] = "c" * 64
                        if case.startswith("joint_and_"):
                            value["robots"]["robot"]["joints"]["axis"] = [-.2, 1.1]
                            if case == "joint_and_source_missing": value["conditions"][0]["evidence"]["path"] = "absent.json"
                            if case == "joint_and_status_missing": del value["conditions"][0]["status"]
                            if case == "joint_and_actuator_missing": del value["robots"]["robot"]["actuators"]
                        if case == "condition_and_other_missing":
                            value["conditions"][0]["status"] = "fail"
                            del value["conditions"][1]["evidence"]
                        if case == "untrusted_and_limit":
                            value["robots"]["robot"]["joints"]["axis"] = [-.2, 1.1]
                            value["robots"]["robot"]["model_sha256"] = "c" * 64
                        raw["steps"][0]["evidence"] = {"feasibility": ref("evidence.json", value)} if case != "missing" else {}
                        rows = guarded("TSK-04", "scene", "model", lambda: task.feasibility_check(ctx, data))
                        self.assertEqual([row["verdict"] for row in rows], [expected], rows)
                        if case == "feasible":
                            self.assertEqual(rows[0]["measure"]["static_envelope_consistency"], "pass")
                            self.assertIn("no supported content checker", rows[0]["measure"]["unresolved"][0])
                        if case.startswith("joint_and_") or case == "condition_and_other_missing":
                            self.assertTrue(rows[0]["measure"]["unresolved"], rows)

    def test_pre_trial_parses_driver_task(self):
        from ars.agent_workflows_verified.driver.run import Pipeline
        from ars.base.contracts.agent import budgets
        from ars.base.tasks.definition import load_task
        limits = budgets.resolve()
        recon_tokens = budgets.section(limits, 'stages.recon')['tokens']
        trial_budgets = dict(budgets.section(limits, 'episode'), tokens=recon_tokens)
        with TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP")) as directory:
            root = Path(directory)
            scene = root / "scene.json"
            scene.write_text(json.dumps({"schema_version": 1, "bodies": [
                {"name": "box", "position": [0, 0, 1], "half_extents": [.1, .1, .1]}]}))
            (root / "task.md").write_text("Move the box.")
            path = root / "task.json"
            goal = {"kind": "body_axis", "subject": "box", "index": 2, "lower": .99, "upper": 1.01}
            raw = {"schema": "ars.task.v2", "name": "move_box", "goal": goal, "max_steps": 10}
            def context():
                return SimpleNamespace(run_dir=root, scene={"robots": []},
                    th=lambda item, key: Rubric().thresholds[item][key],
                    ws=SimpleNamespace(scene_json=scene, config={"inputs": {"root": str(root)}},
                        env=lambda: {"task": str(path), "trial_budgets": trial_budgets}, ars_command=lambda: ([sys.executable], dict(os.environ)),
                        ars_roots=lambda run_dir: (None, root / "cache")))
            actual_probe = task.probe
            def probe(ctx, operation, **kwargs):
                return (actual_probe(ctx, operation, **kwargs) if operation == "task" else
                        {"errors": {where: [] for where in kwargs.get("sources", {})}})
            data = {"plan": {"plan_id": "a" * 64}}
            for named in (False, True):
                ctx = context()
                with self.subTest(named=named):
                    value = dict(raw)
                    if not named:del value["name"]
                    path.write_text(json.dumps(value))
                    with patch.object(task, "plan", return_value={"steps": []}), \
                         patch.object(task, "probe", side_effect=probe), \
                         patch.object(task, "nonempty", return_value=[]):
                        rows = task.feasibility_check(ctx, data, "pre-trial")
                    if not named:
                        self.assertEqual((rows[0]["id"], rows[0]["verdict"]), ("TSK-04", "fail"))
                        self.assertIn("task name: invalid stable identifier: None", rows[0]["reason"])
                    else:
                        self.assertEqual(rows, [])
                        driver = SimpleNamespace(limits=limits, task_text="Move the box.", agent=SimpleNamespace(workflow="real2sim"),
                                                flow=r2s_flow)
                        expected = driver_trial.task(driver, value, scene, plan_id="a" * 64, recon_tokens=recon_tokens)
                        self.assertEqual(json.loads((root / "pre-trial-task.json").read_text()), expected)
                        self.assertEqual(load_task(root / "pre-trial-task.json").name, "move_box")
            # recon5 g1: video-replay has no plan and TSK-04 is n/a there, yet the trial loads task.json. The
            # precondition runs the same load for every trial profile (the replay mapping stays in task.json) and the
            # scorecard leads with it, naming leaf, subject and rule.
            from ars.agent_workflows_verified.scene_tools import scorecard
            from ars.base.tasks.definition import GOAL_REFERENCE_FORMS
            replay = dict(raw, goal=dict(kind="all", of=[goal, dict(goal, subject="bread")]), replay={"schema": "fixture"})
            path.write_text(json.dumps(replay))
            with patch.object(task, "probe", side_effect=probe):
                errors = task.task_preconditions(context(), {})
            self.assertEqual(len(errors), 1, errors)
            for text in ("unknown goal body 'bread' at goal.of[1].subject: not of that form", GOAL_REFERENCE_FORMS["body"],
                         "scene bodies ['box']"):
                self.assertIn(text, errors[0])
            card = {"profile": "video-replay", "cells": [],
                    "preconditions": [{"module": "task", "problem": errors[0]}]}
            lines = scorecard.short(card, phase="pre-trial").splitlines()
            self.assertIn("precondition_fail=1", lines[0])
            self.assertTrue(lines[1].startswith("FAIL precondition task: unknown goal body 'bread'"), lines)

    def test_pre_trial_rejects_unknown_goal_link(self):
        from ars.base.tasks.definition import Goal
        bodies = ["lid/lid/worldbody/lid", "jar/jar/worldbody/jar"]
        raw = {"steps": [{"id": "s1", "done_when": {"kind": "object_link_axis", "subject": "lid/lid", "frame": "jar/cap",
                                                    "index": 2, "lower": 0, "upper": 1}}]}
        scene = SimpleNamespace(bodies=[], objects=[SimpleNamespace(name="lid"), SimpleNamespace(name="jar")],
                                model_robots=[], robots=[])
        def probe(ctx, operation, stall_s=120, **data):
            return {"errors": {where: Goal.parse(goal).check(scene, bodies, [], path=where, joint_types=[])
                               for where, goal in data["sources"].items()}}
        ctx = SimpleNamespace(run_dir=Path("run"), ws=SimpleNamespace(scene_json=Path("scene.json"), env=lambda: {},
                                                                      ars_roots=lambda run_dir: (None, Path("cache"))))
        with patch.object(task, "plan", return_value=raw), patch.object(task, "probe", side_effect=probe):
            rows = task.feasibility_check(ctx, {"plan": {"plan_id": "a" * 64}}, "pre-trial")
        self.assertEqual(rows[0]["verdict"], "fail")
        self.assertEqual(len(rows[0]["measure"]["goal_labels"]), 1)
        self.assertIn("jar/cap", rows[0]["reason"])
        self.assertIn("plan step s1 done_when.frame", rows[0]["reason"])
        self.assertIn("jar/jar/worldbody/jar", rows[0]["reason"])


if __name__ == "__main__":
    unittest.main()
