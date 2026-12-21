"""Phase execution, bounded diagnostics and grouped parameter provenance."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ars.agent_workflows_verified.checks import pre_trial, run, static, task
from ars.agent_workflows_verified.scene_tools import scorecard


class Slimming(unittest.TestCase):
    def test_pre_trial_selection(self):
        calls = []
        module = SimpleNamespace(run=lambda ctx, phase="all": (calls.append(phase) or "out", []))
        ctx = SimpleNamespace(commit="abc", tree="def", run_dir="out", ws=SimpleNamespace(config={}), items=[])
        with patch.object(run, "Context", return_value=ctx), patch.object(run, "checker_module", return_value=module) as get:
            run.run(quiet=True, phase="pre-trial")  # full modules holding pre-trial items; task keeps its branch
            self.assertEqual([c.args[0] for c in get.call_args_list], ["static", "mj", "scan", "ars", "video", "task", "final"])
            self.assertEqual(calls, ["all"] * 5 + ["pre-trial", "all"])
            self.assertEqual(ctx.pre_trial, pre_trial("video-task"))
        for profile in ("video-task", "video-replay", "video-scene", "scan-scene", "scan-task"):
            with self.subTest(profile=profile):
                ctx.ws.config = {"profile": {"id": profile, "sha256": "1" * 64}}
                with patch.object(run, "Context", return_value=ctx), patch.object(run, "checker_module", return_value=module) as get:
                    run.run(quiet=True, phase="pre-trial")
                    self.assertEqual(get.call_count > 0, bool(pre_trial(profile)))
        ctx = SimpleNamespace(scene={"robots": [{"name": "r"}]}, run_dir=__import__("pathlib").Path("out"))
        with patch.object(task, "evidence", return_value={}), patch.object(task, "robot_check", return_value=[]) as robot, \
             patch.object(task, "feasibility_check", return_value=[]) as feasibility, \
             patch.object(task, "task_check", side_effect=AssertionError("trial executed")), \
             patch.object(task, "trace_check", side_effect=AssertionError("trace executed")), \
             patch.object(task, "rules_check", side_effect=AssertionError("rules executed")), \
             patch.object(task, "write_module", return_value="out"):
            task.run(ctx, phase="pre-trial")
            self.assertEqual(robot.call_count, 3)
            feasibility.assert_called_once()

        import json
        import tempfile
        import time
        from pathlib import Path
        from ars.agent_workflows_verified.checks.common import write_module
        with tempfile.TemporaryDirectory() as folder:
            ctx = SimpleNamespace(run_dir=Path(folder), commit="c", tree="t")
            full = [{"id": "TSK-01", "verdict": "fail"}]
            first = write_module(ctx, "task", full, {}, time.monotonic())
            ctx.phase = "pre-trial"
            second = write_module(ctx, "task", [], {}, time.monotonic())
            self.assertNotEqual(first, second)
            self.assertEqual(json.loads(first.read_text())["verdicts"], full)

    def test_video_scene_scorecard_applicability(self):
        from r2s_support import Sandbox, rubric_for
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace, dump_json
        box = Sandbox()
        self.addCleanup(box.cleanup)
        ws = Workspace(box.init())
        card, _ = scorecard.build(ws, rubric=rubric_for(ws.root))
        self.assertEqual(card["profile"], "video-task")
        self.assertEqual(next(c for c in card["cells"] if c["id"] == "FRM-01")["verdict"], "n/a")
        dump_json(ws.meta_dir / "workspace.json", {**ws.config, "profile": {"id": "video-scene", "sha256": "1" * 64}})
        ws = Workspace(ws.root)
        card, _ = scorecard.build(ws, rubric=rubric_for(ws.root))
        self.assertEqual(card["profile"], "video-scene")
        expected = {"FRM-01", "GEO-03", "ROB-01", "ROB-02", "ROB-03", "TSK-01", "TSK-03", "TSK-04", "TRC-01", "TRC-02", "TRC-03"}
        for cell in card["cells"]:
            if cell["id"] in expected:
                self.assertEqual(cell["verdict"], "n/a", cell)
                self.assertTrue(cell["reason"], cell)
        pre, _ = scorecard.build(ws, "pre-trial", rubric_for(ws.root))
        self.assertEqual(pre["cells"], [])
        self.assertIn("unknown=0", scorecard.short(card, phase="pre-trial"))
        dump_json(ws.meta_dir / "workspace.json", {**ws.config, "profile": {"id": "video-replay", "sha256": "2" * 64}})
        card, _ = scorecard.build(Workspace(ws.root), rubric=rubric_for(ws.root))
        self.assertNotEqual(next(c for c in card["cells"] if c["id"] == "TSK-01")["verdict"], "n/a")

    def test_scorecard_grouping_needs_and_limit(self):
        cells = [dict(id="GEN-02", target=f"item{i}", verdict="fail", reason="missing params") for i in range(200)]
        cells += [dict(id="VIS-01", target="scene", verdict="unknown", reason="VIS-01.limit is not set in thresholds.json")] * 31
        text = scorecard.short({"cells": cells})
        self.assertIn("fail=200", text)
        self.assertIn("GEN-02 x200", text)
        self.assertIn("needs: evidence/<object>.json:params", text)
        self.assertIn("threshold not set: 31", text)
        cells += [dict(id="GEN-02", target="item", verdict="fail", reason=str(i)*100) for i in range(100)]
        text = scorecard.short({"cells": cells})
        self.assertLessEqual(len((text + "\n").encode()), scorecard.BUDGET)
        self.assertIn("remaining fail groups=", text)
        self.assertIn("full: scorecard.json", text)
        self.assertIn("fail=300", text)
        text = scorecard.short({"cells": [dict(id="TSK-01", target="scene", verdict="unknown", reason="trial is bound to another scene tree"),
                                           dict(id="ARS-03", target="scene", verdict="fail", reason="cannot load")]},
                              "/" + "x" * 600 + "/scorecard.pre-trial.json", "pre-trial")
        self.assertIn("needs: scene.json:", text)
        self.assertIn("full: scorecard.pre-trial.json", text)
        text = scorecard.short({"cells": [dict(id="TSK-01", target="scene", verdict="unknown", reason="trial is bound to another scene tree")]})
        self.assertIn("trial is bound to another scene tree", text)
        self.assertNotIn("needs trial", text)

    def test_grouped_parameter_coverage(self):
        keys = ["piece1.size", "piece2.size", "piece2.pos"]
        valid = {"level": "inferred", "cue": "observed extent"}
        expanded, unmatched = static.expand_parameters({"piece*.size": valid, "piece2.pos": valid}, keys)
        self.assertEqual(set(expanded), set(keys))
        self.assertEqual(unmatched, [])
        self.assertEqual(static.expand_parameters({"absent*.size": valid}, keys), ({}, ["absent*.size"]))
        expanded, _ = static.expand_parameters({"piece*.size": valid, "piece1.size": {"level": "bad"}}, keys)
        self.assertEqual(len(expanded["piece1.size"]), 2)

        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder) / "model.xml"
            entry.write_text('<mujoco><worldbody><body name="root"><geom name="piece1" size="1"/><geom name="piece2" size="1"/></body></worldbody></mujoco>')
            obj = SimpleNamespace(entry=entry, name="item", sidecar_path=Path(folder)/"item.json",
                                  sidecar={"params": {"piece*.size": valid}})
            for params, expected in [({"piece*.size": valid}, "pass"),
                                     ({"absent*.size": valid}, "fail"),
                                     ({"piece*.size": valid, "piece1.size": {"level": "bad"}}, "fail")]:
                obj.sidecar["params"] = params
                verdicts, _ = static.check_object(SimpleNamespace(), obj, [], set())
                self.assertEqual(next(v["verdict"] for v in verdicts if v["id"] == "GEN-02"), expected)
