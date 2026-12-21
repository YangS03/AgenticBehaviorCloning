"""Rubric v2 (batch 1): the three levels, retired ids, unmeasured thresholds, warning cards instead of blocking, the
seal-warnings event, and the new checkers (EFF-01, RBS-01/02/05a, ART-01, INV-01/04, HUM-01 without a name regex,
GEN-06 robot pack files)."""
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ars.agent_workflows_verified import checks
from ars.agent_workflows_verified.checks import common, effects, probes, video
from ars.agent_workflows_verified.driver import session as session_mod
from ars.agent_workflows_verified.rubric import loader

PKG = Path(loader.__file__).resolve().parents[1]


class Levels(unittest.TestCase):
    def test_every_item_has_one_of_three_levels_and_no_blocking_fields(self):
        rubric = loader.Rubric()
        self.assertEqual(set(loader.LEVELS), {"warning", "hint", "report"})
        for item in rubric.items:
            self.assertIn(item["level"], loader.LEVELS, item["id"])
            for gone in ("fail_blocks", "unknown_blocks", "exceptable"):
                self.assertNotIn(gone, item, item["id"])
            for key in ("text", "domain", "measure", "threshold_source"):
                self.assertTrue(item[key].strip(), (item["id"], key))

    def test_retired_ids_are_never_reused(self):
        rubric = loader.Rubric()
        self.assertTrue({"VIS-02", "TSK-02", "CAM-04", "ROB-07"} <= set(rubric.retired))
        self.assertFalse(set(rubric.retired) & set(rubric.by_id))
        for row in rubric.retired.values():
            self.assertTrue(row["why"])
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for path in loader.RUBRIC_DIR.glob("*.json"):
            shutil.copy(path, tmp / path.name)
        data = json.loads((tmp / "GEN.json").read_text(encoding="utf-8"))
        retired_gen = sorted(i for i in rubric.retired if i.startswith("GEN-"))
        if not retired_gen:
            self.skipTest("no retired GEN id")
        data["items"].append(dict(data["items"][0], id=retired_gen[0]))
        (tmp / "GEN.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(loader.RubricError, "never reused"):
            loader.Rubric(tmp)

    def test_a_null_threshold_must_be_listed_unmeasured(self):
        rubric = loader.Rubric()
        self.assertIn("SIL.iou_min", rubric.thresholds["unmeasured"])
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        for path in loader.RUBRIC_DIR.glob("*.json"):
            shutil.copy(path, tmp / path.name)
        th = json.loads((tmp / "thresholds.json").read_text(encoding="utf-8"))
        th["unmeasured"].pop("SIL.iou_min")
        (tmp / "thresholds.json").write_text(json.dumps(th), encoding="utf-8")
        with self.assertRaisesRegex(loader.RubricError, "unmeasured"):
            loader.Rubric(tmp)

    def test_unmeasured_threshold_is_na_not_unknown(self):
        def check():
            raise common.Unmeasured("SIL.iou_min")
        row, = common.guarded("VIS-08", "scene", "model", check)
        self.assertEqual(row["verdict"], "n/a")
        self.assertIn("unmeasured threshold", row["reason"])


class Cards(unittest.TestCase):
    def setUp(self):
        self.session = session_mod.Session(session_mod.profile_ids()[0])
        items = [i for i in self.session._checkable() if i["level"] in ("warning", "hint")]
        self.item = items[0]
        self.module = sorted(session_mod._modules(self.item))[0]

    def test_a_fail_is_a_warning_card_with_the_decision_fields(self):
        v = common.V(self.item["id"], "obj", "fail", "ars", measure={"x": 1}, reason="too far")
        cards = self.session.warning_cards([v], ran=[self.module])
        card = next(c for c in cards if c["id"] == self.item["id"])
        for key in ("level", "property", "target", "verdict", "measure", "threshold", "threshold_source", "where",
                    "impact", "actor", "rework_cost", "reason"):
            self.assertIn(key, card)
        self.assertEqual(card["actor"], "agent")
        self.assertEqual(card["property"], self.item["text"])

    def test_pass_and_report_only_rows_make_no_card_and_framework_rows_are_marked(self):
        ok = common.V(self.item["id"], "obj", "pass", "ars")
        self.assertFalse([c for c in self.session.warning_cards([ok], ran=[self.module]) if c["id"] == self.item["id"]])
        shown = dict(common.V(self.item["id"], "obj", "unknown", "ars"), report_only=True)
        self.assertFalse([c for c in self.session.warning_cards([shown], ran=[self.module]) if c["id"] == self.item["id"]])
        later = effects.not_judged(self.item["id"], 2)
        card = next(c for c in self.session.warning_cards([later], ran=[self.module]) if c["id"] == self.item["id"])
        self.assertEqual(card["actor"], "framework")

    def test_report_items_never_make_cards(self):
        reports = [i for i in self.session._checkable() if i["level"] == "report"]
        if not reports:
            self.skipTest("no report item in this profile")
        item = reports[0]
        cards = self.session.warning_cards([common.V(item["id"], "x", "fail", "ars")], ran=sorted(session_mod._modules(item)))
        self.assertFalse([c for c in cards if c["id"] == item["id"]])

    def test_no_session_api_refuses_a_trial(self):
        self.assertFalse(hasattr(self.session, "must_unknown"))
        self.assertTrue((PKG / "events" / "seal-warnings.md").is_file())
        self.assertFalse((PKG / "events" / "seal-blocked.md").exists())
        self.assertFalse((PKG / "events" / "trial-refused.md").exists())
        self.assertNotIn("refuse_start", Path(session_mod.__file__).read_text(encoding="utf-8"))


class Summary(unittest.TestCase):
    def test_levels_label_the_lines(self):
        items = [dict(id="A-01", level="warning"), dict(id="A-02", level="hint"), dict(id="A-03", level="report")]
        rows = [common.V("A-01", "t", "fail", "x", reason="w"), common.V("A-02", "t", "fail", "x", reason="h"),
                common.V("A-03", "t", "fail", "x", reason="r"), common.V("A-03", "t", "unknown", "x", reason="u")]
        text = common.summary("m", rows, "p", items=items)
        self.assertIn("warning=1", text)
        self.assertIn("hint=1", text)
        self.assertIn("report=1", text)
        self.assertNotIn(": u", text)  # a report item's unknown is left out of the lines

    def test_not_judged_rows_are_framework_rows(self):
        self.assertTrue(common.framework_error(probes.not_judged("RBS-03", 3)))
        self.assertTrue(common.framework_error(effects.not_judged("EFF-02", 2)))


class Eff01(unittest.TestCase):
    def test_clean_samples_pass(self):
        row, = effects.finite_state([{"body_q": [[0.0] * 7], "step": 1}, {"body_q": [[1.0] * 7], "step": 2}])
        self.assertEqual(row["verdict"], "pass")

    def test_a_nan_names_the_sample_step_and_body(self):
        states = [{"body_q": [[0.0] * 7, [0.0] * 7], "body_names": ["a", "b"], "step": 1},
                  {"body_q": [[0.0] * 7, [math.nan] * 7], "body_names": ["a", "b"], "step": 5}]
        row, = effects.finite_state(states)
        self.assertEqual(row["verdict"], "fail")
        self.assertEqual(row["measure"]["first"]["sample"], 1)
        self.assertIn("(b)", row["reason"])

    def test_nan_outside_the_state_keys_and_run_health_count(self):
        row, = effects.finite_state([{"extra": {"x": [1.0, math.nan]}}])
        self.assertEqual(row["verdict"], "fail")
        row, = effects.finite_state([{"run_health": {"nonfinite": 3, "step": 9}}])
        self.assertEqual(row["verdict"], "fail")
        self.assertEqual(effects.finite_state([])[0]["verdict"], "unknown")

    def test_without_a_trial_every_eff_item_is_na(self):
        rows = effects.run(None, ["EFF-01", "EFF-02"], skipped_trial="no trial")
        self.assertEqual({r["verdict"] for r in rows}, {"n/a"})


class Rbs(unittest.TestCase):
    def ctx(self, objects=(), scene=None, idle=None):
        ctx = SimpleNamespace(objects=list(objects), scene=scene or {}, ws=SimpleNamespace(root=Path(".")))
        if idle is not None:
            ctx._rbs_idle = idle
        return ctx

    def test_rbs03_04_without_a_bound_trial_are_not_judged(self):
        rows = probes.run(self.ctx(), {"RBS-03", "RBS-04"}, lambda: {})
        self.assertEqual({r["verdict"] for r in rows}, {"unknown"})
        self.assertTrue(all(r["reason"].startswith("not judged: ") for r in rows))

    def test_rbs01_pass_and_fail_from_the_idle_rollout(self):
        idle = dict(steps=10, trial_steps=10, first_success=None, metrics=None, error=None)
        self.assertEqual(probes.idle_goal(self.ctx(idle=idle), {})[0]["verdict"], "pass")
        idle = dict(idle, first_success=4, metrics={"lid.open": True, "x": 0.1})
        row, = probes.idle_goal(self.ctx(idle=idle), {})
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("step 4", row["reason"])
        self.assertIn("lid.open", row["reason"])

    def test_rbs01_rollout_error_is_a_checker_error_not_a_pass(self):
        idle = dict(steps=10, trial_steps=10, first_success=None, metrics=None, error="boom")
        rows = probes.run(self.ctx(idle=idle), {"RBS-01"}, lambda: {})
        self.assertEqual(rows[0]["verdict"], "unknown")
        self.assertTrue(common.framework_error(rows[0]))

    def test_rbs02_passes_without_non_robot_actuators_and_follows_rbs01_with_them(self):
        self.assertEqual(probes.rig_only(self.ctx(), {})[0]["verdict"], "pass")
        idle = dict(steps=10, trial_steps=10, first_success=2, metrics={}, error=None)
        row, = probes.rig_only(self.ctx(scene={"rules": [{"id": "r1"}]}, idle=idle), {})
        self.assertEqual(row["verdict"], "fail")
        self.assertEqual(row["measure"]["count"], 1)


class Art01(unittest.TestCase):
    XML = """<mujoco><worldbody>
      <body name="carcass"><geom name="box" type="box" size=".1 .1 .1"/>
        <body name="door"><joint name="hinge" type="hinge"/><geom name="panel" type="box" size=".1 .01 .1"/></body>
        <body name="shelf"><joint name="loose" type="slide"/><geom name="board" type="box" size=".1 .1 .01"/></body>
      </body></worldbody></mujoco>"""

    def obj(self, sidecar):
        return SimpleNamespace(name="cab", sidecar=sidecar,
                               names_with_role=lambda role: {k for k, v in (sidecar.get("parts") or {}).items() if v == role})

    def om(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string(self.XML)
        joints = [dict(name=model.joint(j).name) for j in range(model.njnt) if model.jnt_type[j] in (2, 3)]
        return SimpleNamespace(model=model, joints=joints)

    def test_openings_and_fixed_parts_match_the_model(self):
        from ars.agent_workflows_verified.checks.mj import joints_match_parts
        om = self.om()
        self.assertEqual(joints_match_parts(self.obj({}), om)[0]["verdict"], "n/a")
        good = {"openings": {"hinge": []}, "parts": {"box": "fixed"}}
        self.assertEqual(joints_match_parts(self.obj(good), om)[0]["verdict"], "pass")
        bad = {"openings": {"nope": []}, "parts": {"board": "fixed"}}
        row, = joints_match_parts(self.obj(bad), om)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("'nope'", row["reason"])
        self.assertIn("carries joints", row["reason"])


class Inventory(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        (self.root / "evidence").mkdir()
        (self.root / "evidence" / "inventory.json").write_text(json.dumps({"objects": [
            {"id": "mug", "role": "touched", "physics": ["rigid"]},
            {"id": "table", "role": "support", "physics": "fixed"},
            {"id": "poster", "role": "context", "physics": {"fixed": True}}]}), encoding="utf-8")

    def ctx(self, names):
        return SimpleNamespace(ws=SimpleNamespace(root=self.root), objects=[SimpleNamespace(name=n) for n in names])

    def test_inv01_and_inv04(self):
        self.assertEqual(video.inventory_check(self.ctx(["mug", "table"]), "INV-01")[0]["verdict"], "pass")
        row, = video.inventory_check(self.ctx(["mug"]), "INV-01")
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("table", row["reason"])
        row, = video.inventory_check(self.ctx(["mug", "table"]), "INV-04")
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("poster", row["reason"])

    def test_hum01_reads_the_inventory_not_object_names(self):
        from ars.agent_workflows_verified.flows.human2sim.checks.human import check_person
        data = {"embodiment": {"human": {"excluded": True, "cue": "hands at frame 3"}}}
        # a scene object named like a person passes when the inventory lists it (no name regex)
        (self.root / "evidence" / "inventory.json").write_text(json.dumps({"objects": [
            {"id": "human_hand_cream", "role": "touched", "physics": ["rigid"]}]}), encoding="utf-8")
        self.assertEqual(check_person(self.ctx(["human_hand_cream"]), data)[0]["verdict"], "pass")
        row, = check_person(self.ctx(["human_hand_cream", "arm"]), data)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("arm", row["reason"])
        row, = check_person(self.ctx(["human_hand_cream"]), {"embodiment": {"human": {"excluded": False}}})
        self.assertEqual(row["verdict"], "fail")


class NoNameRules(unittest.TestCase):
    def test_checkers_carry_no_name_regexes(self):
        for rel in ("checks/film_lid.py", "checks/seams.py", "flows/human2sim/checks/human.py"):
            text = (PKG / rel).read_text(encoding="utf-8")
            self.assertNotIn("PERSON", text, rel)
            self.assertNotRegex(text, r"re\.compile\(r?\"[^\"]*(lid|film|seam|person|human)", rel)

    def test_part_roles_include_fixed(self):
        from ars.base.contracts.robots.part_roles import PART_ROLES
        self.assertIn("fixed", PART_ROLES)


class Gen06(unittest.TestCase):
    def test_robot_pack_files_follow_manifest_and_model_references(self):
        from ars.agent_workflows_verified.checks.static import robot_pack_files
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        pack = root / "robots" / "arm"
        (pack / "meshes").mkdir(parents=True)
        (pack / "manifest.json").write_text(json.dumps({"model": "arm.xml", "unused": "missing.stl"}), encoding="utf-8")
        (pack / "arm.xml").write_text('<mujoco><compiler meshdir="meshes"/><asset><mesh file="link.stl"/></asset></mujoco>',
                                      encoding="utf-8")
        (pack / "meshes" / "link.stl").write_text("solid", encoding="utf-8")
        tracked = {"robots/arm/manifest.json", "robots/arm/arm.xml", "robots/arm/meshes/link.stl", "other.txt"}
        ctx = SimpleNamespace(scene={"robots": [{"pack": "robots/arm/manifest.json"}]}, ws=SimpleNamespace(root=root))
        self.assertEqual(robot_pack_files(ctx, tracked), tracked - {"other.txt"})


if __name__ == "__main__":
    unittest.main()
