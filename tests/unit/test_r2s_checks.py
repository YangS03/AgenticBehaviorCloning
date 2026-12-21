"""Checkers on hand-made MJCF: a known-good cabinet and variants that each break one property."""
import json
import os
import shutil
import stat
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import r2s_cabinet as cabinet
from r2s_support import POSITION, Sandbox, frames, look_at, rubric_for, run_modules, run_rec, seal_warnings, seal_session, seal_unknown, spot_answer, spot_rows  # noqa: F401  (re-exported to test_r2s_render)


def build(variant="good", drop=None):
    box = Sandbox(scan=cabinet.scan_mesh(POSITION), frames=frames())
    scene = box.init("scene")
    cabinet.write_scene(scene, variant, drop, POSITION)
    code, _, err = run_rec("edit", "-m", f"{variant} cabinet", "--scene", str(scene))
    assert code == 0, err
    return box, scene


def pick(verdicts, item, target=None):
    found = [v for v in verdicts if v["id"] == item and (target is None or v["target"] == target)]
    assert found, f"no verdict for {item} {target}"
    return found


class VideoReferences(unittest.TestCase):
    def test_gen06_counts_video_comparison_masks(self):
        box, scene = build()
        self.addCleanup(box.cleanup)
        folder = scene / "evidence/final"
        folder.mkdir(exist_ok=True)
        for name in ("mask.png", "stray.png"):
            (folder / name).write_bytes(b"mask")
        stray = {"path": "evidence/final/stray.png"}
        (scene / "evidence/video.json").write_text(json.dumps({
            "indexes": [stray], "comparisons": [{"mask": {"path": "evidence/final/mask.png"}, "segmentation": stray}]}))
        code, _, err = run_rec("edit", "-m", "comparison masks", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        ctx, verdicts = run_modules(scene, "static")
        self.assertEqual(pick(verdicts, "GEN-06")[0]["verdict"], "pass")
        from ars.agent_workflows_verified.checks.static import check_revision
        ctx.ws.config["profile"] = {"id": "video-replay"}
        verdicts = check_revision(ctx, ctx.ws.events())
        self.assertEqual(pick(verdicts, "GEN-06")[0]["measure"], ["unreferenced file evidence/final/stray.png"])


    def test_gen06_counts_the_scene_lighting_environment_map(self):
        box, scene = build()
        self.addCleanup(box.cleanup)
        (scene / "evidence/env").mkdir(parents=True)
        (scene / "evidence/env/room.hdr").write_bytes(b"hdr")
        data = json.loads((scene / "scene.json").read_text(encoding="utf-8"))
        data["lighting"] = {"environment": {"hdr": "evidence/env/room.hdr"}}
        (scene / "scene.json").write_text(json.dumps(data), encoding="utf-8")
        code, _, err = run_rec("edit", "-m", "environment map", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        _, verdicts = run_modules(scene, "static")
        self.assertEqual(pick(verdicts, "GEN-06")[0]["verdict"], "pass")

class ArsSpotDirectories(unittest.TestCase):
    def test_same_joint_names_keep_separate_spot_directories(self):
        from ars.agent_workflows_verified.checks import ars
        from ars.agent_workflows_verified.checks.common import Context, guarded
        from ars.agent_workflows_verified.checks.model import ObjectModel
        box, scene = build()
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        first = ctx.objects[0]
        second = replace(first, name="K02")
        joints = ObjectModel(first).joints
        details = {"runs": {}}

        def run_spot(ws, args, work):
            name = json.loads(Path(args[1]).read_text())["objects"][0]["name"]
            state = {"body_names": [f"{name}/{j['body']}" for j in joints],
                     "body_q": [[0, 0, 0, 0, 0, 0, 1] for j in joints]}
            return spot_answer(work, state)

        def check(obj):
            return spot_rows(ctx, obj, ctx.run_dir, 50, details)

        ctx.ws.config["env"]["git"] = shutil.which("git")
        with patch.dict(os.environ, {"PATH": "", "ARS_GIT": ""}), patch.object(ars, "run_ars", side_effect=run_spot) as run:
            verdicts = [v for v in check(first) if v["id"] == "ART-10b"]  # ART-10c: n/a, no spring declared
            self.assertTrue(all(v["verdict"] == "pass" for v in verdicts), verdicts)
            first_work = run.call_args_list[0].args[2]
            marker = first_work.parent / "source" / ".git" / "objects" / "readonly-marker"
            marker.write_text("git object")
            marker.chmod(stat.S_IREAD)
            verdicts += [v for v in check(second) if v["id"] == "ART-10b"]
            self.assertEqual({v["target"]: v["verdict"] for v in verdicts},
                             {f"{obj.name}/{j['name']}": "pass" for obj in (first, second) for j in joints})
            self.assertTrue(marker.is_file())
            self.assertNotEqual(first_work, run.call_args_list[len(joints)].args[2])
            for stored in (ctx.run_dir.parent / "spots").glob("*.json"):  # stored rows: no spot copy is made again
                stored.unlink()
            self.assertTrue(all(v["verdict"] == "pass" for v in check(first) if v["id"] == "ART-10b"))
            self.assertFalse(marker.exists())

    def test_spot_rows_are_stored_per_joint(self):
        # h2s P3: one `ars commands` per joint (state, contacts, rest); the rows come back from the store while every
        # input of the spot and its verdict stays the same
        from ars.agent_workflows_verified.checks import ars
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.checks.model import ObjectModel
        box, scene = build()
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        obj = ctx.objects[0]
        joints = ObjectModel(obj).joints
        limited = len([j for j in joints if j["open"] is not None])
        state = {"body_names": [f"{obj.name}/{j['body']}" for j in joints], "body_q": [[0, 0, 0, 0, 0, 0, 1] for j in joints]}
        ctx.ws.config["env"]["git"] = shutil.which("git")
        with patch.object(ars, "run_ars", side_effect=lambda ws, args, work: spot_answer(work, state)) as run:
            first = spot_rows(ctx, obj, ctx.run_dir, 50, {"runs": {}})
            self.assertEqual(run.call_count, limited)
            self.assertEqual([c["name"] for c in json.loads(Path(run.call_args.args[1][2]).read_text())],
                             ["snapshot", "penetration", "articulation_info", "step"])
            self.assertEqual(spot_rows(ctx, obj, ctx.run_dir, 50, {"runs": {}}), first)
            self.assertEqual(run.call_count, limited)
            ctx.thresholds = {**ctx.thresholds, "ART-10": {**ctx.thresholds["ART-10"], "hinge_drift_max_deg": .25,
                                                           "slide_drift_max_m": .0005}}
            spot_rows(ctx, obj, ctx.run_dir, 50, {"runs": {}})
            self.assertEqual(run.call_count, 2 * limited)
            spot_rows(ctx, replace(obj, position=[0, 0, .5]), ctx.run_dir, 50, {"runs": {}})
            self.assertEqual(run.call_count, 3 * limited)

    def test_spot_scene_loads_with_scene_local_robot_pack(self):
        from ars.agent_workflows_verified.checks import ars
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.checks.model import ObjectModel
        from ars.base.project.loading import load_project
        box, scene = build()
        self.addCleanup(box.cleanup)
        deps = scene / "dependencies" / ("a" * 64)
        shutil.copytree(scene / "packs" / "k01", deps / "packs" / "k01")
        shutil.copytree(scene / "k01", deps / "k01")
        (scene / "behavior.json").write_text("{}")
        code, _, err = run_rec("edit", "-m", "robot pack and behaviour", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        ctx = Context(str(scene), rubric_for(scene))
        manifest = deps / "packs" / "k01" / "manifest.json"
        ctx.scene.update(behavior="behavior.json", robots=[{
            "name": "arm", "pack": f"dependencies/{'a' * 64}/packs/k01/manifest.json", "source_root": f"dependencies/{'a' * 64}"}])
        obj = ctx.objects[0]
        joints = ObjectModel(obj).joints

        def run_spot(ws, args, work):
            try:
                load_project(args[1])
            except Exception as error:
                return False, None, "", f"{type(error).__name__}: {error}"
            state = {"body_names": [f"{obj.name}/{j['body']}" for j in joints],
                     "body_q": [[0, 0, 0, 0, 0, 0, 1] for j in joints]}
            return spot_answer(work, state)

        ctx.ws.config["env"]["git"] = shutil.which("git")
        with patch.object(ars, "run_ars", side_effect=run_spot):
            verdicts = [v for v in spot_rows(ctx, obj, ctx.run_dir, 50, {"runs": {}}) if v["id"] == "ART-10b"]
        self.assertEqual({v["target"]: v["verdict"] for v in verdicts},
                         {f"{obj.name}/{j['name']}": "pass" for j in joints}, verdicts)


class InitialJointRefs(unittest.TestCase):
    def test_ref_conflict_and_consistent_initial(self):
        from ars.agent_workflows_verified.checks import static
        from ars.agent_workflows_verified.checks.common import Context
        box, scene = build()
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        obj = ctx.objects[0]
        obj.entry.write_text('<mujoco><worldbody><body name="drawer">'
                             '<joint name="slide" type="slide" ref="0.1" range="0 0.2"/>'
                             '<geom name="box" type="box" size="0.1 0.1 0.1"/>'
                             '</body></worldbody></mujoco>')
        for initial, flagged in [({"slide": 0.0}, True), ({}, True), ({"slide": 0.1}, False)]:
            with self.subTest(initial=initial):
                ctx.scene["objects"][0]["initial_joints"] = initial
                verdicts, _ = static.check_object(ctx, obj, [], [])
                warnings = [v for v in verdicts if v["id"] == "ARS-02"]
                self.assertEqual(bool(warnings), flagged)
                if flagged:
                    self.assertEqual(warnings[0]["verdict"], "unknown")
                    self.assertIn(f"joint slide: ref=0.1, initial_joints={initial.get('slide')!r}",
                                  warnings[0]["reason"])


class ObjectScalePhysics(unittest.TestCase):
    def test_material_and_volume_fixtures(self):
        from ars.agent_workflows_verified.checks import mj, static
        from ars.agent_workflows_verified.checks.common import Context
        cases = [("glass jar", 0.3, "glass", "pass"),
                 ("wooden cabinet", 40.0, "wood", "pass"),
                 ("underweight cabinet", 0.3, "wood", "fail"),
                 ("missing material prior", 0.3, None, "pass")]
        for label, mass, material, expected in cases:
            with self.subTest(label=label):
                box, scene = build()
                self.addCleanup(box.cleanup)
                ctx = Context(str(scene), rubric_for(scene))
                obj = ctx.objects[0]
                # Hollow square jar: four walls and a bottom; cabinet: solid wood volume.
                sizes = [(0.035, 0.002, 0.04), (0.035, 0.002, 0.04),
                         (0.002, 0.031, 0.04), (0.002, 0.031, 0.04), (0.035, 0.035, 0.002)]
                positions = [(0, 0.033, 0.042), (0, -0.033, 0.042),
                             (0.033, 0, 0.042), (-0.033, 0, 0.042), (0, 0, 0)]
                if "cabinet" in label:
                    sizes, positions = [(0.25, 0.2, 0.2)], [(0, 0, 0)]
                volume = sum(8 * x * y * z for x, y, z in sizes)
                geoms = [f'<geom name="solid{i}" type="box" size="{x} {y} {z}" '
                         f'pos="{px} {py} {pz}" density="{mass / volume}" friction="0.5 0.005 0.0001"/>'
                         for i, ((x, y, z), (px, py, pz)) in enumerate(zip(sizes, positions))]
                obj.entry.write_text('<mujoco><worldbody><body name="item">' + ''.join(geoms) + '</body></worldbody></mujoco>')
                obj.sidecar = {"params": {f"solid{i}.friction": {"level": "prior", "material": material}
                                          for i in range(len(geoms))} if material else {}}
                sc = mj.Scene(ctx)
                verdicts, _ = mj.object_checks(ctx, sc, obj, None)
                v = pick(verdicts, "PHY-03")[0]
                self.assertEqual(v["verdict"], expected, v)
                self.assertAlmostEqual(v["measure"]["total_mass_kg"], mass)
                lo, hi = v["threshold"]["total_mass_kg"]
                self.assertEqual(lo <= mass <= hi, expected == "pass")
                verdicts, _ = static.check_object(ctx, obj, [], [])
                for v in pick(verdicts, "PHY-05"):
                    self.assertEqual(v["verdict"], "pass" if material else "unknown", v)
                    if not material:
                        self.assertIn("missing sidecar material prior", v["reason"])


class JointlessObject(unittest.TestCase):
    def test_per_joint_items_are_na(self):
        from ars.agent_workflows_verified.checks import ars, mj, static
        from ars.agent_workflows_verified.checks.common import Context
        box, scene = build()
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        obj = ctx.objects[0]
        obj.entry.write_text('<mujoco><worldbody><body name="item"><freejoint/><geom name="solid" type="box" '
                             'size="0.03 0.03 0.03" density="500"/></body></worldbody></mujoco>')
        obj.sidecar = {"params": {}}
        verdicts = (mj.object_checks(ctx, mj.Scene(ctx), obj, None)[0] + static.check_object(ctx, obj, [], [])[0]
                    + spot_rows(ctx, obj, ctx.run_dir, 50, {"runs": {}}))
        items = ("ART-03a", "ART-04", "ART-05a", "ART-06", "ART-07", "ART-08", "ART-08b", "ART-10a", "ART-10b", "ART-10c",
                 "ART-11", "ART-12")
        self.assertEqual({v["id"]: (v["target"], v["verdict"]) for v in verdicts if v["id"] in items},
                         dict.fromkeys(items, (obj.name, "n/a")))


class HandleGap(unittest.TestCase):
    def test_gap_is_measured_to_the_front_behind_the_handle(self):
        from ars.agent_workflows_verified.checks import mj
        from ars.agent_workflows_verified.checks.common import Context
        box, scene = build()
        self.addCleanup(box.cleanup)
        ctx = Context(str(scene), rubric_for(scene))
        obj = ctx.objects[0]
        tagged = obj.sidecar["parts"]
        untagged_posts = {k: v for k, v in tagged.items() if k not in ("door_post_a", "door_post_b")}
        no_front = {k: v for k, v in tagged.items() if v != "front"}
        for label, parts, verdict in (("posts tagged handle", tagged, "pass"), ("untagged posts", untagged_posts, "pass"),
                                      ("no front", no_front, "unknown")):
            with self.subTest(label=label):
                obj.sidecar = {**obj.sidecar, "parts": parts}
                verdicts, _ = mj.object_checks(ctx, mj.Scene(ctx), obj, None)
                v = pick(verdicts, "COL-06", "K01/door")[0]
                self.assertEqual(v["verdict"], verdict, v)
                if verdict == "pass":
                    self.assertAlmostEqual(v["measure"]["gap_m"], 0.025, delta=0.001)  # grip back 0.045, panel face 0.02
                    self.assertEqual(v["measure"]["behind"], ["door_panel"])
                else:
                    self.assertIn("tagged front", v["reason"])


class GoodCabinet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box, cls.scene = build("good")
        cls.ctx, cls.verdicts = run_modules(cls.scene, "static", "mj", "scan", "overlay")

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_auto_items_pass(self):
        expected = ["GEN-02", "GEN-03a", "GEN-04", "GEN-06", "FRM-03", "COL-01", "COL-02", "COL-05",
                    "COL-06", "ART-03a", "ART-04", "ART-05a", "ART-06", "ART-07", "ART-08", "ART-08b", "ART-10a", "ART-11", "ART-12",
                    "PHY-01", "PHY-02a", "PHY-03", "PHY-05", "FRM-01", "GEO-03", "GEO-04", "ARS-04"]
        bad = [(v["id"], v["target"], v["verdict"], v.get("reason"), v.get("measure")) for v in self.verdicts
               if v["id"] in expected and v["verdict"] not in ("pass", "n/a")]
        self.assertEqual(bad, [])
        for item in expected:
            pick(self.verdicts, item)

    def test_overlay_colours_parts_and_hinges(self):
        from PIL import Image
        index = json.loads((self.ctx.run_dir / "overlays" / "index.json").read_text(encoding="utf-8"))
        self.assertIn("magenta", index["legend"])
        img = np.concatenate([np.asarray(Image.open(self.ctx.run_dir / "overlays" / v["overlay"]).convert("RGB")).reshape(-1, 3)
                              for v in index["views"]]).astype(int)
        r, g, b = img[:, 0], img[:, 1], img[:, 2]
        self.assertGreater(int(((r > 200) & (g < 90) & (b > 200)).sum()), 20)  # hinge axis
        self.assertGreater(int(((r > 200) & (g > 170) & (b < 90)).sum()), 5)  # handle edges
        self.assertGreater(int(((r < 90) & (g > 190) & (b > 200)).sum()), 20)  # door and drawer fronts

    def test_unset_values_are_unknown_not_pass(self):
        for v in pick(self.verdicts, "ART-10a"):  # the rest part decides
            self.assertLess(v["measure"]["rest_drift"], 0.5)
        self.assertEqual(pick(self.verdicts, "GEN-05")[0]["verdict"], "unknown")
        self.assertEqual(pick(self.verdicts, "GEN-01")[0]["verdict"], "unknown")  # no replay yet

    def test_measures_are_reported(self):
        geo = pick(self.verdicts, "GEO-03")[0]["measure"]
        self.assertGreater(geo["visible_samples"], 0)
        self.assertIn("precision", geo)
        self.assertAlmostEqual(pick(self.verdicts, "FRM-01")[0]["measure"]["scan_floor_m"], 0.0, delta=0.005)
        self.assertEqual(pick(self.verdicts, "ART-08", "K01/door_hinge")[0]["measure"]["range_deg"], round(np.degrees(1.75), 2))

    def test_overlay_and_scorecard(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        index = json.loads((self.ctx.run_dir / "overlays" / "index.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(index["views"]), 1)
        self.assertTrue((self.ctx.run_dir / "overlays" / index["views"][0]["overlay"]).is_file())
        ws = Workspace(self.scene)
        card, _ = scorecard.build(ws, rubric=rubric_for(ws.root))
        cells = {(c["id"], c["target"]): c for c in card["cells"]}
        self.assertEqual(cells[("INV-01", "scene")]["verdict"], "n/a")
        held = next(c for c in card["cells"] if c["target"] == "K01" and c["verdict"] == "unknown")
        key = (held["id"], "K01")
        self.assertEqual(cells[("ARS-03", "scene")]["verdict"], "unknown")  # ars module not run here
        self.assertEqual(cells[("VIS-04", "K01")]["verdict"], "n/a")  # no look file: the checker's reason is kept
        self.assertIn("evidence/look/K01.json", cells[("VIS-04", "K01")]["reason"])
        self.assertIsNone(card["cost"]["input_tokens"])  # unknown, never 0
        view = scorecard.failing(card, self.ctx.run_dir / "scorecard.json").splitlines()[1:]
        fails = [c for c in card["cells"] if c["verdict"] == "fail" and c["level"] != "report"]
        unknowns = [c for c in card["cells"] if c["verdict"] == "unknown" and c["level"] in ("warning", "hint")]
        self.assertTrue(unknowns)
        self.assertEqual(sum(l.startswith(("WARNING ", "HINT ")) for l in view), len(fails))
        counts = [int(l.split(" x", 1)[1].split(" ", 1)[0]) for l in view if l.startswith("UNKNOWN ")]
        self.assertLessEqual(sum(counts), len(unknowns))
        self.assertLessEqual(len(view), 25)
        self.assertIn(str(self.ctx.run_dir / "scorecard.json"), view[-1])
        saved = json.loads((self.ctx.run_dir / "scorecard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["cells"], card["cells"])  # display budget never clips the artifact
        os.environ["RECON_ACTOR"] = "agent:test"
        try:
            run_rec("review", "--id", key[0], "--target", "K01", "--verdict", "pass", "--by", "user", "--scene", str(self.scene))
        finally:
            del os.environ["RECON_ACTOR"]
        card, _ = scorecard.build(ws, rubric=rubric_for(ws.root))
        self.assertEqual({(c["id"], c["target"]): c for c in card["cells"]}[key]["verdict"], "unknown")
        run_rec("review", "--id", key[0], "--target", "K01", "--verdict", "pass", "--by", "user", "--scene", str(self.scene))
        card, run_dir = scorecard.build(ws, rubric=rubric_for(ws.root))
        self.assertEqual({(c["id"], c["target"]): c for c in card["cells"]}[key]["verdict"], "unknown")  # reviews never judge rubric v2 items
        self.assertTrue((run_dir / "scorecard.html").is_file())
        self.assertIn("Quality vs cost", (run_dir / "scorecard.md").read_text(encoding="utf-8"))


class BrokenCabinets(unittest.TestCase):
    def check(self, variant, modules, drop=None):
        box, scene = build(variant, drop)
        self.addCleanup(box.cleanup)
        return run_modules(scene, *modules)[1]

    def test_hinge_on_panel_centre(self):
        verdicts = self.check("hinge_at_center", ["mj"])
        self.assertEqual(pick(verdicts, "ART-03a", "K01/door_hinge")[0]["verdict"], "fail")
        self.assertEqual(pick(verdicts, "ART-06", "K01/door_hinge")[0]["verdict"], "fail")
        self.assertEqual(pick(verdicts, "ART-06", "K01/drawer_slide")[0]["verdict"], "pass")

    def test_cavity_variants_have_no_retired_checks(self):
        for variant in ("no_drawer_bottom", "blocked_cavity"):
            verdicts = self.check(variant, ["mj"])
            self.assertFalse({"COL-03", "COL-04", "ART-09"} & {v["id"] for v in verdicts})
            self.assertTrue(pick(verdicts, "COL-02"))
            self.assertTrue(pick(verdicts, "ART-06"))

    def test_library_pack_col02_is_not_judged_per_scene(self):
        box, scene = build()
        self.addCleanup(box.cleanup)
        sidecar = scene / "evidence/k01.json"
        data = json.loads(sidecar.read_text())
        for fmt, expected in (("glb", {"pass", "fail"}), ("mjcf", {"n/a"})):
            data["asset_source"] = {"library_id": "rev/cabinet", "format": fmt, "sha256": {}}
            sidecar.write_text(json.dumps(data))
            code, _, err = run_rec("edit", "-m", f"library {fmt}", "--scene", str(scene))
            self.assertEqual(code, 0, err)
            rows = pick(run_modules(scene, "mj")[1], "COL-02")
            self.assertLessEqual({v["verdict"] for v in rows}, expected, rows)
        self.assertEqual([(v["target"], v["verdict"]) for v in rows], [("K01", "n/a")])

    def test_missing_provenance(self):
        verdicts = self.check("good", ["static"], drop="door_panel.size")
        v = pick(verdicts, "GEN-02")[0]
        self.assertEqual(v["verdict"], "fail")
        self.assertIn("door_panel.size", v["measure"]["missing"])

    def test_null_threshold_gives_unknown(self):
        import copy
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.checks.run import checker_module
        box, scene = build("good")
        self.addCleanup(box.cleanup)
        rubric = rubric_for(scene)
        th = copy.deepcopy(rubric.thresholds())
        th["ART-04"]["angle_max_deg"] = None
        rubric.thresholds = lambda: th  # the caller's rubric decides the thresholds
        verdicts = checker_module("mj").run(Context(str(scene), rubric))[1]
        v = pick(verdicts, "ART-04", "K01/drawer_slide")[0]
        self.assertEqual(v["verdict"], "unknown")
        self.assertIn("ART-04.angle_max_deg", v["reason"])


class ScorecardRules(unittest.TestCase):
    def setUp(self):
        self.box, self.scene = build("good")
        self.addCleanup(self.box.cleanup)

    def test_missing_verdicts_are_unknown(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        card, _ = scorecard.build(Workspace(self.scene), rubric=rubric_for(self.scene))
        auto = [c for c in card["cells"] if c["verdict"] != "n/a"]
        self.assertTrue(auto)
        self.assertTrue(all(c["verdict"] == "unknown" for c in auto))

    def test_stale_review_is_void(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        run_rec("review", "--id", "PHY-05", "--target", "K01", "--verdict", "pass", "--by", "user", "--scene", str(self.scene))
        (self.scene / "evidence" / "note.json").write_text("{}")
        run_rec("edit", "-m", "new revision", "--scene", str(self.scene))
        card, _ = scorecard.build(Workspace(self.scene), rubric=rubric_for(self.scene))
        self.assertEqual({(c["id"], c["target"]): c for c in card["cells"]}[("PHY-05", "K01")]["verdict"], "unknown")
        self.assertEqual(card["void_reviews"][0]["why"], "reviews do not judge rubric v2 items")

    def test_scorecard_needs_the_callers_rubric(self):
        from ars.agent_workflows_verified.scene_tools import scorecard
        from ars.agent_workflows_verified.checks.common import Context
        from ars.agent_workflows_verified.scene_tools.workspace import ReconError, Workspace, dump_json
        with self.assertRaises(ReconError):
            scorecard.build(Workspace(self.scene), "all")
        with self.assertRaises(ReconError):
            Context(str(self.scene), None)
        ws = Workspace(self.scene)
        dump_json(ws.meta_dir / "workspace.json", {**ws.config, "rubric": {"version": "0.4", "fingerprint": "0" * 64}})
        card, _ = scorecard.build(Workspace(self.scene), "all", rubric_for(self.scene))
        self.assertNotIn("rubric_version", card)




class TaskCollisions(unittest.TestCase):
    def test_goal_and_robot_contacts_require_collision_geometry(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from ars.agent_workflows_verified.checks.static import task_collisions
        with TemporaryDirectory() as directory:
            model = Path(directory) / "object.xml"
            model.write_text('<mujoco><worldbody><body><geom type="sphere" size=".1" contype="0" conaffinity="0"/></body></worldbody></mujoco>')
            ctx = SimpleNamespace(objects=[SimpleNamespace(name=n, entry=model) for n in ("goal", "touched", "decor")])
            with patch("ars.agent_workflows_verified.checks.scope.goals", return_value=([{"kind": "body_axis", "subject": "goal/link"}], [])), \
                 patch("ars.agent_workflows_verified.checks.final.trial_states", return_value=[{"run_health": {"robot_touched": ["touched"]}}]):
                self.assertEqual({v["target"] for v in task_collisions(ctx) if v["verdict"] == "fail" and seal_warnings("video-task", [v])},
                                 {"goal", "touched"})


class RunHealth(unittest.TestCase):
    def test_nonfinite_trial_health_fails_and_degraded_is_reported(self):
        import sys
        import tempfile
        from types import SimpleNamespace
        from ars.base.sim.health import Thresholds
        from ars.base.records.samples import write_samples
        from hashlib import sha256
        from ars.agent_workflows_verified.checks.final import HEALTH_KEYS, _run_health
        temporary = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / 'inputs').mkdir()
        rubric_key = {v: k for k, v in HEALTH_KEYS.items()}  # the grader's defaults under their PHY-09 names
        thresholds = {rubric_key.get(k, k): v for k, v in Thresholds().as_dict().items()}
        thresholds['peak_penetration_report_m'] = .015
        ctx = SimpleNamespace(run_dir=root, thresholds={'PHY-09': thresholds},
            th=lambda item, key: thresholds[key], ws=SimpleNamespace(root=root,
            ars_command=lambda: ([sys.executable, '-B', '-m', 'ars'], os.environ.copy())))
        for signal, expected in (({}, 'OK'), ({'max_contact_depth': .002}, 'DEGRADED'),
                                 ({'nonfinite': 1}, 'INVALID'), (None, 'missing')):
            states = [] if signal is None else [dict(run_health=dict(step=200, time_s=2., **signal))]
            samples = root / 'samples.npz'
            write_samples(samples, states)
            ref = dict(path='samples.npz', sha256=sha256(samples.read_bytes()).hexdigest())
            (root / 'inputs/task.json').write_text(json.dumps(dict(driver_trial=dict(samples=ref))))
            verdict = _run_health(ctx)[0]
            # rubric v2: only a non-finite state fails PHY-09; a DEGRADED grade is reported (the framework's bar)
            self.assertEqual(verdict['verdict'], {'OK': 'pass', 'DEGRADED': 'pass', 'INVALID': 'fail'}.get(expected, 'unknown'), verdict)
            if expected != 'missing':
                self.assertEqual(bool(seal_warnings('video-task', [verdict])), expected == 'INVALID')
            if expected == 'DEGRADED':
                self.assertIn('DEGRADED', verdict['report'])
                self.assertIn('first', verdict['report'])
            if expected == 'INVALID':
                self.assertIn('INVALID', verdict['reason'])
                self.assertIn('first', verdict['reason'])
            if expected == 'missing':
                self.assertEqual(verdict['reason'], 'trial states carry no run_health rows')


class StaticCheckDeduplication(unittest.TestCase):
    def test_static_run_deduplicates_geometry_and_git_calls(self):
        from ars.agent_workflows_verified.checks import common, static
        from ars.agent_workflows_verified.scene_tools import lib
        from ars.agent_workflows_verified.scene_tools.rendering import geometry as geo_mod

        box, scene = build()
        self.addCleanup(box.cleanup)
        # Add a second object and valid look files so both check_looks and check_look_coverage load geometry.
        data = json.loads((scene / "scene.json").read_text(encoding="utf-8"))
        k1 = data["objects"][0]
        k1_pack_dir = (scene / k1["pack"]).parent
        k1_manifest = json.loads((scene / k1["pack"]).read_text(encoding="utf-8"))
        k1_model_dir = Path(k1_manifest["entry"]).parts[0]
        shutil.copytree(scene / k1_model_dir, scene / "k02_model")
        shutil.copytree(k1_pack_dir, scene / "packs/k02")
        manifest = {**k1_manifest, "id": "K02", "entry": f"k02_model/{Path(k1_manifest['entry']).name}"}
        (scene / "packs/k02/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        side_path = next((scene / "evidence").glob("*.json"))
        side = json.loads(side_path.read_text(encoding="utf-8"))
        side["object"] = "K02"
        (scene / "evidence/k02.json").write_text(json.dumps(side), encoding="utf-8")
        data["objects"].append({**k1, "name": "K02", "pack": "packs/k02/manifest.json", "position": [2.0, 0.0, 0.0]})
        (scene / "scene.json").write_text(json.dumps(data), encoding="utf-8")
        lib.refresh_scene_hashes(scene / "scene.json")
        look_dir = scene / "evidence/look"
        look_dir.mkdir(parents=True, exist_ok=True)
        for name in ("K01", "K02"):
            look = {
                "schema": "scene-recon.look.v2",
                "object": name,
                "materials": {"wood": {"source": "test", "base_color": [0.5, 0.4, 0.3], "roughness": 0.6}},
                "assign": [{"geoms": "*", "material": "wood"}],
            }
            (look_dir / f"{name}.json").write_text(json.dumps(look), encoding="utf-8")
        code, _, err = run_rec("edit", "-m", "second object and looks", "--scene", str(scene))
        self.assertEqual(code, 0, err)

        ctx = common.Context(scene, rubric_for(scene))
        ctx.modules = ["static"]
        ctx.phase = "all"
        ctx.pre_trial = None

        geo_calls, git_cmds = [], []
        real_load = geo_mod.load
        real_git = static.git

        def spy_load(*a, **kw):
            geo_calls.append(1)
            return real_load(*a, **kw)

        def spy_git(root, *args, **kw):
            git_cmds.append(args[0] if args else "")
            return real_git(root, *args, **kw)

        with patch.object(geo_mod, "load", side_effect=spy_load), patch.object(static, "git", side_effect=spy_git):
            _, verdicts = static.run(ctx)

        self.assertEqual(len(geo_calls), 1)
        self.assertEqual(git_cmds.count("rev-parse"), 1)
        self.assertEqual(git_cmds.count("ls-files"), 1)
        self.assertEqual(git_cmds.count("log"), 1)
        self.assertEqual(git_cmds.count("rev-list"), 0)
        self.assertEqual({v["target"]: v["verdict"] for v in pick(verdicts, "VIS-04")}, {"K01": "pass", "K02": "pass"})
        self.assertEqual({v["target"]: v["verdict"] for v in pick(verdicts, "ARS-04")}, {"K01": "pass", "K02": "pass"})

    def test_frm03_git_log_raw_matches_rev_list_across_renames_empty_and_merge(self):
        from ars.agent_workflows_verified.checks import common, static
        from ars.agent_workflows_verified.scene_tools.workspace import AUTHOR, ReconError, git

        box, scene = build()
        self.addCleanup(box.cleanup)
        sc_data = json.loads((scene / "scene.json").read_text(encoding="utf-8"))
        orig_pack = sc_data["objects"][0]["pack"]
        (scene / "alt").mkdir()
        shutil.copyfile(scene / orig_pack, scene / "alt/old_pack.json")
        old_man = json.loads((scene / "alt/old_pack.json").read_text(encoding="utf-8"))
        old_man["id"] = "K01_legacy"
        (scene / "alt/old_pack.json").write_text(json.dumps(old_man), encoding="utf-8")
        sc_data["objects"][0]["pack"] = "alt/old_pack.json"
        (scene / "scene.json").write_text(json.dumps(sc_data), encoding="utf-8")
        git(scene, "add", "-A")
        git(scene, *AUTHOR, "commit", "-q", "-m", "legacy pack outside packs/")
        git(scene, *AUTHOR, "commit", "-q", "--allow-empty", "-m", "empty commit")
        (scene / "note.txt").write_text("unrelated\n", encoding="utf-8")
        git(scene, "add", "-A")
        git(scene, *AUTHOR, "commit", "-q", "-m", "unrelated file")
        git(scene, "checkout", "-q", "-b", "side")
        (scene / "side.txt").write_text("branch\n", encoding="utf-8")
        git(scene, "add", "-A")
        git(scene, *AUTHOR, "commit", "-q", "-m", "side branch")
        git(scene, "checkout", "-q", "-")
        git(scene, *AUTHOR, "merge", "-q", "--no-ff", "side", "-m", "merge side")
        sc_data["objects"][0]["pack"] = orig_pack
        (scene / "scene.json").write_text(json.dumps(sc_data), encoding="utf-8")
        git(scene, "add", "-A")
        git(scene, *AUTHOR, "commit", "-q", "-m", "restore current pack")

        ctx = common.Context(scene, rubric_for(scene))
        verdicts = static.check_revision(ctx, ctx.ws.events())
        got = pick(verdicts, "FRM-03", "K01")[0]

        current = {o.name: o.manifest["id"] for o in ctx.objects}
        expected = []
        for commit in git(scene, "rev-list", "HEAD", "--").splitlines()[1:]:
            try:
                old_scene = json.loads(git(scene, "show", f"{commit}:scene.json"))
            except (ReconError, ValueError):
                continue
            for item in old_scene.get("objects", []):
                if item["name"] == "K01":
                    try:
                        old_pack = json.loads(git(scene, "show", f"{commit}:{Path(item['pack']).as_posix()}"))
                    except (ReconError, ValueError):
                        continue
                    if old_pack.get("id") != current["K01"]:
                        expected.append(f"K01 referred to pack {old_pack.get('id')} in {commit[:12]}")

        self.assertEqual(got["verdict"], "fail")
        self.assertEqual(len(expected), 5)  # legacy + empty + unrelated + side + merge
        self.assertEqual(got["measure"], expected)


class AppearanceInputs(unittest.TestCase):
    def test_vis05_invalid_look_file_is_a_scene_failure_not_a_checker_error(self):
        """T31: a look file with a material no geom uses made VIS-05 a checker error (framework) instead of a scene
        problem the agent can fix."""
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks import ars as ars_checks
        from ars.agent_workflows_verified.scene_tools.workspace import Workspace
        box, scene = build()
        self.addCleanup(box.cleanup)
        name = json.loads((scene / "scene.json").read_text(encoding="utf-8"))["objects"][0]["name"]
        (scene / "evidence/look").mkdir(parents=True, exist_ok=True)
        (scene / f"evidence/look/{name}.json").write_text(json.dumps({
            "schema": "scene-recon.look.v2", "object": name, "assign": [{"geoms": "*", "material": "wood"}],
            "materials": {m: {"source": "frame 1", "base_color": [0.4, 0.3, 0.2]} for m in ("wood", "Bag")}}), encoding="utf-8")
        out = scene.parent / "vis05"
        out.mkdir()
        rows = ars_checks._appearance(SimpleNamespace(ws=Workspace.find(scene)), out, {"runs": {}})
        self.assertEqual([(r["id"], r["verdict"]) for r in rows], [("VIS-05", "fail")])
        self.assertIn("materials not assigned to any geoms: ['Bag']", rows[0]["reason"])
        self.assertNotIn("checker error", rows[0]["reason"])

    def test_invalid_scene_inputs_fail_and_checker_bugs_stay_unknown(self):
        import tempfile
        from types import SimpleNamespace
        from ars.agent_workflows_verified.checks import ars as ars_checks, coverage
        from ars.agent_workflows_verified.checks.common import guarded
        root = Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP")))
        self.addCleanup(shutil.rmtree, root, True)
        (root / "cameras.json").write_text('{"frames": {"frame_id": 1}}', encoding="utf-8")
        from ars.agent_workflows_verified.scene_tools import lib
        ctx = SimpleNamespace(ws=SimpleNamespace(root=root, cameras_path=lambda: root / "cameras.json",
                                                 source_frames=lambda: lib.load_cameras(root / "cameras.json")),
                              th=lambda item, key: {"uncovered_max_frac": 0.1, "stride_px": 8}[key])
        [row] = coverage.check(ctx)
        self.assertEqual(row["verdict"], "fail")
        self.assertIn("camera file", row["reason"])
        (root / "evidence").mkdir()
        (root / "evidence" / "cloth.json").write_text("[]", encoding="utf-8")
        ctx = SimpleNamespace(ws=ctx.ws, scene={"softs": [{"name": "cloth", "young": 1e5}]},
                              th=lambda item, key: {"cotton": [1e4, 1e6]})
        [row] = ars_checks._soft_material(ctx)
        self.assertEqual((row["id"], row["verdict"]), ("EFF-10", "fail"))
        self.assertIn("evidence/cloth.json is invalid", row["reason"])

        def bug():
            raise RuntimeError("internal: no ARS rule reproduces the material")
        [row] = guarded("VIS-05", "scene", "model", bug)
        self.assertEqual(row["verdict"], "unknown")
        self.assertTrue(row["reason"].startswith("checker error: RuntimeError"))


@unittest.skipUnless(os.name == "nt", "the job object is Windows-only")
class ChildrenEndWithCli(unittest.TestCase):
    def test_grandchild_dies_with_bound_parent(self):
        import subprocess
        import sys
        import tempfile
        import time
        folder = Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP")))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        marker = folder / "alive"
        grandchild = f"import time; time.sleep(3); open({str(marker)!r}, 'w').close()"
        child = ("import subprocess, sys, time\nfrom ars.base.process.job import bind_children\n"
                 f"print(bind_children(), flush=True)\nsubprocess.Popen([sys.executable, '-c', {grandchild!r}])\ntime.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True)
        self.assertEqual(proc.stdout.readline().strip(), "True")
        time.sleep(1)
        proc.kill()
        proc.wait()
        proc.stdout.close()
        time.sleep(4)
        self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()


class CanonicalVideoCameras(unittest.TestCase):
    def test_vis07_and_overlay_read_canonical_cameras_by_frame_id(self):
        """Review of 13d1e59e0: recovered video cameras are stored canonical (frame_id rows, no file); VIS-07 and the
        overlay resolve each frame through evidence/video.json frames and the .recon/video index, not a file path."""
        import hashlib
        from ars.agent_workflows_verified.checks import coverage, overlay
        from ars.agent_workflows_verified.checks.common import Context
        box, scene = build()
        self.addCleanup(box.cleanup)
        inputs = json.loads((box.inputs / "cameras.json").read_text(encoding="utf-8"))
        video_dir = scene / ".recon" / "video"
        video_dir.mkdir(parents=True, exist_ok=True)
        rows, index = [], []
        for t, row in enumerate(inputs["frames"]):
            data = (box.inputs / row["file"]).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            (video_dir / f"{sha}.png").write_bytes(data)
            index.append({"frame": row["frame_id"], "sha256": sha, "file": f"{sha}.png"})
            rows.append({"frame": row["frame_id"], "sha256": sha, "t_s": float(t)})
        (video_dir / "index.json").write_text(json.dumps({"schema": "scene-recon.video.v1", "frames": index}), encoding="utf-8")
        canonical = {"frames": [{k: r[k] for k in ("frame_id", "width", "height", "intrinsic_matrix", "camera_to_world_opencv")}
                                for r in inputs["frames"]]}
        cams = scene / "evidence" / "cameras.json"
        cams.parent.mkdir(parents=True, exist_ok=True)
        cams.write_text(json.dumps(canonical), encoding="utf-8")
        (scene / "evidence" / "video.json").write_text(json.dumps({
            "frames": rows, "indexes": [{"path": ".recon/video/index.json"}],
            "cameras": {"path": "evidence/cameras.json", "sha256": hashlib.sha256(cams.read_bytes()).hexdigest()}}),
            encoding="utf-8")
        code, _, err = run_rec("edit", "-m", "recovered video cameras", "--scene", str(scene))
        self.assertEqual(code, 0, err)
        ctx = Context(str(scene), rubric_for(scene))
        ctx.ws.config["inputs"]["cameras"] = None
        self.assertEqual(ctx.ws.cameras_path(), cams)
        frames_ = ctx.ws.source_frames()
        self.assertEqual(sorted(frames_), [10, 20])
        self.assertTrue(all(Path(f.file).parent == video_dir for f in frames_.values()))
        rows07 = coverage.check(ctx)
        self.assertEqual(sorted(r["target"] for r in rows07), ["scene/10", "scene/20"])
        self.assertTrue(all(r["verdict"] in ("pass", "fail") for r in rows07), rows07)
        overlay.run(ctx)
        views = json.loads((ctx.run_dir / "overlays" / "index.json").read_text(encoding="utf-8"))["views"]
        self.assertGreaterEqual(len(views), 1)
        self.assertTrue(all((ctx.run_dir / "overlays" / v["photo"]).is_file() for v in views))
