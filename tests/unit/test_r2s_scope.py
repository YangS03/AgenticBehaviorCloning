"""Per-object items cover task-relevant objects only; seal items are visible before handoff."""
import json
import unittest

from r2s_support import Sandbox, rubric_for, run_modules, run_rec, seal_session
from ars.agent_workflows_verified.scene_tools import lib, scorecard
from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.checks import MODULE_ITEMS, TRIAL_EVIDENCE, pre_trial
from ars.agent_workflows_verified.checks import scope
from ars.agent_workflows_verified.scene_tools.workspace import Workspace

FRICTION = 'friction="0.5 0.005 0.0001"'
OBJECTS = {  # the Goal names can; table supports it; deco stands alone on the floor
    "can": ((0.0, 0.0, 0.25), f'<body name="can"><freejoint name="can_free"/>'
                              f'<geom name="can_geom" type="box" size="0.03 0.03 0.05" density="500" {FRICTION}/></body>'),
    "table": ((0.0, 0.0, 0.1), f'<body name="table"><geom name="table_top" type="box" size="0.3 0.3 0.1" density="600" {FRICTION}/></body>'),
    "deco": ((1.0, 0.0, 0.1), '<body name="deco"><geom name="deco_box" type="box" size="0.1 0.1 0.1" density="600"/></body>'),
}
REASON = "not task-relevant: not in Goals; not a support of can"


class GoalLabels(unittest.TestCase):
    """Every instance a Goal reads is task-relevant, whichever field names it."""

    def names(self, goal):
        from ars.base.contracts.scene.goal import Goal
        Goal.parse(goal)
        return {label.split("/", 1)[0] for label in scope.labels(goal)}

    def test_listed_subjects_and_their_frame(self):
        inside = {"kind": "bodies_in_region", "subject": ["cup_a/cup", "cup_b/cup"], "frame": "drawer/basket",
                  "position": [0, 0, 0], "region": {"box": [.2, .2, .1]}, "lower": 1., "upper": 1.}
        self.assertEqual(self.names(inside), {"cup_a", "cup_b", "drawer"})
        nested = {"kind": "all", "of": [{"kind": "hold_for", "seconds": 1., "of": [inside]},
                                        {"kind": "body_axis", "subject": "lid", "index": 2, "lower": 0.}]}
        self.assertEqual(self.names(nested), {"cup_a", "cup_b", "drawer", "lid"})

    def test_other_naming_fields(self):
        box = {"region": {"box": [.1, .1, .1]}, "position": [0, 0, 0]}
        for goal, expected in (
                ({"kind": "mixing_index", "subject": ["red"], "other": ["blue"], "additional": [["green"]],
                  "frame": "bowl", "lower": .5, **box}, {"red", "blue", "green", "bowl"}),
                ({"kind": "contact_force", "subject": "knife", "targets": ["board/top", "rack"], "lower": 1.}, {"knife", "board", "rack"}),
                ({"kind": "liquid_volume", "subject": "water", "container": "jug", "lower": .1}, {"water", "jug"}),
                ({"kind": "surface_clean", "surface": "plate", "threshold": .1}, {"plate"}),
                ({"kind": "button_sequence", "buttons": ["phone/one", "phone/two"], "expected": ["phone/one"],
                  "pressed": 1., "released": 0.}, {"phone"})):
            with self.subTest(kind=goal["kind"]):
                self.assertEqual(self.names(goal), expected)

    def test_other_readers_of_goal_subjects(self):
        from ars.agent_workflows_verified.checks.probes import goal_subjects
        from ars.agent_workflows_verified.flows.human2sim.checks import card
        goal = {"kind": "all", "of": [{"kind": "bodies_in_region", "subject": ["cup_a/cup", "cup_b/cup"], "frame": "drawer/basket"}]}
        self.assertEqual(goal_subjects(goal), {"cup_a/cup", "cup_b/cup"})
        self.assertEqual(card._subjects(goal), {"cup_a/cup", "cup_b/cup"})
        self.assertEqual(card._instances(goal), ["cup_a", "cup_b", "drawer"])


class TaskScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.box = Sandbox()
        task = cls.box.root / "task.json"
        task.write_text(json.dumps({"goal": {"kind": "hold_for", "seconds": 1.0, "of": [
            {"kind": "body_axis", "subject": "can/can", "index": 2, "lower": 0.2, "upper": 0.4}]}}))
        cls.box.env.write_text(json.dumps({**json.loads(cls.box.env.read_text()), "task": str(task)}))
        scene = cls.box.init("scene")
        data = json.loads((scene / "scene.json").read_text())
        data["bodies"], data["objects"] = [], []
        for name, (position, body) in OBJECTS.items():
            (scene / name).mkdir()
            (scene / name / f"{name}.xml").write_text(f'<mujoco model="{name}"><worldbody>{body}</worldbody></mujoco>\n')
            lib.write_pack(scene, name, f"{name}/{name}.xml")
            data["objects"].append({"name": name, "pack": f"packs/{name}/manifest.json", "pack_sha256": "0" * 64,
                                    "source_root": ".", "position": list(position), "quaternion": [0, 0, 0, 1]})
        (scene / "evidence").mkdir(exist_ok=True)
        for name in ("can", "table"):
            (scene / "evidence" / f"{name}.json").write_text(json.dumps({"object": name, "params": {}, "limitations": []}))
        (scene / "scene.json").write_bytes(json.dumps(data, indent=1).encode())
        lib.refresh_scene_hashes(scene / "scene.json")
        code, _, err = run_rec("edit", "-m", "scope scene", "--scene", str(scene))
        assert code == 0, err
        cls.scene = scene
        cls.ctx, cls.verdicts = run_modules(scene, "static", "mj")

    @classmethod
    def tearDownClass(cls):
        cls.box.cleanup()

    def test_decorative_object_is_na_with_reason(self):
        self.assertEqual(scope.of(self.ctx), {"relevant": {"can": "named in Goals", "table": "supports can"},
                                              "out": {"deco": REASON}})
        for item in ("PHY-05", "GEN-02", "GEN-03a"):
            rows = [v for v in self.verdicts if v["id"] == item]
            self.assertEqual({(v["verdict"], v["reason"]) for v in rows if v["target"].startswith("deco")}, {("n/a", REASON)})
            self.assertEqual({v["target"].split("/")[0] for v in rows if v["verdict"] != "n/a"}, {"can", "table"})
        for item in ("FRM-03", "COL-01", "COL-05", "ARS-04"):  # kept for every object
            self.assertTrue(any(v["target"].startswith("deco") and v["verdict"] != "n/a" for v in self.verdicts if v["id"] == item))
        self.assertEqual({v["target"] for v in self.verdicts if v["id"] == "PHY-03"}, {"can", "table"})
        card, _ = scorecard.build(Workspace(self.scene), rubric=rubric_for(self.scene))
        cells = {(c["id"], c["target"]): c for c in card["cells"]}
        for item in ("PHY-03", "PHY-05", "GEN-02", "ART-01"):
            self.assertEqual((cells[item, "deco"]["verdict"], cells[item, "deco"]["reason"]), ("n/a", REASON))
            self.assertNotEqual(cells[item, "can"]["reason"], REASON)  # ART-01: n/a on a can without openings, for its own reason
        self.assertNotEqual(cells["PHY-04", "deco"]["reason"], REASON)  # PHY-04 applies to all objects
        self.assertEqual(card["out_of_scope"], {"deco": REASON})


HIDDEN_AT_SEAL = frozenset({'ARS-04', 'COL-01', 'COL-05', 'FRM-03', 'GEN-01', 'GEN-06', 'PHY-06', 'PHY-10', 'VIS-05'})


class SealVisibility(unittest.TestCase):
    def test_seal_items_are_pre_trial_or_trial_evidence(self):
        everything = frozenset().union(*MODULE_ITEMS.values())
        items = {i["id"] for i in seal_session("video-task").rubric.items}
        self.assertLessEqual(everything, items)
        for name in profiles.IDS:
            with self.subTest(profile=name):
                profile = profiles.load(name)
                # Without a trial the agent runs --phase all before handoff; with one, pre_trial is what it sees.
                self.assertEqual(profile["pre_trial"] is None, profile["trial"] == "none")
                visible = (everything if profile["pre_trial"] is None else pre_trial(name)) | TRIAL_EVIDENCE
                # Items the rubric marks n/a for the profile's features are always n/a and never block.
                na = seal_session(name).for_checks().not_applicable()
                seal = frozenset().union(*(MODULE_ITEMS[m] for m in seal_session(name).seal_modules())) - set(na)
                self.assertLessEqual(seal - visible, HIDDEN_AT_SEAL)
                if profile["trial"] != "none":  # the agent sees every scoped per-object item before handoff
                    self.assertLessEqual({i for i in items if scope.scoped(i)}, pre_trial(name))


if __name__ == "__main__":
    unittest.main()
