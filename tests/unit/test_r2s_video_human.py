"""video-human profile: explicit routing, profile wiring and the HUM-01..05 checker."""
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified import profiles
from ars.agent_workflows_verified.checks import MODULE_ITEMS, pre_trial
from ars.agent_workflows_verified.flows.human2sim.checks import human
from r2s_support import seal_session

HUM = {"HUM-01", "HUM-02", "HUM-03", "HUM-04", "HUM-05"}
INV = {"INV-01", "INV-04"}  # rubric v2: the inventory items, read before a trial (human2sim only)


def inputs(root, first=""):
    (root / "videos").mkdir(parents=True)
    (root / "videos/ego.mp4").write_bytes(b"\0")
    text = (first + "\n" if first else "") + "Stack the cups.\nRobots: 1 AgileX PiPER X.\n"
    (root / "task.md").write_text(text, encoding="utf-8")
    return text


class Routing(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_only_an_explicit_line_selects_video_human(self):
        text = inputs(self.tmp / "a")
        self.assertEqual(profiles.route(self.tmp / "a", text), ({"video-task"}, None))
        text = inputs(self.tmp / "b", "profile: video-human")
        self.assertEqual(profiles.route(self.tmp / "b", text), ({"video-human"}, "video-human"))
        self.assertNotIn("video-human", profiles.PRIORITY)

    def test_profile_wiring(self):
        task, hum = profiles.load("video-task"), profiles.load("video-human")
        skip = {"id", "workflow", "pre_trial"}
        self.assertEqual({k: v for k, v in hum.items() if k not in skip}, {k: v for k, v in task.items() if k not in skip})
        self.assertEqual(set(hum["pre_trial"]), set(task["pre_trial"]) | HUM | INV)
        self.assertEqual(set(pre_trial("video-human")) - set(pre_trial("video-task")), HUM | INV)
        self.assertLessEqual(HUM, MODULE_ITEMS["video"])
        self.assertEqual((hum["workflow"], task["workflow"]), ("human2sim", "real2sim"))

    def test_hum_items_are_na_for_other_profiles(self):
        for name in profiles.IDS:
            na = seal_session(name).for_checks().not_applicable()
            self.assertEqual(HUM & set(na), set() if name == "video-human" else HUM, name)
        self.assertEqual(seal_session("video-human").for_checks().not_applicable().keys() & {"ROB-05", "TSK-06", "FRM-01", "GEO-03"},
                         {"ROB-05", "TSK-06", "FRM-01", "GEO-03"})


THRESHOLDS = Rubric().thresholds
GOOD = {
    "frames": [{"frame": 0, "sha256": "a", "t_s": 0.0}, {"frame": 740, "sha256": "b", "t_s": 12.4}],
    "embodiment": {
        "human": {"excluded": True, "cue": "hands and body are the camera wearer"},
        "mapping": [{"hand": "right", "robot": "robot_1", "steps": ["open"], "frames": [0], "level": "inferred", "cue": "right hand pulls"}],
        "bases": [{"robot": "robot_1", "position": [0.5, 0, 0], "quaternion": [0, 0, 0, 1], "support": "floor",
                   "frames": [0], "level": "inferred", "cue": "in front of the counter"}],
        "outcome": [{"object": "drawer", "joint": "slide", "value": 0.0, "unit": "m", "frames": [740],
                     "level": "inferred", "cue": "closed in the last frame"}],
        "cameras": [{"id": "head", "from_frame": 0}],
    },
}


class Checker(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def ctx(self, profile="video-human", objects=("drawer",), robot_position=(0.5, 0, 0), rig=True, inventory=None):
        # HUM-01 reads evidence/inventory.json: by default every scene object is an inventory object
        (self.tmp / "evidence").mkdir(exist_ok=True)
        rows = [{"id": n, "role": "touched", "physics": ["rigid"]} for n in (objects if inventory is None else inventory)]
        (self.tmp / "evidence/inventory.json").write_text(json.dumps({"schema": "ars.h2s-inventory.v1", "objects": rows}),
                                                          encoding="utf-8")
        scene = {"robots": [{"name": "robot_1", "position": list(robot_position), "quaternion": [0, 0, 0, 1]}]}
        if rig:
            scene["camera_rig"] = {"schema": "ars.camera-rig.v1", "cameras": [{"id": "head", "mount": {"kind": "world"}}]}
        return SimpleNamespace(scene=scene, objects=[SimpleNamespace(name=n) for n in objects],
                               ws=SimpleNamespace(profile=profile, root=self.tmp, config={"inputs": {"root": str(self.tmp)}}),
                               th=lambda item, key: THRESHOLDS[item][key])

    def verdicts(self, ctx, data, goal=None, joint=None):
        from ars.agent_workflows_verified.checks.model import SLIDE
        goal = goal or {"kind": "object_joint", "subject": "drawer/slide", "lower": -0.01, "upper": 0.01}
        joints = [joint or {"name": "slide", "type": SLIDE, "range": (0.0, 0.4)}]
        index = {(row["frame"], row["sha256"]): row for row in data["frames"]}
        with mock.patch("ars.agent_workflows_verified.checks.scope.goals", return_value=([goal], [])), \
                mock.patch("ars.agent_workflows_verified.checks.video.frame_index", return_value=index), \
                mock.patch("ars.agent_workflows_verified.checks.model.ObjectModel",
                           return_value=SimpleNamespace(joints=joints)):
            return {v["id"]: v for v in human.check(ctx, lambda: data)}

    def test_good_evidence_passes(self):
        rows = self.verdicts(self.ctx(), GOOD)
        self.assertEqual({k: v["verdict"] for k, v in rows.items()}, dict.fromkeys(HUM, "pass"))

    def test_other_profiles_are_na(self):
        self.assertEqual({v["verdict"] for v in human.check(self.ctx("video-task"), lambda: GOOD)}, {"n/a"})

    def test_missing_evidence_is_unknown(self):
        rows = self.verdicts(self.ctx(), {"frames": GOOD["frames"]})
        self.assertEqual({v["verdict"] for v in rows.values()}, {"unknown"})

    def test_failures(self):
        bad = copy.deepcopy(GOOD)
        rows = self.verdicts(self.ctx(objects=("drawer", "left_hand"), inventory=("drawer",)), bad)
        self.assertEqual(rows["HUM-01"]["verdict"], "fail")  # left_hand is no inventory object (no name rule)
        self.assertEqual(self.verdicts(self.ctx(objects=("drawer", "left_hand")), bad)["HUM-01"]["verdict"], "pass")
        rows = self.verdicts(self.ctx(robot_position=(0.6, 0, 0)), bad)
        self.assertEqual(rows["HUM-03"]["verdict"], "fail")
        rows = self.verdicts(self.ctx(rig=False), bad)
        self.assertEqual(rows["HUM-05"]["verdict"], "fail")
        bad["embodiment"]["mapping"][0]["robot"] = "robot_9"
        bad["embodiment"]["outcome"][0]["frames"] = [0]
        rows = self.verdicts(self.ctx(), bad)
        self.assertEqual(rows["HUM-02"]["verdict"], "fail")
        self.assertEqual(rows["HUM-04"]["verdict"], "fail")  # no outcome frame in the last second

    def test_reference_frames_need_no_outcome_row(self):
        on_table = {"kind": "relative_pose", "subject": "drawer", "frame": "table"}
        rows = self.verdicts(self.ctx(objects=("drawer", "table")), GOOD, goal={"kind": "all", "of": [on_table]})
        self.assertEqual(rows["HUM-04"]["verdict"], "pass")
        self.assertEqual(rows["HUM-04"]["measure"]["goal_objects"], ["drawer"])

    def test_joint_goal_width_measurements(self):
        wide = {"kind": "object_joint", "subject": "drawer/slide", "lower": 0.0, "upper": 0.1}  # half 0.05 > 10% of 0.4
        row = self.verdicts(self.ctx(), GOOD, goal=wide)["HUM-04"]
        self.assertEqual(row["verdict"], "pass")
        self.assertEqual(row["measure"]["joint_widths"][0]["half_m"], .05)
        from ars.agent_workflows_verified.checks.model import HINGE
        hinge = {"name": "slide", "type": HINGE, "range": (0.0, 1.6)}
        ok = {"kind": "object_joint", "subject": "drawer/slide", "lower": 0.0, "upper": 0.3}  # half 8.6 deg
        self.assertEqual(self.verdicts(self.ctx(), GOOD, goal=ok, joint=hinge)["HUM-04"]["verdict"], "pass")
        wide = {"kind": "object_joint", "subject": "drawer/slide", "lower": 0.0, "upper": 0.4}  # half 11.5 deg
        row = self.verdicts(self.ctx(), GOOD, goal=wide, joint=hinge)["HUM-04"]
        self.assertEqual(row["verdict"], "pass")
        self.assertAlmostEqual(row["measure"]["joint_widths"][0]["half_deg"], 11.45916, places=4)


if __name__ == "__main__":
    unittest.main()
