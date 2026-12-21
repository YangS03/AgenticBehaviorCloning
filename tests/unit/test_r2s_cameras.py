"""ROB-06 wrist cameras and CAM-03 usable designated images (checks/cameras.py)."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ars.agent_workflows_verified.rubric.loader import Rubric
from ars.agent_workflows_verified.checks import cameras, task
from ars.app.runtime.media.camera_probe import image_measures

TH = Rubric().thresholds
CAM = {key: TH["CAM-03"][key] for key in ("luma_mean_min", "luma_std_min", "near_m", "near_fraction_max")}
GRIPPER = TH["ROB-06"]["gripper_fraction_max"]
SCENE = {"robots": [{"name": "robot_1"}]}


def camera(id, mount="robot_site", **measures):
    row = dict(id=id, mount=mount, instance="robot_1" if mount == "robot_site" else "", site="tcp" if mount == "robot_site" else "",
               image=f"cameras/{id}.png", luma_mean=0.25, luma_std=0.15, near_fraction=0.0, hit_fraction=1.0)
    return dict(row, **measures)


def measured(cams, arm_cameras):
    return dict(unsupported=None, cameras=cams,
                arms=[dict(instance="robot_1", tcp="default", site="tcp", has_camera=False, cameras=arm_cameras)])


def wrist(fraction, inside=True):
    return dict(camera="wrist", tcp_depth_m=0.15, tcp_pixel=[320.0, 300.0] if inside else [-50.0, 300.0],
                tcp_in_view=inside, closer_fraction=fraction)


def verdicts(rows, item):
    return [(v["target"], v["verdict"]) for v in rows if v["id"] == item]


class ImageMeasures(unittest.TestCase):
    def test_black_and_blocked_images(self):
        depth = np.full((4, 4), 0.5)
        black = image_measures(np.zeros((4, 4, 3), np.uint8), depth, 0.02)
        self.assertEqual((black["luma_mean"], black["luma_std"]), (0.0, 0.0))
        lit = np.zeros((4, 4, 3), np.uint8)
        lit[:, 2:] = 255
        blocked = depth.copy()
        blocked[:3] = 0.01  # 12 of 16 pixels touch the lens
        blocked[3, 0] = 0.0  # a miss is neither near nor hit
        out = image_measures(lit, blocked, 0.02, closer_than=0.3)
        self.assertAlmostEqual(out["luma_mean"], 0.5)
        self.assertEqual((out["near_fraction"], out["hit_fraction"], out["closer_fraction"]), (0.75, 15 / 16, 0.75))

    def test_mount_occlusion_with_clear_near_plane(self):
        views = [camera("clear", mount="sensor", mount_fraction=.01),
                 camera("housing", mount="sensor", mount_fraction=.37634)]
        self.assertEqual(verdicts(cameras.image_verdicts(measured(views, []), CAM), "CAM-03"),
                         [("camera/clear","pass"), ("camera/housing","fail")])

    def test_image_verdicts(self):
        rows = cameras.image_verdicts(measured([camera("ok"), camera("dark", luma_mean=0.0, luma_std=0.0),
                                                camera("flat", luma_std=0.001), camera("lens", near_fraction=0.59)], []), CAM)
        self.assertEqual(verdicts(rows, "CAM-03"), [("camera/ok", "pass"), ("camera/dark", "fail"),
                                                    ("camera/flat", "fail"), ("camera/lens", "fail")])
        self.assertIn("black", rows[1]["reason"])
        self.assertIn("featureless", rows[2]["reason"])
        self.assertIn("blocked", rows[3]["reason"])
        self.assertEqual(rows[0]["evidence"], "cameras/ok.png")


class WristCameras(unittest.TestCase):
    def test_wrist_camera_present(self):  # DROID PANDA-01 accept scene: 19% of its wrist image nearer than the TCP
        rows = cameras.wrist_verdicts(SCENE, measured([camera("wrist")], [wrist(0.186)]), GRIPPER)
        self.assertEqual(verdicts(rows, "ROB-06"), [("scene/robot_1", "pass")])

    def test_world_cameras_only_fail(self):
        rows = cameras.wrist_verdicts(SCENE, measured([camera("front", mount="world")], []), GRIPPER)
        self.assertEqual(verdicts(rows, "ROB-06"), [("scene/robot_1", "fail")])
        self.assertIn("no designated camera on a body rigid with the TCP body of site tcp", rows[0]["reason"])

    def test_old_lens_between_the_fingers_fails(self):
        old = measured([camera("wrist", luma_mean=0.124, luma_std=0.135, near_fraction=0.589, hit_fraction=0.959)], [wrist(0.611)])
        self.assertEqual(verdicts(cameras.wrist_verdicts(SCENE, old, GRIPPER), "ROB-06"), [("scene/robot_1", "fail")])
        self.assertEqual(verdicts(cameras.image_verdicts(old, CAM), "CAM-03"), [("camera/wrist", "fail")])
        outside = cameras.wrist_verdicts(SCENE, measured([camera("wrist")], [wrist(0.0, inside=False)]), GRIPPER)
        self.assertEqual((outside[0]["verdict"], outside[0]["reason"]), ("fail", "wrist: TCP outside the image"))

    def test_rig_missing_or_unrenderable(self):
        none = dict(unsupported=cameras.NO_RIG, cameras=[], arms=[])
        self.assertEqual(verdicts(cameras.wrist_verdicts(SCENE, none, GRIPPER), "ROB-06"), [("scene/robot_1", "fail")])
        self.assertEqual(verdicts(cameras.image_verdicts(none, CAM), "CAM-03"), [("scene", "n/a")])
        soft = dict(none, unsupported="PARTICLES_UNSUPPORTED")
        self.assertEqual(verdicts(cameras.wrist_verdicts(SCENE, soft, GRIPPER), "ROB-06"), [("scene/robot_1", "n/a")])
        self.assertEqual(verdicts(cameras.wrist_verdicts({"robots": []}, none, GRIPPER), "ROB-06"), [("scene", "n/a")])

    def test_task_module_reports_both_items(self):
        old = measured([camera("wrist", near_fraction=0.589)], [wrist(0.611)])
        ctx = SimpleNamespace(scene=SCENE, run_dir=Path("out"),
                              th=lambda item, key: TH[item][key], ws=SimpleNamespace(env=lambda: {}))
        with patch.object(task, "evidence", return_value={}), patch.object(task, "robot_check", return_value=[]), \
             patch.object(task, "feasibility_check", return_value=[]), patch.object(task, "task_preconditions", return_value=[]), \
             patch.object(cameras, "probe", return_value=old) as probe, patch.object(task, "write_module", return_value="out") as write:
            _, rows = task.run(ctx, phase="pre-trial")
            probe.assert_called_once_with(ctx, CAM["near_m"])
            self.assertEqual(write.call_args.args[3]["cameras"], old)
        self.assertEqual(verdicts(rows, "ROB-06") + verdicts(rows, "CAM-03"), [("scene/robot_1", "fail"), ("camera/wrist", "fail")])

    def test_rubric_items(self):
        items = Rubric().by_id
        self.assertEqual((items["ROB-06"]["level"], items["CAM-03"]["level"]), ("hint", "hint"))
        from ars.agent_workflows_verified.checks import MODULE_ITEMS, pre_trial
        self.assertLessEqual({"ROB-06", "CAM-03"}, MODULE_ITEMS["task"])
        for profile in ("video-task", "video-replay", "scan-task"):
            self.assertLessEqual({"ROB-06", "CAM-03"}, pre_trial(profile))


if __name__ == "__main__":
    unittest.main()
