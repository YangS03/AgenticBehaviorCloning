"""Unit and physics acceptance tests for examples/mechanics/dexhand-factory."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_assets  # noqa: E402
import run as factory_run  # noqa: E402
import station2  # noqa: E402
from ars.base.project.loading import load_project  # noqa: E402


def _has_cuda() -> bool:
    try:
        import warp as wp
        return wp.is_cuda_available()
    except Exception:
        return False


class TestDexhandFactoryBuild(unittest.TestCase):
    def test_offline_build_and_load_project(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ars_dexhand_ut_") as td:
            res = build_assets.build_scene(Path(td) / "scene", repo_root=REPO, offline=True)
            self.assertTrue(Path(res["scene"]).is_file())
            self.assertTrue(Path(res["scene_embroidery"]).is_file())
            cfg_main, _ = load_project(res["scene"])
            cfg_emb, _ = load_project(res["scene_embroidery"])
            self.assertEqual(len(cfg_main.model_robots), 8)
            self.assertEqual(len(cfg_emb.model_robots), 2)
            self.assertEqual(len(cfg_main.behavior.threads), 1)
            self.assertEqual(cfg_main.behavior.threads[0].id, "bottle_cap")
            self.assertIsNotNone(cfg_emb.cloth_uipc)


class TestDexhandFactoryPhysics(unittest.TestCase):
    def _assert_station2_metrics(self, s2: dict) -> None:
        self.assertTrue(s2["unscrewed"], s2)
        self.assertEqual(s2["engaged"], 0.0, s2)
        # The fingers turn the cap (its whole 1.25 turns); the wrist and the forearm stay still.
        self.assertGreaterEqual(s2["cap_rolled_by_fingers_deg"], 360.0, s2)
        self.assertLessEqual(s2["wrist_total_rotation_deg"], 5.0, s2)
        # The free bottle is held in the air by the left hand, which stays off the cap; the right stays off the bottle.
        self.assertGreaterEqual(s2["bottle_lift_mm"], 25.0, s2)
        self.assertLessEqual(s2["bottle_shift_while_gaiting_mm"], 6.0, s2)
        self.assertEqual(s2["left_hand_on_cap_mm"], {}, s2)
        self.assertEqual(s2["right_hand_on_bottle_mm"], {}, s2)
        # Bottle and cap end upright on the bench, apart from each other.
        self.assertLessEqual(max(s2["bottle_final_tilt_deg"], s2["cap_final_tilt_deg"]), 2.0, s2)
        self.assertGreaterEqual(s2["cap_to_bottle_mm"], 80.0, s2)

    def test_station2_finger_gait_opens_free_bottle(self) -> None:
        device = "cuda:0" if _has_cuda() else "cpu"
        with tempfile.TemporaryDirectory(prefix="ars_dexhand_s2_") as td:
            tmp = Path(td)
            cache = Path(os.environ.get("ARS_CACHE_ROOT", str(tmp / "cache")))
            res = station2.run_station2_standalone(
                tmp / "s2",
                device=device,
                cache_root=cache,
                media_dir=None,
                repo_root=REPO,
                offline=True,
            )
            self._assert_station2_metrics(res["station2"])

    def test_station1_and_station2_metrics(self) -> None:
        device = "cuda:0" if _has_cuda() else "cpu"
        with tempfile.TemporaryDirectory(prefix="ars_dexhand_phys_") as td:
            tmp = Path(td)
            cache = Path(os.environ.get("ARS_CACHE_ROOT", str(tmp / "cache")))
            built = build_assets.build_scene(tmp / "scene", repo_root=REPO, offline=True)
            res = factory_run.run_main_factory(
                built["scene"],
                device=device,
                use_cuda_graph=device.startswith("cuda"),
                cache_root=cache,
                repo_root=REPO,
            )
            # Station 1: all 3 pick-and-place bays (Allegro, Shadow Hand E, xArm7) place parts cleanly
            self.assertEqual(res["station1"]["placed"], 3, f"Station 1 placement failed: {res['station1']}")
            self._assert_station2_metrics(res["station2"])

    @unittest.skipUnless(_has_cuda(), "Station 4 cloth_uipc embroidery requires CUDA")
    def test_station4_embroidery_puncture(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ars_dexhand_emb_") as td:
            tmp = Path(td)
            cache = Path(os.environ.get("ARS_CACHE_ROOT", str(tmp / "cache")))
            res = factory_run.run_embroidery_station(
                tmp / "scene",
                device="cuda:0",
                cache_root=cache,
                repo_root=REPO,
            )
            self.assertGreaterEqual(res["holes"], 1, f"Station 4 failed to puncture linen: {res}")
            self.assertGreater(res["puncture_force_n"], 0.0, f"No puncture force recorded: {res}")
            self.assertTrue(res["handover_completed"], f"The bottom hand did not pull the needle through: {res}")
            self.assertGreaterEqual(res["eye_below_hoop_mm"], 5.0, f"Needle eye did not clear below hoop: {res}")


if __name__ == "__main__":
    unittest.main()
