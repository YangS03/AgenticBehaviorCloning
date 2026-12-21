"""VIS-07: scene geometry covers every calibrated source camera's view."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from r2s_support import look_at
from ars.agent_workflows_verified.checks import coverage
from ars.agent_workflows_verified.scene_tools.lib import load_cameras, write_pack

WALL = '<mujoco model="wall"><worldbody><body name="wall"><geom name="panel" type="box" size="0.05 {h} 5"/></body></worldbody></mujoco>'


class Coverage(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def ctx(self, y, h, cameras=True):
        """A wall at x=2 spanning world y in [y-h, y+h]; one camera at the origin looking along +X (image right = -Y)."""
        scene = self.tmp / f"scene-{y}-{h}"
        (scene / "wall").mkdir(parents=True)
        (scene / "wall" / "wall.xml").write_text(WALL.format(h=h))
        write_pack(scene, "wall", "wall/wall.xml")
        (scene / "scene.json").write_text(json.dumps({"schema_version": 1, "objects": [
            {"name": "wall", "pack": "packs/wall/manifest.json", "source_root": ".", "position": [2, y, 0], "quaternion": [0, 0, 0, 1]}]}))
        path = self.tmp / "cameras.json"
        path.write_text(json.dumps({"frames": [
            {"file": "a.png", "frame_id": 1, "width": 320, "height": 240, "camera": "ext", "t_s": 0.0,
             "intrinsic_matrix": [[250, 0, 160], [0, 250, 120], [0, 0, 1]], "camera_to_world_opencv": look_at((0, 0, 0), (1, 0, 0)).tolist()},
            {"file": "w.png", "frame_id": 2, "width": 320, "height": 240, "camera": "wrist", "extrinsics_verified": False,
             "intrinsic_matrix": [[250, 0, 160], [0, 250, 120], [0, 0, 1]], "camera_to_world_opencv": look_at((0, 0, 0), (-1, 0, 0)).tolist()}]}))
        limits = {"uncovered_max_frac": 0.01, "stride_px": 4}
        return SimpleNamespace(run_dir=scene / "run", th=lambda item, key: limits[key],
                               ws=SimpleNamespace(root=scene, cameras_path=lambda: path if cameras else None,
                                                  source_frames=lambda: load_cameras(path) if cameras else {}))

    def test_full_view_passes(self):
        [v] = coverage.check(self.ctx(0, 5))
        self.assertEqual((v["target"], v["verdict"], v["measure"]["uncovered_frac"]), ("scene/ext", "pass", 0.0))
        self.assertEqual(v["measure"]["skipped"], {"wrist": "extrinsics_verified is false"})
        self.assertTrue(Path(v["evidence"]["mask"]).is_file())

    def test_hole_fails_with_its_bbox(self):
        [v] = coverage.check(self.ctx(2.35, 2.65))  # wall ends at y=-0.3: u ~ 160 + 250 * 0.3 / 2 = 197.5 to the right edge
        self.assertEqual(v["verdict"], "fail")
        self.assertAlmostEqual(v["measure"]["uncovered_frac"], 0.38, delta=0.02)
        x0, y0, x1, y1 = v["measure"]["holes"][0]["bbox_px"]
        self.assertEqual((y0, x1, y1), (0, 320, 240))
        self.assertTrue(192 <= x0 <= 204, x0)

    def test_without_cameras_na(self):
        [v] = coverage.check(self.ctx(0, 5, cameras=False))
        self.assertEqual(v["verdict"], "n/a")
        self.assertTrue(v["reason"])

    def test_no_verified_camera_na(self):
        ctx = self.ctx(0, 5)
        path = ctx.ws.cameras_path()
        data = json.loads(path.read_text())
        path.write_text(json.dumps({"frames": data["frames"][1:]}))
        [v] = coverage.check(ctx)
        self.assertEqual((v["verdict"], v["measure"]["skipped"]), ("n/a", {"wrist": "extrinsics_verified is false"}))
        self.assertIn("extrinsics_verified", v["reason"])


if __name__ == "__main__":
    unittest.main()
