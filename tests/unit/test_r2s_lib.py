import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

import r2s_support as support  # noqa: F401  (ARS_TEST_TMP temp root)
from ars.agent_workflows_verified.scene_tools import lib


def look_at(eye, target):
    """OpenCV camera-to-world looking from eye to target with world +Z roughly up."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], axis=1)
    c2w[:3, 3] = eye
    return c2w


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.K = np.array([[1400.0, 0, 960], [0, 1400.0, 720], [0, 0, 1]])
        self.c2w = look_at(np.array([3.0, 2.0, 1.5]), [4.9, 3.6, 0.7])

    def test_project_ray_round_trip(self):
        pts = np.array([[4.9, 3.6, 0.7], [4.5, 3.2, 0.4], [5.2, 4.0, 1.0]])
        uv, z = lib.project(self.K, self.c2w, pts)
        self.assertTrue(np.all(z > 0))
        np.testing.assert_allclose(uv[0], [960, 720], atol=1e-6)  # target projects to the principal point
        origins, dirs = lib.pixel_ray(self.K, self.c2w, uv)
        np.testing.assert_allclose(origins + dirs * np.linalg.norm(pts - origins, axis=1)[:, None], pts, atol=1e-9)

    def test_opencv_axes(self):
        # +Y (down) in OpenCV projects below the principal point; points behind have negative depth.
        down = self.c2w[:3, 3] + 2.0 * self.c2w[:3, 2] + 0.1 * self.c2w[:3, 1]
        uv, z = lib.project(self.K, self.c2w, [down])
        self.assertGreater(uv[0, 1], 720)
        _, z = lib.project(self.K, self.c2w, [self.c2w[:3, 3] - self.c2w[:3, 2]])
        self.assertLess(z[0], 0)

    def test_opencv_to_gl(self):
        gl = lib.opencv_to_gl(self.c2w)
        np.testing.assert_allclose(gl[:3, 2], -self.c2w[:3, 2])  # GL camera looks down -Z
        np.testing.assert_allclose(gl[:3, 1], -self.c2w[:3, 1])  # GL +Y is up
        np.testing.assert_allclose(gl[:3, 3], self.c2w[:3, 3])

    def test_cameras_uncalibrated(self):
        frame = dict(intrinsic_matrix=self.K.tolist(), camera_to_world_opencv=self.c2w.tolist())
        for name, data, expected in (
                ('calibrated', dict(frames=[frame]), False),
                ('unknown', dict(calibration='unknown', frames=[frame]), True),
                ('null intrinsic', dict(frames=[frame, dict(frame, intrinsic_matrix=None)]), True),
                ('null extrinsic', dict(frames=[frame, dict(frame, camera_to_world_opencv=None)]), True)):
            with self.subTest(name=name):
                self.assertEqual(lib.cameras_uncalibrated(data), expected)

    def test_load_cameras_shared_fields_only(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        fixture_style = {"selection_order": 1, "file": "images/frame_010418.png", "frame_id": 10418, "width": 1920,
                         "height": 1440, "intrinsic_matrix": self.K.tolist(), "camera_to_world_opencv": self.c2w.tolist(),
                         "anchor_frame_id": None}
        eval_style = {**fixture_style, "frame_id": 0, "file": "images/frame_000000.png", "sequence_id": 0,
                      "previous_frame_id": None, "surface_overlap": None}
        eval_style.pop("anchor_frame_id")
        (tmp / "c.json").write_text(json.dumps({"frames": [fixture_style, eval_style]}))
        frames = lib.load_cameras(tmp / "c.json")
        self.assertEqual(sorted(frames), [0, 10418])
        self.assertIn("anchor_frame_id", frames[10418].extra)
        self.assertIn("sequence_id", frames[0].extra)
        # One reader for every camera file (base.contracts.render.camera_estimates): a row without matrices has no
        # estimate and is left out; a malformed row refuses the file.
        (tmp / "none.json").write_text(json.dumps({"frames": [{k: v for k, v in eval_style.items() if k != "intrinsic_matrix"}]}))
        self.assertEqual(lib.load_cameras(tmp / "none.json"), {})
        (tmp / "bad.json").write_text(json.dumps({"frames": [dict(eval_style, intrinsic_matrix=[[1, 0], [0, 1]])]}))
        with self.assertRaises(ValueError):
            lib.load_cameras(tmp / "bad.json")


class QuaternionTests(unittest.TestCase):
    def test_yaw_quaternion_is_z_rotation(self):
        yaw = 0.3
        R = lib.quat_matrix_xyzw(lib.quat_xyzw(yaw))
        np.testing.assert_allclose(R, [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]], atol=1e-12)

    def test_order_conversion_matches_mujoco(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest("mujoco not installed")
        q = np.array([0.1, -0.2, 0.3, 0.9])
        q /= np.linalg.norm(q)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, np.array(lib.xyzw_to_wxyz(q)))
        np.testing.assert_allclose(mat.reshape(3, 3), lib.quat_matrix_xyzw(q), atol=1e-12)
        np.testing.assert_allclose(lib.wxyz_to_xyzw(lib.xyzw_to_wxyz(q)), q)


class PackTests(unittest.TestCase):
    def test_pack_and_scene_hashes(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        with self.assertRaises(ValueError):
            lib.write_pack(tmp, "k01", "k01.xml")
        manifest_sha = lib.write_pack(tmp, "k01", "k01/k01.xml")
        manifest_path = tmp / "packs" / "k01" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest_sha, lib.sha256_file(manifest_path))
        self.assertEqual(manifest["semantics_sha256"], lib.sha256_file(tmp / "packs" / "k01" / "semantics.json"))
        self.assertEqual(json.loads((tmp / "packs" / "k01" / "semantics.json").read_text()), {"home": "default"})
        self.assertNotIn(b"\r\n", manifest_path.read_bytes())
        scene = tmp / "scene.json"
        scene.write_text(json.dumps({"objects": [{"name": "K01", "pack": "packs/k01/manifest.json", "pack_sha256": "0" * 64}]}))
        (tmp / "packs" / "k01" / "semantics.json").write_bytes(b'{"home": "open"}\n')
        lib.refresh_scene_hashes(scene)
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["semantics_sha256"], lib.sha256_file(tmp / "packs" / "k01" / "semantics.json"))
        self.assertEqual(json.loads(scene.read_text())["objects"][0]["pack_sha256"], lib.sha256_file(manifest_path))


if __name__ == "__main__":
    unittest.main()
