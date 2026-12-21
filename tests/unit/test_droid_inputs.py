import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

import r2s_support as support  # noqa: F401
from ars.agent_workflows_verified.scene_tools.lib import pose_xyz_euler

INPUTS = Path(__file__).resolve().parents[2] / "examples" / "converters" / "real2sim-inputs"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"playground_{name}", INPUTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


camera_tracks = _load("droid").camera_tracks


class DroidInputsTests(unittest.TestCase):
    def test_pose_clock_and_serial_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.h5"
            with h5py.File(path, "w") as h5:
                h5["observation/timestamp/control/step_start"] = [1000, 1070, 1150]
                for serial in ("10", "20", "30", "stale"):
                    h5[f"observation/timestamp/cameras/{serial}_estimated_capture"] = [995, 1065, 1145]
                    h5[f"observation/camera_extrinsics/{serial}_left"] = [[1, 2, 3, np.pi / 2, 0, np.pi / 2]] * 3
            with h5py.File(path, "r") as h5:
                metadata = dict(wrist_cam_serial="10", ext1_cam_serial="20", ext2_cam_serial="30")
                tracks = camera_tracks(h5, metadata, dict.fromkeys(("10", "20", "30"), 2))
                pose = pose_xyz_euler(h5["observation/camera_extrinsics/20_left"][0])
            self.assertEqual(set(tracks), {"10", "20", "30"})
            self.assertEqual(tracks["20"]["role"], "ext1")
            self.assertEqual(tracks["20"]["sample"], [0, 1])
            self.assertEqual(tracks["20"]["dropped_samples"], [2])
            self.assertEqual(tracks["20"]["control_sample"], [0, 1])
            self.assertEqual(tracks["20"]["control_offset_ms"], [-5, -5])
            np.testing.assert_allclose(tracks["20"]["t_s"], [-0.005, 0.065])
            np.testing.assert_allclose(pose, [[0, 0, 1, 1], [1, 0, 0, 2],
                [0, 1, 0, 3], [0, 0, 0, 1]], atol=1e-14)
            json.dumps(tracks)
