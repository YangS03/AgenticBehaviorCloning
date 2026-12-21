"""Physical strokes and topology-changing replay on both MuJoCo implementations."""

from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from ars.base.records.samples import read_samples, write_samples
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.physics.core.render_export import RecordedPoses
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/articulated/special-objects/radish-cut"


class RigidCut(unittest.TestCase):
    def check_device(self, device, cache):
        config = load_project(EXAMPLE / "scene.json")[0]
        ex = compile_scene(config, device=device, use_cuda_graph=device != "cpu", cache=cache)
        self.addCleanup(lambda: ex.close())
        rebuild = ex._rebuild

        def check_carry(parents):
            old = ex.snapshot()
            old_com = ex.model.body_com.numpy()
            rebuild(parents)
            new = ex.snapshot()
            for i, name in enumerate(new["body_names"]):
                j = old["body_names"].index(parents.get(name, name))
                np.testing.assert_allclose(new["body_q"][i], old["body_q"][j], atol=1e-6)
                vel = np.array(old["body_qd"][j])
                offset = Rotation.from_quat(old["body_q"][j][3:]).apply(
                    ex.model.body_com.numpy()[i] - old_com[j]
                )
                vel[:3] += np.cross(vel[3:], offset)
                np.testing.assert_allclose(new["body_qd"][i], vel, atol=1e-5)

        ex._rebuild = check_carry
        samples = runpy.run_path(str(EXAMPLE / "run.py"))["run"](ex, 394)
        self.assertTrue(samples[97]["kerfs"])
        self.assertEqual(len(samples[97]["pieces"]["radish"]), 1)
        self.assertEqual(len(samples[-1]["pieces"]["radish"]), 4)
        self.assertAlmostEqual(
            sum(samples[-1]["pieces"]["radish"].values()), samples[0]["pieces"]["radish"]["radish"], places=12
        )
        recording = cache / "rigid-cut-samples.npz"
        write_samples(recording, samples)
        for state in (read_samples(recording)[-1], read_samples(recording)[0]):
            ex.restore_geometry(state["cut_history"])
            self.assertEqual(ex.geometry.volumes(), state["pieces"])
            self.assertEqual(list(ex.model.body_label), state["body_names"])
            poses = RecordedPoses(ex)
            poses.set(state["body_q"])
            np.testing.assert_allclose(poses.state.body_q.numpy(), state["body_q"])
        ex.reset()
        quat = Rotation.from_euler("y", 90, degrees=True).as_quat().tolist()
        peak = 0.0
        for height in np.r_[np.full(40, 0.105), np.linspace(0.105, 0.034, 110)]:
            ex.drag_rigid("knife", [0.0, 0.0, float(height)], quat)
            ex.step()
            for contact in read_contact_forces(ex, ex.state_0)["contacts"]:
                if {s["body"] for s in contact["shapes"]} == {"radish", "knife"}:
                    peak = max(peak, contact["force_normal_N"])
        self.assertGreater(peak, config.cuttables[0].entry_force_n)
        self.assertFalse(ex.snapshot()["kerfs"])
        self.assertFalse(ex.geometry.history)

    def test_cpu(self):
        with tempfile.TemporaryDirectory() as root:
            self.check_device("cpu", Path(root))

    @unittest.skipUnless(wp.get_cuda_device_count(), "CUDA unavailable")
    def test_cuda(self):
        with tempfile.TemporaryDirectory() as root:
            self.check_device("cuda:0", Path(root))
