"""Short friction-grasped Panda wipe on CPU MuJoCo."""
import os
from pathlib import Path
import runpy
import unittest

from ars.base.contracts.physics.effects import effect
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene


class PanelWipe(unittest.TestCase):
    def test_grasped_panel_stroke(self):
        scene = Path(__file__).resolve().parents[2] / "examples/cleaning/panda-wipe/scene.json"
        execution = compile_scene(load_project(scene)[0], device="cpu", use_cuda_graph=False,
                                  cache=Path(os.environ["ARS_TEST_TMP"]))
        self.addCleanup(execution.close)
        before = effect(execution, "wiping").read()["surfaces"][0]["remaining"]
        runpy.run_path(str(scene.with_name("wipe.py")))["wipe"](execution, panel_only=True)
        after = effect(execution, "wiping").read()["surfaces"][0]["remaining"]
        with execution.read_state() as state:
            contacts = read_contact_forces(execution,state)["contacts"]
        gripping = {shape["body"].split("/")[-1] for c in contacts if c["force_normal_N"]>0
                    and any(s["body"].startswith("sponge/") for s in c["shapes"]) for shape in c["shapes"]}
        self.assertTrue({"left_finger","right_finger"} <= gripping)
        self.assertEqual(before, 1.)
        self.assertLessEqual(after, .1)
