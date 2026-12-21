"""Checkpoint/restore of rigid cutting and of the wiping field: a run restored mid-way continues bit-identically.

Acceptance (tolerance 0): the whole-scene checkpoint captured at the end of a restored continuation equals, field for
field and byte for byte, the one captured at the end of the uninterrupted run (Newton and MuJoCo state, cut pieces and
kerfs, cut wrenches, wiped texels). Cutting restores across topologies: back over a completed cut (the cut happens
again) and from a split topology into a cold instance (pieces rebuilt from the saved cut history). MuJoCo C on the CPU
(ARS_TEST_DEVICE=cuda:0: MuJoCo-Warp with the CUDA graph), about 800 control steps in all.
"""
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.world.scene.compiler import compile_scene

RADISH = Path(__file__).resolve().parents[2] / "examples/articulated/special-objects/radish-cut/scene.json"
LEVEL = [0.0, 0.0, 0.0, 1.0]


def run(execution, body, commands):
    for position in commands:
        execution.drag_rigid(body, [float(v) for v in position], LEVEL)
        execution.step()


class Continuation(unittest.TestCase):
    def build(self, config):
        device = os.environ.get("ARS_TEST_DEVICE", "cpu")
        execution = compile_scene(config, device=device, use_cuda_graph=device != "cpu",
                                  cache=Path(os.environ["ARS_TEST_TMP"]), checkpoints="boundaries")
        self.addCleanup(execution.close)
        return execution

    def assertSameCheckpoint(self, actual, expected):
        self.assertEqual(actual.step, expected.step)
        self.assertEqual(actual.identity, expected.identity)
        self.assertEqual([f.name for f in actual.fields], [f.name for f in expected.fields])
        for a, b in zip(actual.fields, expected.fields):
            self.assertEqual(a, b, f"{a.name} differs after restore")


class CutCheckpoints(Continuation):
    # The knife comes down through the radish (one kerf opens near step 88, the radish splits near step 167) and
    # presses on the board. C1: kerf open, one piece; C2: two pieces.
    K1, K2 = 120, 190

    def test_restore_continues_bit_identical(self):
        config = load_project(RADISH)[0]
        x, start = -0.035, np.array([-0.025, 0.0, 0.10])
        commands = [start + (np.array([x, 0, .104]) - start) * w for w in np.arange(1, 31) / 30]
        commands += [np.array([x, 0, z]) for z in np.linspace(.104, .030, 160)] + [np.array([x, 0, .018])] * 30
        live = self.build(config)
        volume = live.snapshot()["pieces"]["radish"]["radish"]
        run(live, "knife", commands[:self.K1])
        c1 = live.capture_checkpoint()
        self.assertEqual(len(live.geometry.parts), 1)
        self.assertTrue(live.geometry.openings)
        run(live, "knife", commands[self.K1:self.K2])
        c2 = live.capture_checkpoint()
        run(live, "knife", commands[self.K2:])
        expected, final = live.capture_checkpoint(), live.snapshot()
        self.assertEqual(len(final["pieces"]["radish"]), 2)
        self.assertAlmostEqual(sum(final["pieces"]["radish"].values()), volume, places=12)

        # Validation of another topology's checkpoint leaves the live execution untouched.
        live.checkpoints.validate(c1)
        self.assertSameCheckpoint(live.capture_checkpoint(), expected)

        # Back over the cut: the restored kerf completes again and the radish splits again.
        live.restore_checkpoint(c1)
        self.assertEqual(len(live.geometry.parts), 1)
        run(live, "knife", commands[self.K1:])
        self.assertSameCheckpoint(live.capture_checkpoint(), expected)
        self.assertEqual(live.snapshot()["cut_history"], final["cut_history"])

        # A cold instance rebuilds the two pieces from C2's cut history; a same-topology restore follows.
        cold = self.build(config)
        cold.restore_checkpoint(c2)
        self.assertEqual(list(cold.model.body_label), final["body_names"])
        run(cold, "knife", commands[self.K2:])
        self.assertSameCheckpoint(cold.capture_checkpoint(), expected)
        cold.restore_checkpoint(c2)
        run(cold, "knife", commands[self.K2:])
        self.assertSameCheckpoint(cold.capture_checkpoint(), expected)


WIPE_SCENE = {
    "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
    "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01], "half_extents": [0.15, 0.1, 0.01],
                 "friction": 0.6}],
    "bodies": [{"name": "sponge", "position": [-0.1, 0.0, 0.05], "half_extents": [0.03, 0.03, 0.02],
                "density": 300.0, "friction": 0.6}],
    "contaminated_surfaces": [{"name": "stain", "shape": "board", "region": [[-0.12, -0.04, 0.0], [0.12, 0.04, 0.03]],
                               "tools": [{"body": "sponge", "class": "sponge"}]}],
}


class WipeCheckpoints(Continuation):
    K = 60

    def test_restore_continues_bit_identical(self):
        config = SceneConfig.from_dict(WIPE_SCENE)
        # The drag target 10 mm below the resting sponge presses it on the board (about 4.5 N) while it slides 0.2 m.
        commands = [np.array([x, 0.0, 0.03]) for x in np.linspace(-0.1, 0.1, 150)]
        live = self.build(config)
        stain = effect(live, "wiping")
        run(live, "sponge", commands[:self.K])
        checkpoint, middle = live.capture_checkpoint(), stain.read()["surfaces"][0]["remaining"]
        run(live, "sponge", commands[self.K:])
        expected, final = live.capture_checkpoint(), stain.read()["surfaces"][0]["remaining"]
        self.assertLess(middle, 0.97)
        self.assertLess(final, middle - 0.05)

        revision = stain.snapshot()["surface_state"]["stain"]["revision"]
        live.restore_checkpoint(checkpoint)
        self.assertEqual(stain.read()["surfaces"][0]["remaining"], middle)
        self.assertGreater(stain.snapshot()["surface_state"]["stain"]["revision"], revision)
        run(live, "sponge", commands[self.K:])
        self.assertSameCheckpoint(live.capture_checkpoint(), expected)

        cold = self.build(config)
        cold.restore_checkpoint(checkpoint)
        run(cold, "sponge", commands[self.K:])
        self.assertSameCheckpoint(cold.capture_checkpoint(), expected)
        self.assertEqual(effect(cold, "wiping").read()["surfaces"][0]["remaining"], final)


if __name__ == "__main__":
    unittest.main()
