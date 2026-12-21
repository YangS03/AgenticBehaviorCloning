"""Surface look and physics on real MuJoCo scenes (base.contracts.scene.surface_materials, polish surfaces).

* Incline at 30 degrees (tan 0.577), 100 control steps: a box on a rubber plate (sliding 1.0) and a metal box with a
  rubber pad region at its bottom hold (moved < 5 mm; measured 1.3 mm on both backends); a box on an ice plate
  (0.05, priority above the box's default 0.5) and a metal box whose rubber band is at its top slide (> 0.2 m;
  measured 0.43-0.56 m).
* Polish: a polisher pad dragged over a dull plate (roughness 0.8 -> 0.1) raises the polished fraction and the glossy
  fraction, lowers the plate's friction (0.6 times the roughness gain), and a restored checkpoint and a reset bring
  mask and friction back.

ARS_TEST_DEVICE=cuda:0 runs MuJoCo-Warp."""
import math
import os
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.rules import resolve
from ars.world.physics.core.builders.surface_materials import roughness_gain
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

DEVICE = os.environ.get("ARS_TEST_DEVICE", "cpu")
LEVEL = [0.0, 0.0, 0.0, 1.0]
H = .04


def build(case, config):
    execution = compile_scene(config, device=DEVICE, use_cuda_graph=False, cache=Path(os.environ["ARS_TEST_TMP"]),
                              checkpoints="boundaries")
    case.addCleanup(execution.close)
    return execution


def incline_scene(degrees=30.):
    a = math.radians(degrees)
    q = [0., math.sin(a / 2), 0., math.cos(a / 2)]
    normal = np.array([math.sin(a), 0., math.cos(a)])
    statics, bodies = [], []
    plates = {"rubber_floor": "rubber", "ice_floor": "ice", "band_bottom": None, "band_top": None}
    rows = []
    for i, (name, plate) in enumerate(plates.items()):
        centre = np.array([0., .4 * i, .2])
        statics.append(dict(name=f"plate_{name}", kind="box", position=centre.tolist(), quaternion=q,
                            half_extents=[.3, .15, .01]))
        bodies.append(dict(name=f"box_{name}", position=(centre + normal * (.01 + H + .001)).tolist(), quaternion=q,
                           half_extents=[H, H, H]))
        if plate:
            rows.append({"shapes": f"plate_{name}", "class": plate})
    rows.append({"shapes": "box_band_bottom", "class": "metal",
                 "regions": [{"name": "pad", "axis": "z", "range": [-H, -H + .01], "class": "rubber"}]})
    rows.append({"shapes": "box_band_top", "class": "metal",
                 "regions": [{"name": "pad", "axis": "z", "range": [H - .01, H], "class": "rubber"}]})
    return SceneConfig.from_dict(dict(schema_version=1, solver="mujoco", bodies=bodies, statics=statics,
                                      surface_materials=rows))


class Incline(unittest.TestCase):
    def test_materials_and_regions_decide_sliding(self):
        execution = build(self, incline_scene())
        labels = list(execution.model.shape_label)
        self.assertIn("box_band_bottom@pad", [str(v) for v in labels])
        self.assertIn("box_band_bottom@rest0", [str(v) for v in labels])
        mu = execution.model.shape_material_mu.numpy()
        self.assertAlmostEqual(float(mu[resolve(labels, "box_band_bottom@pad")]), 1., places=6)
        self.assertAlmostEqual(float(mu[resolve(labels, "box_band_bottom@rest0")]), .4, places=6)
        index = {k: resolve(execution.model.body_label, f"box_{k}")
                 for k in ("rubber_floor", "ice_floor", "band_bottom", "band_top")}
        start = execution.state_0.body_q.numpy()[:, :3].copy()
        execution.step(100)
        moved = {k: float(np.linalg.norm(execution.state_0.body_q.numpy()[i, :3] - start[i])) for k, i in index.items()}
        self.assertLess(moved["rubber_floor"], .005, moved)
        self.assertLess(moved["band_bottom"], .005, moved)
        self.assertGreater(moved["ice_floor"], .2, moved)
        self.assertGreater(moved["band_top"], .2, moved)


POLISH_SCENE = {
    "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
    "statics": [{"name": "plate", "kind": "box", "position": [0.0, 0.0, 0.01], "half_extents": [0.15, 0.1, 0.01],
                 "friction": 0.6}],
    "bodies": [{"name": "pad", "position": [-0.1, 0.0, 0.05], "half_extents": [0.03, 0.03, 0.02],
                "density": 300.0, "friction": 0.6}],
    "contaminated_surfaces": [{"name": "finish", "shape": "plate", "region": [[-0.12, -0.04, 0.0], [0.12, 0.04, 0.03]],
                               "regions": {"left": [[-0.12, -0.04, 0.0], [0.0, 0.04, 0.03]]},
                               "polish": {"roughness": [0.8, 0.1], "metallic": [0.6, 1.0]},
                               "tools": [{"body": "pad", "class": "polisher", "rate": 40.0, "min_load": 0.2,
                                          "reference_load": 2.0}]}],
}


def rub(execution, passes):
    # The drag target 10 mm below the resting pad presses it on the plate while it slides 0.2 m per pass.
    for k in range(passes):
        xs = np.linspace(-0.1, 0.1, 100)
        for x in (xs if k % 2 == 0 else xs[::-1]):
            execution.drag_rigid("pad", [float(x), 0.0, 0.03], LEVEL)
            execution.step()


class Polish(unittest.TestCase):
    def test_particles_receive_polish_friction(self):
        import warp as wp
        particles = [dict(name="spill", material="water", fill=dict(volume_ml=4.,
                          region=[[0., 0., .12], [.03, .03, .15]]))]
        execution = build(self, SceneConfig.from_dict({**POLISH_SCENE, "particles": particles}))
        rigid = execution.solver.rigid
        row = resolve(execution.model.shape_label, "plate")
        geom = np.flatnonzero(rigid.mjc_geom_to_newton_shape.numpy()[0] == row)[0]
        writer = effect(execution, "wiping")._polish_writer
        writer.write(wp.array([.27], dtype=float, device=execution.model.device))
        self.assertAlmostEqual(rigid.mjw_model.geom_friction.numpy()[0, geom, 0], .27, places=5)

    def test_rubbing_polishes_lowers_friction_and_restores(self):
        execution = build(self, SceneConfig.from_dict(POLISH_SCENE))
        wiping = effect(execution, "wiping")
        before = wiping.read()["surfaces"][0]
        self.assertEqual(before["polished"], 0.)
        self.assertAlmostEqual(before["friction"], .6, places=6)
        self.assertAlmostEqual(before["gloss_mean"], .2, places=6)
        rub(execution, 1)
        checkpoint = execution.capture_checkpoint()
        middle = wiping.read()["surfaces"][0]
        rub(execution, 2)
        after = wiping.read()["surfaces"][0]
        self.assertGreater(middle["polished"], .1, middle)
        self.assertGreater(after["polished"], middle["polished"] + .05, (middle, after))
        expected = .6 * roughness_gain(.8 + (.1 - .8) * after["polished"]) / roughness_gain(.8)
        self.assertAlmostEqual(after["friction"], expected, delta=.02)  # synced every 10 control steps
        self.assertLess(after["friction"], middle["friction"])

        row = wiping.snapshot()["surface_state"]["finish"]
        table = row["polish"]["gloss_at_least"]
        self.assertEqual(len(table), 101)
        self.assertAlmostEqual(table[0], 1.)
        self.assertTrue(all(a >= b for a, b in zip(table, table[1:])))
        self.assertGreater(table[50], 0.)
        # The goal reads the same table: at least `fraction` of the area at gloss >= `gloss`.
        reached = table[50]
        goal = Goal.parse({"kind": "surface_polished", "surface": "finish", "gloss": .5, "fraction": reached * .9})
        self.assertTrue(GoalEvaluator(goal)(execution.snapshot()).success)
        goal = Goal.parse({"kind": "surface_polished", "surface": "finish", "gloss": .5,
                           "fraction": min(1., reached + .05)})
        self.assertFalse(GoalEvaluator(goal)(execution.snapshot()).success)

        execution.restore_checkpoint(checkpoint)
        restored = wiping.read()["surfaces"][0]
        self.assertEqual(restored["polished"], middle["polished"])
        self.assertAlmostEqual(restored["friction"], middle["friction"], places=6)
        execution.reset()
        self.assertEqual(wiping.read()["surfaces"][0]["polished"], 0.)
        self.assertAlmostEqual(wiping.read()["surfaces"][0]["friction"], .6, places=6)


if __name__ == "__main__":
    unittest.main()
