"""Surface materials (look and friction from one declaration), polish surfaces and the surface_polished goal."""
import json
import unittest
from types import SimpleNamespace

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.surface_materials import (CLASSES, look_fields, material_of, resolve_surface_materials,
                                                         shape_matches)
from ars.base.contracts.scene.surfaces import resolve_surfaces
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.core.builders.surface_materials import sliding_friction
from ars.world.physics.effects.mujoco.surface_contact import mujoco_surface_contact


def material(**row):
    return resolve_surface_materials([{"shapes": "a", **row}])[0]


class Materials(unittest.TestCase):
    def test_class_values_and_rougher_or_deeper_grips_more(self):
        for kind, row in CLASSES.items():
            self.assertAlmostEqual(sliding_friction(material(**{"class": kind})), row["friction"])
        metal = sliding_friction(material(**{"class": "metal"}))
        self.assertGreater(sliding_friction(material(**{"class": "metal", "roughness": .8})), metal)
        self.assertGreater(sliding_friction(material(**{"class": "metal", "relief": .8})), metal)
        self.assertGreater(sliding_friction(material(**{"class": "knurled_metal"})), metal)
        self.assertLess(sliding_friction(material(**{"class": "polished_metal"})), metal)

    def test_declared_friction_overrides_and_regions_inherit(self):
        rows = resolve_surface_materials([
            {"shapes": "pan/*/handle", "class": "metal", "friction": .3,
             "regions": [{"name": "band", "axis": "x", "range": [.05, .09], "class": "rubber"},
                         {"name": "tip", "axis": "x", "range": [.1, .12], "roughness": .9}]}])
        row = rows[0]
        self.assertEqual((row["friction"], row["friction_source"]), (.3, "declared"))
        band, tip = row["regions"]
        self.assertEqual((band["class"], band["friction"], band["friction_source"]), ("rubber", None, "derived"))
        self.assertEqual(sliding_friction(band), 1.)
        self.assertEqual((tip["class"], tip["roughness"], tip["friction"]), ("metal", .9, .3))
        self.assertIs(material_of(rows, "pan/body/handle@band"), band)
        self.assertIs(material_of(rows, "pan/body/handle@rest0"), row)
        self.assertIsNone(material_of(rows, "pan/body/lid"))
        self.assertTrue(shape_matches("pan/model/body/handle", "pan/*/handle"))

    def test_mujoco_contact_terms_and_priority(self):
        """MuJoCo builder: torsional from sliding, rolling by softness, declared shapes above their authored peers."""
        priority = SimpleNamespace(values={2: 1}, default=0)
        builder = SimpleNamespace(shape_count=3, shape_material_mu=[.3, 1., .5], shape_material_mu_torsional=[0.] * 3,
                                  shape_material_mu_rolling=[0.] * 3, custom_attributes={"mujoco:geom_priority": priority})
        mujoco_surface_contact(builder, {0: material(**{"class": "metal"}), 1: material(**{"class": "rubber"})})
        np.testing.assert_allclose(builder.shape_material_mu_torsional[:2], [.003, .01])
        self.assertEqual(builder.shape_material_mu_rolling[:2], [1.e-4, 1.e-3])  # rubber is soft: rolling resistance
        self.assertEqual(priority.values, {0: 1, 1: 1, 2: 2})

    def test_invalid_rows(self):
        for rows in ([{"shapes": "a"}],
                     [{"shapes": "a", "class": "metal", "friction": [.3, .003, 1.e-4]}],  # μ only; solvers add the rest
                     [{"shapes": "a", "class": "unobtainium"}],
                     [{"shapes": "a", "class": "metal", "roughness": 2}],
                     [{"shapes": "a", "class": "metal", "colour": [1, 0, 0]}],
                     [{"shapes": "a", "class": "metal", "regions": [{"name": "rest1", "axis": "x", "range": [0, 1]}]}],
                     [{"shapes": "a", "class": "metal", "regions": [{"name": "r", "axis": "x", "range": [0, .1]},
                                                                    {"name": "s", "axis": "y", "range": [.2, .3]}]}],
                     [{"shapes": "a", "class": "metal", "regions": [{"name": "r", "axis": "x", "range": [0, .2]},
                                                                    {"name": "s", "axis": "x", "range": [.1, .3]}]}]):
            with self.assertRaises(ValueError, msg=rows):
                resolve_surface_materials(rows)

    def test_look_fields_draw_the_relief(self):
        rubber = resolve_surface_materials([{"shapes": "a", "class": "rubber"}])[0]
        look = look_fields(rubber, "planar_xy")
        self.assertEqual((look["roughness"], look["metallic"], look["normal_scale"]), (.85, 0., .3))
        self.assertTrue(look["normal_texture"]["path"].endswith("stipple.png"))
        self.assertEqual(look["normal_texture"]["projection"], "planar_xy")
        self.assertNotIn("normal_texture", look_fields(resolve_surface_materials([{"shapes": "a", "class": "ice"}])[0]))

    def test_scene_round_trip_keeps_derived_friction(self):
        rows = [{"shapes": "floor", "class": "concrete", "roughness": .5}]
        config = SceneConfig.from_dict(dict(schema_version=1, solver="mujoco", surface_materials=rows,
                                            bodies=[dict(name="b", position=[0, 0, .1], half_extents=[.01, .01, .01])],
                                            statics=[dict(name="floor", kind="box", position=[0, 0, 0], half_extents=[1, 1, .01])]))
        again = SceneConfig.from_dict(json.loads(json.dumps(config.to_dict())))
        self.assertEqual(json.loads(json.dumps(again.to_dict()))["surface_materials"], rows)


class PolishSpec(unittest.TestCase):
    TOOL = [{"body": "pad", "class": "polisher"}]

    def test_polish_and_polisher_defaults(self):
        surface = resolve_surfaces([{"name": "top", "shape": "plate", "tools": self.TOOL,
                                     "polish": {"roughness": [.7, .1], "friction": [.5, .3]}}])[0]
        self.assertEqual(surface["polish"], {"roughness": (.7, .1), "friction": (.5, .3)})
        self.assertEqual((surface["tools"][0]["min_load"], surface["tools"][0]["reference_load"],
                          surface["tools"][0]["rate"]), (.5, 5., 4.))

    def test_invalid_polish(self):
        for polish in ({"metallic": [0, 1]}, {"roughness": [.1, .7]}, {"roughness": [.7, .1], "gloss": [0, 1]},
                       {"roughness": [1.5, .1]}):
            with self.assertRaises(ValueError, msg=polish):
                resolve_surfaces([{"name": "top", "shape": "plate", "tools": self.TOOL, "polish": polish}])


class PolishGoal(unittest.TestCase):
    def test_parse_round_trip_and_evaluate(self):
        raw = {"kind": "surface_polished", "surface": "top", "gloss": .8, "fraction": .9, "region": "marked"}
        goal = Goal.parse(raw)
        self.assertEqual(goal.to_dict(), raw)
        table = list(np.linspace(1., 0., 101))  # fraction with gloss >= k / 100
        snapshot = {"surface_state": {"top": {"polish": {"gloss_at_least": table, "regions": {"marked": [.95] * 101}}}}}
        self.assertTrue(GoalEvaluator(goal)(snapshot).success)
        whole = Goal.parse({"kind": "surface_polished", "surface": "top", "gloss": .8, "fraction": .25})
        self.assertFalse(GoalEvaluator(whole)(snapshot).success)  # table[80] = 0.2
        self.assertTrue(GoalEvaluator(Goal.parse({**whole.to_dict(), "fraction": .2}))(snapshot).success)
        for bad in ({**raw, "gloss": 1.2}, {**raw, "fraction": 0}, {**raw, "threshold": .1}):
            with self.assertRaises(ValueError):
                Goal.parse(bad)


if __name__ == "__main__":
    unittest.main()
