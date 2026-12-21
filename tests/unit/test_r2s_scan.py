"""Scan ownership and collision support regressions."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from ars.agent_workflows_verified.checks import scan
from ars.agent_workflows_verified.checks.mj import Scene
from ars.agent_workflows_verified.checks.model import sample_geoms


class ScanGeometry(unittest.TestCase):
    def context(self, models):
        root = Path(tempfile.mkdtemp(prefix="scan_geo_"))
        objects = []
        for name, geoms, support in models:
            entry = root / f"{name}.xml"
            entry.write_text(f'<mujoco><worldbody><body name="body">{geoms}</body></worldbody></mujoco>')
            objects.append(SimpleNamespace(name=name, entry=entry, semantics={}, position=[0, 0, 0],
                                           quaternion=[0, 0, 0, 1], sidecar={"support": support}))
        thresholds = {"FRM-01": {"ground_abs_max_m": .02}, "GEO-03": {"tau_m": .02, "fscore_min": .9},
                      "GEO-04": {"gap_max_m": .01, "penetration_max_m": .002}}
        return SimpleNamespace(objects=objects, scene={"ground_height": 0},
                               ws=SimpleNamespace(profile="video-task", config={"inputs": {"scan": "fixture"}}),
                               th=lambda item, key: thresholds[item][key])

    def test_no_scan_gives_floor_support_na_rows(self):
        ctx = self.context([("item", '<geom type="box" size=".05 .05 .1"/>', "floor")])
        ctx.ws.config["inputs"] = {}
        with patch.object(scan, "write_module"):
            rows = {(v["id"], v["target"]): v for v in scan.run(ctx)[1]}
        self.assertEqual((rows["GEO-04", "item"]["verdict"], rows["GEO-04", "item"]["reason"]), ("n/a", "no scan in the inputs"))

    def run_scan(self, ctx, vertices):
        with patch('ars.agent_workflows_verified.scene_tools.lib.load_scan', return_value=(vertices, [])), \
             patch.object(scan, "floor_height", return_value=(0, {})), \
             patch.object(scan, "_frames", return_value={}), \
             patch.object(scan, "visible_mask", side_effect=lambda p, *a: (np.ones(len(p), bool), 1)), \
             patch.object(scan, "write_module"):
            return {(v["id"], v["target"]): v for v in scan.run(ctx)[1]}

    def test_recall_excludes_neighbour_but_keeps_missing_geometry(self):
        ctx = self.context([
            ("item", '<geom name="left" type="box" pos="-.09 0 .2" size=".01 .1 .1"/>'
                     '<geom name="right" type="box" pos=".09 0 .2" size=".01 .1 .1"/>', "floor"),
            ("neighbour", '<geom name="solid" type="box" pos="0 0 .2" size=".015 .08 .08"/>', "floor"),
            ("slab", '<geom name="floor" type="box" pos="0 0 .05" size=".3 .3 .05"/>', "floor")])
        sc = Scene(ctx)
        d = sc.set_state("closed")
        own = sample_geoms(sc.m, d, sc.idx["item"].geom_ids, .005)[0]
        other = sample_geoms(sc.m, d, sc.idx["neighbour"].geom_ids, .005)[0]
        band = np.tile([.09, 0, .1], (100, 1))
        vertices = np.concatenate([own, other, band])
        good = self.run_scan(ctx, vertices)["GEO-03", "item"]["measure"]
        self.assertEqual(good["recall"], 1)
        self.assertGreater(good["other_model_scan_vertices"], len(other) - 1)
        self.assertGreaterEqual(good["support_band_scan_vertices"], 100)
        self.assertEqual(good["attributed_scan_vertices"] + good["excluded_scan_vertices"], len(vertices))
        missing = np.tile([.055, 0, .2], (len(own), 1))
        bad = self.run_scan(ctx, np.concatenate([vertices, missing]))["GEO-03", "item"]
        self.assertLess(bad["measure"]["recall"], .6)
        self.assertEqual(bad["verdict"], "fail")

    def test_slab_support_passes_and_floating_fails(self):
        for gap, expected in [(0, "pass"), (.03, "fail"), (-.003, "fail")]:
            with self.subTest(gap=gap):
                ctx = self.context([
                    ("item", f'<geom name="solid" type="box" pos="0 0 { .2 + gap}" size=".05 .05 .1"/>', "floor"),
                    ("slab", '<geom name="floor" type="box" pos="0 0 .05" size=".3 .3 .05"/>'
                             '<geom name="wall" type="box" pos=".2 0 .5" size=".01 .3 .5"/>'
                             '<geom name="away" type="box" pos="2 0 .1" size=".3 .3 .1"/>', "architectural")])
                result = self.run_scan(ctx, np.array([[0, 0, .3]]))["GEO-04", "item"]
                self.assertEqual(result["verdict"], expected, result)
                self.assertEqual(result["measure"]["support_name"], "slab/floor")
                self.assertAlmostEqual(result["measure"]["ground_gap_m"], .1 + gap)
                self.assertAlmostEqual(result["measure"]["support_gap_m"], gap)
