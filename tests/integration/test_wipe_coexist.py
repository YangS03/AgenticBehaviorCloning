"""Coexistence of stains/wiping with cloth_uipc towels (G3) and PBF liquids (G5) on CUDA.

Covers:
1. cloth_uipc towel wipes a stain via UipcContacts (real IPC contact pressure and sliding); cleaned area grows across strokes.
2. PBF milk spill (and custom-colored coffee spill) deposits a stain matching the liquid material colour and volume.
3. PBF water stream rinses an existing stain via flow-driven erosion, gated by min_speed.
4. Combined coffee spill + cloth_uipc towel wipe on the same counter surface.
5. Checkpoint/restore continuation: bit-identical for PBF liquid deposit/rinse; for the cloth_uipc towel, an exact restore
   and a first replayed step within libuipc's replay noise (libuipc is not run-to-run deterministic; numbers in
   _uipc_replay.py).
"""
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.world.scene.compiler import compile_scene

from _uipc_replay import (REPLAYS, checkpoint_differences, replay_bound, replay_spread, restore_differences,
                          uipc_state)

DEVICE = os.environ.get("ARS_TEST_DEVICE", "cpu")
LEVEL = [0.0, 0.0, 0.0, 1.0]


def _has_cuda():
    return DEVICE.startswith("cuda")


def _has_uipc():
    return _has_cuda() and importlib.util.find_spec("uipc") is not None


def _towel_scene():
    return {
        "schema_version": 1, "solver": "mujoco", "control_hz": 120.0, "substeps": 4, "solver_iterations": 20,
        "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                     "half_extents": [0.22, 0.15, 0.01], "friction": 0.4}],
        "bodies": [{"name": "puck", "position": [-0.08, 0.0, 0.045],
                    "half_extents": [0.035, 0.035, 0.02], "density": 4000.0, "friction": 0.8}],
        "cloth_uipc": {
            "cloths": [{"name": "towel", "size": [0.08, 0.08], "cells": [6, 6],
                        "position": [-0.12, -0.04, 0.022], "fabric": "cotton"}],
            "colliders": [{"body": "world", "shapes": ["board"], "friction": 0.3},
                          {"body": "puck", "friction": 0.9}],
            "proxy_stiffness": 2000.0,
            "ground": True,
        },
        "contaminated_surfaces": [{
            "name": "stain", "shape": "board",
            "region": [[-0.14, -0.05, 0.0], [0.14, 0.05, 0.03]],
            "tools": [{"body": "towel", "class": "cloth"}],
        }],
    }


def _milk_spill_scene(material="milk", color=None):
    entity = {
        "name": "spill", "material": material,
        "fill": {"region": [[-0.02, -0.02, 0.025], [0.02, 0.02, 0.055]], "volume_ml": 25.0},
    }
    if color is not None:
        entity["color"] = list(color)
    return {
        "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
        "bodies": [],
        "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                     "half_extents": [0.20, 0.15, 0.01], "friction": 0.6}],
        "particles": [entity],
        "contaminated_surfaces": [{
            "name": "counter", "shape": "board",
            "region": [[-0.15, -0.10, 0.0], [0.15, 0.10, 0.03]],
            "mask": 0.0,
            "tools": [],
            "liquids": [{"particle": "spill", "mode": "deposit"}],
        }],
    }


def _water_rinse_scene(min_speed=0.05):
    ang = np.radians(-20.0)
    q = [0.0, float(np.sin(ang / 2.0)), 0.0, float(np.cos(ang / 2.0))]
    return {
        "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
        "bodies": [],
        "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                     "half_extents": [0.20, 0.15, 0.01], "friction": 0.6}],
        "particles": [{
            "name": "water", "material": "water",
            "fill": {
                "volume_ml": 40.0,
                "emitter": {"pos": [-0.04, 0.0, 0.07], "quaternion": q, "radius_m": 0.008, "flow_ml_s": 60.0},
            },
        }],
        "contaminated_surfaces": [{
            "name": "counter", "shape": "board",
            "region": [[-0.08, -0.04, 0.0], [0.08, 0.04, 0.03]],
            "mask": 1.0,
            "tools": [],
            "liquids": [{"particle": "water", "mode": "rinse", "min_speed": min_speed}],
        }],
    }


@unittest.skipUnless(_has_cuda(), "CUDA device required")
class WipeCoexistTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cache = Path(tempfile.mkdtemp(dir=os.environ.get("ARS_TEST_TMP")))

    def _build(self, raw, checkpoints=False):
        ex = compile_scene(SceneConfig.from_dict(raw), device=DEVICE, use_cuda_graph=False,
                           cache=self._cache, checkpoints=checkpoints)
        self.addCleanup(ex.close)
        return ex

    def _assert_same_checkpoint(self, actual, expected):
        self.assertEqual(actual.step, expected.step)
        self.assertEqual(actual.identity, expected.identity)
        self.assertEqual([f.name for f in actual.fields], [f.name for f in expected.fields])
        for a, b in zip(actual.fields, expected.fields):
            self.assertEqual(a, b, f"{a.name} differs after restore")

    @unittest.skipUnless(_has_uipc(), "CUDA device and pyuipc required")
    def test_1_uipc_towel_wipes_stain_across_strokes(self):
        ex = self._build(_towel_scene())
        w = effect(ex, "wiping")
        u = effect(ex, "cloth_uipc")
        self.assertIsNone(w.rigid)
        self.assertIsNone(w.soft)
        self.assertIsNotNone(w.uipc)
        self.assertIsNone(w.read()["soft_contact_reason"])

        # Lower puck smoothly onto towel with no lateral sliding -> almost zero wiping.
        for z in np.linspace(0.045, 0.042, 30):
            ex.drag_rigid("puck", [-0.08, 0.0, float(z)], LEVEL)
            ex.step()
        rem_settled = w.read()["surfaces"][0]["remaining"]
        self.assertGreater(rem_settled, 0.96)

        xs = np.linspace(-0.08, 0.08, 120)
        for x in xs[:60]:
            ex.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            ex.step()
        rem_s1 = w.read()["surfaces"][0]["remaining"]

        for x in xs[60:]:
            ex.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            ex.step()
        rem_s2 = w.read()["surfaces"][0]["remaining"]

        towel_x = float(u.cloth_positions("towel")[:, 0].mean())
        print(f"WIPE_COEXIST_G3 settled={rem_settled:.4f} stroke1={rem_s1:.4f} stroke2={rem_s2:.4f} x={towel_x:.4f}", flush=True)
        self.assertGreater(towel_x, 0.04)
        self.assertLess(rem_s1, rem_settled - 0.12)
        self.assertLess(rem_s2, rem_s1 - 0.15)

    def test_2_milk_and_coffee_spills_deposit_material_color_stains(self):
        # Milk spill uses MILK.color = (0.945, 0.910, 0.845).
        ex = self._build(_milk_spill_scene("milk"))
        w = effect(ex, "wiping")
        field = next(iter(w.fields.values()))
        self.assertEqual(w.read()["surfaces"][0]["remaining"], 0.0)
        for _ in range(30):
            ex.step()
        rem = w.read()["surfaces"][0]["remaining"]
        mask = field.mask
        stained = mask > 0.5
        self.assertGreater(rem, 0.05)
        self.assertGreater(float(mask.max()), 0.85)
        self.assertGreater(int(stained.sum()), 50)
        mean_rgb = field.color_map[stained].mean(axis=0)
        np.testing.assert_allclose(mean_rgb, [0.945, 0.910, 0.845], atol=0.01)
        print(f"WIPE_COEXIST_G5_MILK rem={rem:.4f} max={mask.max():.4f} rgb={mean_rgb.round(3)}", flush=True)

        # Custom-coloured liquid (coffee) follows its entity colour.
        coffee_rgb = (0.14, 0.06, 0.02)
        ex_c = self._build(_milk_spill_scene("water", color=coffee_rgb))
        w_c = effect(ex_c, "wiping")
        field_c = next(iter(w_c.fields.values()))
        for _ in range(30):
            ex_c.step()
        stained_c = field_c.mask > 0.5
        self.assertGreater(int(stained_c.sum()), 50)
        np.testing.assert_allclose(field_c.color_map[stained_c].mean(axis=0), coffee_rgb, atol=0.01)

    def test_3_water_stream_rinses_stain_and_respects_speed_gate(self):
        ex = self._build(_water_rinse_scene(min_speed=0.05))
        w = effect(ex, "wiping")
        self.assertEqual(w.read()["surfaces"][0]["remaining"], 1.0)
        for _ in range(15):
            ex.step()
        rem_15 = w.read()["surfaces"][0]["remaining"]
        for _ in range(25):
            ex.step()
        rem_40 = w.read()["surfaces"][0]["remaining"]
        print(f"WIPE_COEXIST_G5_RINSE step15={rem_15:.4f} step40={rem_40:.4f}", flush=True)
        self.assertLess(rem_15, 0.96)
        self.assertLess(rem_40, rem_15 - 0.15)
        self.assertLess(rem_40, 0.75)

        # High min_speed gate suppresses rinsing for the same stream.
        ex_gated = self._build(_water_rinse_scene(min_speed=5.0))
        w_gated = effect(ex_gated, "wiping")
        for _ in range(40):
            ex_gated.step()
        self.assertGreater(w_gated.read()["surfaces"][0]["remaining"], 0.99)

        # Listing a particle liquid in tools is explicitly rejected.
        bad = _water_rinse_scene()
        bad["contaminated_surfaces"][0]["tools"] = [{"body": "water", "class": "cloth"}]
        with self.assertRaises(ValueError):
            self._build(bad)

    @unittest.skipUnless(_has_uipc(), "CUDA device and pyuipc required")
    def test_4_coffee_spill_then_uipc_towel_wipe_coexistence(self):
        raw = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 120.0, "substeps": 4, "solver_iterations": 20,
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.24, 0.16, 0.01], "friction": 0.4}],
            "bodies": [{"name": "puck", "position": [-0.11, 0.0, 0.045],
                        "half_extents": [0.035, 0.035, 0.02], "density": 4000.0, "friction": 0.8}],
            "particles": [{
                "name": "coffee", "material": "water", "color": [0.14, 0.06, 0.02],
                "fill": {"region": [[0.01, -0.02, 0.025], [0.05, 0.02, 0.055]], "volume_ml": 25.0},
            }],
            "cloth_uipc": {
                "cloths": [{"name": "towel", "size": [0.08, 0.08], "cells": [6, 6],
                            "position": [-0.15, -0.04, 0.022], "fabric": "cotton"}],
                "colliders": [{"body": "world", "shapes": ["board"], "friction": 0.3},
                              {"body": "puck", "friction": 0.9}],
                "proxy_stiffness": 2000.0,
                "ground": True,
            },
            "contaminated_surfaces": [{
                "name": "counter", "shape": "board",
                "region": [[-0.14, -0.07, 0.0], [0.14, 0.07, 0.03]],
                "mask": 0.0,
                "tools": [{"body": "towel", "class": "cloth"}],
                "liquids": [{"particle": "coffee", "mode": "deposit"}],
            }],
        }
        ex = self._build(raw)
        w = effect(ex, "wiping")
        # Phase 1: coffee spills onto counter while puck settles gently on towel.
        for z in np.linspace(0.045, 0.042, 50):
            ex.drag_rigid("puck", [-0.11, 0.0, float(z)], LEVEL)
            ex.step()
        after_spill = w.read()["surfaces"][0]["remaining"]
        self.assertGreater(after_spill, 0.05)

        # Phase 2: drag cloth_uipc towel across the coffee stain and back.
        xs = np.concatenate([np.linspace(-0.11, 0.11, 140), np.linspace(0.11, -0.02, 80)])
        for x in xs:
            ex.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            ex.step()
        after_wipe = w.read()["surfaces"][0]["remaining"]
        print(f"WIPE_COEXIST_COMBINED after_spill={after_spill:.4f} after_wipe={after_wipe:.4f}", flush=True)
        self.assertLess(after_wipe, after_spill * 0.7)

    def test_5_checkpoint_restore_liquid_deposit_and_rinse_bit_identical(self):
        for label, raw, split, total in (
            ("deposit", _milk_spill_scene("milk"), 15, 30),
            ("rinse", _water_rinse_scene(), 20, 40),
        ):
            with self.subTest(label=label):
                live = self._build(raw, checkpoints="boundaries")
                w = effect(live, "wiping")
                for _ in range(split):
                    live.step()
                ckpt = live.capture_checkpoint()
                mid_rem = w.read()["surfaces"][0]["remaining"]
                for _ in range(total - split):
                    live.step()
                expected = live.capture_checkpoint()
                final_rem = w.read()["surfaces"][0]["remaining"]

                rev_before = w.snapshot()["surface_state"]["counter"]["revision"]
                live.restore_checkpoint(ckpt)
                self.assertEqual(w.read()["surfaces"][0]["remaining"], mid_rem)
                self.assertGreater(w.snapshot()["surface_state"]["counter"]["revision"], rev_before)
                for _ in range(total - split):
                    live.step()
                self._assert_same_checkpoint(live.capture_checkpoint(), expected)

                live.reset()
                live.restore_checkpoint(ckpt)
                self.assertEqual(w.read()["surfaces"][0]["remaining"], mid_rem)
                for _ in range(total - split):
                    live.step()
                self._assert_same_checkpoint(live.capture_checkpoint(), expected)
                self.assertEqual(w.read()["surfaces"][0]["remaining"], final_rem)

    @unittest.skipUnless(_has_uipc(), "CUDA device and pyuipc required")
    def test_6_checkpoint_restore_uipc_towel_wipe(self):
        """A towel wipe restored mid-stroke: the restore is exact, and the first replayed step stays within libuipc's
        replay noise. libuipc is not run-to-run deterministic (1e-10 m after one step, cm after 100; _uipc_replay.py),
        so the replayed wiped fraction after several steps is not compared with the straight run."""
        raw = _towel_scene()
        xs = np.linspace(-0.08, 0.08, 120)
        split, end = 60, 70
        live = self._build(raw, checkpoints="boundaries")
        w = effect(live, "wiping")
        towel = effect(live, "cloth_uipc")
        for z in np.linspace(0.045, 0.042, 30):
            live.drag_rigid("puck", [-0.08, 0.0, float(z)], LEVEL)
            live.step()
        for x in xs[:split]:
            live.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            live.step()
        ckpt = live.capture_checkpoint()
        captured = uipc_state(live, towel)
        mid_rem = w.read()["surfaces"][0]["remaining"]

        def drag(x):
            live.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            live.step()

        drag(xs[split])
        straight = towel.positions.copy()
        for x in xs[split + 1:end]:
            drag(x)
        final_rem = w.read()["surfaces"][0]["remaining"]
        self.assertLess(final_rem, mid_rem - 0.02)

        rev_before = w.snapshot()["surface_state"]["stain"]["revision"]
        replays = []
        for i in range(REPLAYS):
            live.restore_checkpoint(ckpt)
            self.assertEqual(restore_differences(live, towel, captured), [])
            self.assertEqual(w.read()["surfaces"][0]["remaining"], mid_rem)
            if i == 0:
                self.assertGreater(w.snapshot()["surface_state"]["stain"]["revision"], rev_before)
                self.assertEqual(checkpoint_differences(live.capture_checkpoint(), ckpt), [])
            drag(xs[split])
            replays.append(towel.positions.copy())
        error, noise = replay_spread(straight, replays)
        print(f"WIPE_COEXIST_CKPT_UIPC mid={mid_rem:.4f} final={final_rem:.4f} first_step_err={error:.3e} "
              f"replay_noise={noise:.3e}", flush=True)
        self.assertLessEqual(error, replay_bound(noise))

    def test_7_milk_on_wood_is_absorbed_as_stain_grows(self):
        raw = _milk_spill_scene(material="milk")
        raw["contaminated_surfaces"][0]["absorbency"] = 1.0
        raw["contaminated_surfaces"][0]["liquids"][0]["rate"] = 1500.0
        ex = self._build(raw)
        w = effect(ex, "wiping")
        snap0 = ex.snapshot()
        init_active = snap0["particle_regions"]["spill"]["active"]
        init_emitted = snap0["particle_regions"]["spill"]["lifecycle"]["emitted_ml"]
        self.assertGreater(init_active, 200)

        for _ in range(55):
            ex.step()
        snap = ex.snapshot()
        row = snap["particle_regions"]["spill"]
        lc = row["lifecycle"]
        rem_stain = w.read()["surfaces"][0]["remaining"]
        field = next(iter(w.fields.values()))
        max_mask = float(field.mask.max())
        print(
            f"WIPE_LC_WOOD active={init_active}->{row['active']} absorbed_stain={lc['absorbed_stain_ml']:.3f}mL "
            f"active_ml={lc['active_ml']:.3f}mL emitted={lc['emitted_ml']:.3f}mL stain_rem={rem_stain:.4f} max={max_mask:.3f}",
            flush=True,
        )
        self.assertLess(row["active"], int(0.6 * init_active))
        self.assertGreater(lc["absorbed_stain_ml"], 0.3 * init_emitted)
        self.assertGreater(max_mask, 0.8)
        self.assertAlmostEqual(lc["active_ml"] + lc["absorbed_stain_ml"], lc["emitted_ml"], delta=1.0e-3)

    def test_8_water_on_tile_stays_as_puddle(self):
        # Impermeable glazed tile (absorbency=0.0): zero absorption, 100% puddle stays.
        raw0 = _milk_spill_scene(material="water")
        raw0["contaminated_surfaces"][0]["absorbency"] = 0.0
        ex0 = self._build(raw0)
        snap0_start = ex0.snapshot()
        init_n = snap0_start["particle_regions"]["spill"]["active"]
        for _ in range(45):
            ex0.step()
        snap0 = ex0.snapshot()
        lc0 = snap0["particle_regions"]["spill"]["lifecycle"]
        w0 = effect(ex0, "wiping")
        max0 = float(next(iter(w0.fields.values())).mask.max())

        # Very low absorbency glazed tile (absorbency=0.01): saturates quickly, >85% puddle stays.
        raw1 = _milk_spill_scene(material="water")
        raw1["contaminated_surfaces"][0]["absorbency"] = 0.01
        ex1 = self._build(raw1)
        for _ in range(55):
            ex1.step()
        snap1 = ex1.snapshot()
        lc1 = snap1["particle_regions"]["spill"]["lifecycle"]
        print(
            f"WIPE_LC_TILE abs0: active={snap0['particle_regions']['spill']['active']}/{init_n} stain={lc0['absorbed_stain_ml']:.4f}mL max={max0:.4f}; "
            f"abs0.01: active_ml={lc1['active_ml']:.3f}/{lc1['emitted_ml']:.3f}mL stain={lc1['absorbed_stain_ml']:.3f}mL",
            flush=True,
        )
        self.assertEqual(snap0["particle_regions"]["spill"]["active"], init_n)
        self.assertAlmostEqual(lc0["absorbed_stain_ml"], 0.0, delta=1.0e-6)
        self.assertAlmostEqual(max0, 0.0, delta=1.0e-6)
        self.assertGreater(lc1["active_ml"], 0.85 * lc1["emitted_ml"])
        self.assertAlmostEqual(lc1["active_ml"] + lc1["absorbed_stain_ml"], lc1["emitted_ml"], delta=1.0e-3)

    @unittest.skipUnless(_has_uipc(), "CUDA device and pyuipc required")
    def test_9_uipc_towel_absorbs_spill_up_to_capacity(self):
        from ars.base.tasks.definition import Goal
        from ars.base.tasks.goals import GoalEvaluator
        cap_ml = 1.5
        raw = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 120.0, "substeps": 4, "solver_iterations": 20,
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.22, 0.15, 0.01], "friction": 0.5}],
            "bodies": [{"name": "puck", "position": [-0.07, 0.0, 0.045],
                        "half_extents": [0.035, 0.035, 0.02], "density": 4000.0, "friction": 0.8}],
            "cloth_uipc": {
                "cloths": [{"name": "towel", "size": [0.08, 0.08], "cells": [6, 6],
                            "position": [-0.11, -0.04, 0.022], "fabric": "cotton"}],
                "colliders": [{"body": "world", "shapes": ["board"], "friction": 0.3},
                              {"body": "puck", "friction": 0.9}],
                "proxy_stiffness": 2000.0,
                "ground": True,
            },
            "particles": [{
                "name": "coffee", "material": "milk", "color": [0.14, 0.06, 0.02], "spacing_m": 0.005,
                "fill": {"region": [[-0.01, -0.02, 0.025], [0.04, 0.02, 0.048]], "volume_ml": 5.0},
            }],
            "particle_options": {
                "sinks": [{"name": "towel_sink", "kind": "absorb", "body": "towel",
                           "capacity_ml": cap_ml, "rate": 12.0, "contact_radius_m": 0.012}],
            },
            "contaminated_surfaces": [{
                "name": "counter", "shape": "board",
                "region": [[-0.14, -0.06, 0.0], [0.14, 0.06, 0.03]],
                "mask": 0.0, "absorbency": 0.0,
                "tools": [{"body": "towel", "class": "cloth"}],
                "liquids": [{"particle": "coffee", "mode": "deposit"}],
            }],
        }
        ex = self._build(raw)
        # Let coffee settle while puck holds towel aside, then sweep towel across puddle.
        for z in np.linspace(0.045, 0.042, 35):
            ex.drag_rigid("puck", [-0.07, 0.0, float(z)], LEVEL)
            ex.step()
        for x in np.linspace(-0.07, 0.05, 110):
            ex.drag_rigid("puck", [float(x), 0.0, 0.042], LEVEL)
            ex.step()
        snap = ex.snapshot()
        sink = snap["particle_sinks"]["towel_sink"]
        lc = snap["particle_regions"]["coffee"]["lifecycle"]
        goal = Goal.parse({"kind": "liquid_volume", "subject": "coffee", "container": "@absorbed:towel",
                           "lower": 1.35, "upper": cap_ml + 0.01})
        verdict = GoalEvaluator(goal)(snap)
        print(
            f"WIPE_LC_TOWEL absorbed={sink['absorbed_ml']:.4f}/{sink['capacity_ml']}mL fill={sink['fill_fraction']:.4f} "
            f"active_ml={lc['active_ml']:.3f}mL emitted={lc['emitted_ml']:.3f}mL goal={verdict.success}",
            flush=True,
        )
        self.assertGreaterEqual(sink["absorbed_ml"], 1.35)
        self.assertLessEqual(sink["absorbed_ml"], cap_ml + 1.0e-3)
        self.assertAlmostEqual(lc["absorbed_by"]["towel"], sink["absorbed_ml"], delta=1.0e-4)
        self.assertAlmostEqual(lc["active_ml"] + lc["absorbed_sinks_ml"], lc["emitted_ml"], delta=1.0e-3)
        self.assertTrue(verdict.success)

    def test_10_drain_emitter_and_evaporation(self):
        # Part A: emitter pouring onto a drain sink; emitter.emitted_ml stays monotonic and exact.
        raw_drain = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
            "bodies": [],
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.20, 0.15, 0.01], "friction": 0.4}],
            "particles": [{
                "name": "water", "material": "water",
                "fill": {"volume_ml": 20.0, "emitter": {"pos": [0.0, 0.0, 0.06], "radius_m": 0.008, "flow_ml_s": 40.0}},
            }],
            "particle_options": {
                "sinks": [{"name": "floor_drain", "kind": "drain", "region": [[-0.08, -0.08, 0.015], [0.08, 0.08, 0.032]]}],
            },
        }
        ex_d = self._build(raw_drain)
        prev_emitted = 0.0
        for _ in range(35):
            ex_d.step()
            s = ex_d.snapshot()
            em = s["particle_regions"]["water"]["emitter"]["emitted_ml"]
            self.assertGreaterEqual(em, prev_emitted - 1.0e-9)
            prev_emitted = em
        snap_d = ex_d.snapshot()
        row_d = snap_d["particle_regions"]["water"]
        lc_d = row_d["lifecycle"]
        print(
            f"WIPE_LC_DRAIN emitted={lc_d['emitted_ml']:.3f}mL active={lc_d['active_ml']:.3f}mL "
            f"drained={lc_d['drained_ml']:.3f}mL emitter_emitted={row_d['emitter']['emitted_ml']:.3f}mL",
            flush=True,
        )
        self.assertGreater(lc_d["drained_ml"], 2.0)
        self.assertAlmostEqual(row_d["emitter"]["emitted_ml"], lc_d["emitted_ml"], delta=1.0e-4)
        self.assertAlmostEqual(lc_d["active_ml"] + lc_d["drained_ml"], lc_d["emitted_ml"], delta=1.0e-3)

        # Part B: age-based evaporation (max_age_s=0.14 s).
        raw_evap = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
            "bodies": [],
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.20, 0.15, 0.01], "friction": 0.4}],
            "particles": [{
                "name": "mist", "material": "water", "max_age_s": 0.14,
                "fill": {"region": [[-0.02, -0.02, 0.03], [0.02, 0.02, 0.06]], "volume_ml": 5.0},
            }],
        }
        ex_e = self._build(raw_evap)
        for _ in range(4):  # t = 0.08 s < 0.14 s -> still active
            ex_e.step()
        s_mid = ex_e.snapshot()["particle_regions"]["mist"]
        self.assertGreater(s_mid["active"], 0)
        self.assertAlmostEqual(s_mid["lifecycle"]["evaporated_ml"], 0.0, delta=1.0e-6)
        for _ in range(5):  # t = 0.18 s > 0.14 s -> all expired
            ex_e.step()
        s_end = ex_e.snapshot()["particle_regions"]["mist"]
        lc_e = s_end["lifecycle"]
        print(
            f"WIPE_LC_EVAP mid_active={s_mid['active']} end_active={s_end['active']} "
            f"evaporated={lc_e['evaporated_ml']:.3f}/{lc_e['emitted_ml']:.3f}mL",
            flush=True,
        )
        self.assertEqual(s_end["active"], 0)
        self.assertAlmostEqual(lc_e["evaporated_ml"], lc_e["emitted_ml"], delta=1.0e-3)

    def test_11_checkpoint_mid_absorb_bit_identical(self):
        from ars.world.physics.core.render_export import RecordedPoses
        raw = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
            "bodies": [],
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.20, 0.15, 0.01], "friction": 0.5}],
            "particles": [{
                "name": "milk", "material": "milk", "max_age_s": 0.38,
                "fill": {"region": [[-0.025, -0.025, 0.025], [0.025, 0.025, 0.055]], "volume_ml": 12.0},
            }],
            "particle_options": {
                "sinks": [
                    {"name": "sponge_pad", "kind": "absorb", "region": [[0.005, -0.03, 0.019], [0.04, 0.03, 0.035]],
                     "capacity_ml": 1.2, "rate": 6.0},
                    {"name": "edge_drain", "kind": "drain", "region": [[-0.04, -0.03, 0.019], [-0.015, 0.03, 0.035]]},
                ],
            },
            "contaminated_surfaces": [{
                "name": "counter", "shape": "board",
                "region": [[-0.10, -0.10, 0.0], [0.10, 0.10, 0.03]],
                "mask": 0.0, "absorbency": 1.0,
                "tools": [],
                "liquids": [{"particle": "milk", "mode": "deposit", "rate": 600.0}],
            }],
        }
        split, total = 12, 30
        live = self._build(raw, checkpoints="boundaries")
        for _ in range(split):
            live.step()
        ckpt = live.capture_checkpoint()
        mid_snap = live.snapshot()
        mid_lc = mid_snap["particle_regions"]["milk"]["lifecycle"]
        self.assertGreater(mid_lc["absorbed_stain_ml"], 0.05)
        self.assertGreater(mid_lc["absorbed_sinks_ml"], 0.05)
        self.assertGreater(mid_lc["drained_ml"], 0.05)
        self.assertGreater(mid_snap["particle_regions"]["milk"]["active"], 0)

        for _ in range(total - split):
            live.step()
        expected = live.capture_checkpoint()
        exp_snap = live.snapshot()
        exp_lc = exp_snap["particle_regions"]["milk"]["lifecycle"]
        self.assertGreater(exp_lc["evaporated_ml"], 0.0)

        # Live restore -> bitwise identical checkpoint (flags, age, rem, tallies, stain mask/color/absorbed_vol)
        live.restore_checkpoint(ckpt)
        for _ in range(total - split):
            live.step()
        self._assert_same_checkpoint(live.capture_checkpoint(), expected)

        # Reset + restore -> bitwise identical checkpoint
        live.reset()
        live.restore_checkpoint(ckpt)
        for _ in range(total - split):
            live.step()
        self._assert_same_checkpoint(live.capture_checkpoint(), expected)

        # Replay via RecordedPoses restores exact particle_flags
        poses = RecordedPoses(live)
        poses.set(mid_snap["body_q"], mid_snap["particle_q"], particle_flags=mid_snap["particle_flags"])
        np.testing.assert_array_equal(live.model.particle_flags.numpy(), np.asarray(mid_snap["particle_flags"], dtype=np.int32))
        print(
            f"WIPE_LC_CKPT mid_active={mid_snap['particle_regions']['milk']['active']} "
            f"end_stain={exp_lc['absorbed_stain_ml']:.3f} sink={exp_lc['absorbed_sinks_ml']:.3f} "
            f"drain={exp_lc['drained_ml']:.3f} evap={exp_lc['evaporated_ml']:.3f} BIT_IDENTICAL",
            flush=True,
        )

    def test_12_volume_conservation_over_all_sinks(self):
        raw = {
            "schema_version": 1, "solver": "mujoco", "control_hz": 50.0, "substeps": 8,
            "bodies": [],
            "statics": [{"name": "board", "kind": "box", "position": [0.0, 0.0, 0.01],
                         "half_extents": [0.20, 0.15, 0.01], "friction": 0.5}],
            "particles": [{
                "name": "coffee", "material": "milk", "max_age_s": 0.36,
                "fill": {"region": [[-0.03, -0.03, 0.025], [0.03, 0.03, 0.055]], "volume_ml": 15.0},
            }],
            "particle_options": {
                "sinks": [
                    {"name": "pad", "kind": "absorb", "region": [[0.01, -0.04, 0.019], [0.05, 0.04, 0.035]],
                     "capacity_ml": 1.5, "rate": 8.0},
                    {"name": "drain", "kind": "drain", "region": [[-0.05, -0.04, 0.019], [-0.015, 0.04, 0.035]]},
                ],
            },
            "contaminated_surfaces": [{
                "name": "counter", "shape": "board",
                "region": [[-0.10, -0.10, 0.0], [0.10, 0.10, 0.03]],
                "mask": 0.0, "absorbency": 1.0,
                "tools": [],
                "liquids": [{"particle": "coffee", "mode": "deposit", "rate": 500.0}],
            }],
        }
        ex = self._build(raw)
        max_err = 0.0
        for step in range(1, 30):
            ex.step()
            if step in (4, 10, 15, 20, 29):
                lc = ex.snapshot()["particle_regions"]["coffee"]["lifecycle"]
                total = lc["active_ml"] + lc["absorbed_stain_ml"] + lc["absorbed_sinks_ml"] + lc["evaporated_ml"] + lc["drained_ml"]
                err = abs(total - lc["emitted_ml"])
                max_err = max(max_err, err)
                self.assertLess(err, 1.0e-3, f"step {step}: {lc}")
        lc = ex.snapshot()["particle_regions"]["coffee"]["lifecycle"]
        print(
            f"WIPE_LC_CONSERVE emitted={lc['emitted_ml']:.4f} active={lc['active_ml']:.4f} "
            f"stain={lc['absorbed_stain_ml']:.4f} sinks={lc['absorbed_sinks_ml']:.4f} "
            f"drain={lc['drained_ml']:.4f} evap={lc['evaporated_ml']:.4f} max_err={max_err:.6f}mL",
            flush=True,
        )
        self.assertGreater(lc["absorbed_stain_ml"], 0.1)
        self.assertGreater(lc["absorbed_sinks_ml"], 0.1)
        self.assertGreater(lc["drained_ml"], 0.1)
        self.assertGreater(lc["evaporated_ml"], 0.1)
        self.assertEqual(ex.snapshot()["particle_regions"]["coffee"]["active"], 0)


if __name__ == "__main__":
    unittest.main()
