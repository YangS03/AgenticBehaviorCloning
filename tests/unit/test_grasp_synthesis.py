"""Unit tests for general dexterous grasp synthesis (ars.world.robots.grasp)."""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ars.base.contracts.protocol.commands import Command
from ars.world.robots.grasp import (
    GraspConstraints,
    clear_memory_cache,
    extract_object_geometry,
    ferrari_canny_epsilon,
    gravity_wrench_margin,
    introspect_hand,
    synthesize_grasps,
)
from ars.world.robots.grasp.seeds import _pinch_seeds

ROOT = Path(__file__).resolve().parents[2]


def _load_pack(rel: str) -> tuple[mujoco.MjModel, dict, str]:
    pack = ROOT / rel
    manifest = json.loads((pack / "manifest.json").read_text(encoding="utf-8"))
    semantics = json.loads((pack / "semantics.json").read_text(encoding="utf-8"))
    xml_path = str(pack / manifest["entry"])
    return mujoco.MjModel.from_xml_path(xml_path), semantics, xml_path


def _cylinder_object(pos=(0.0, 0.0, 0.05), radius=0.026, half_h=0.05, mass=0.15):
    xml = (
        f'<mujoco><worldbody><body name="cyl" pos="{pos[0]} {pos[1]} {pos[2]}">'
        f'<freejoint/><geom type="cylinder" size="{radius} {half_h}" mass="{mass}" '
        f'friction="0.8 0.005 0.001"/></body></worldbody></mujoco>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return extract_object_geometry(m, d, "cyl")


def _box_object(pos=(0.0, 0.0, 0.032)):
    xml = (
        f'<mujoco><worldbody><body name="box" pos="{pos[0]} {pos[1]} {pos[2]}">'
        f'<freejoint/><geom type="box" size="0.028 0.032 0.032" mass="0.18" '
        f'friction="0.8 0.005 0.001"/></body></worldbody></mujoco>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return extract_object_geometry(m, d, "box")


def _bulb_object(pos=(0.0, 0.0, 0.03)):
    """45 g bulb lying on its side: glass sphere + screw base made of a core and 36 thin helical thread slivers
    (separate convex mesh geoms, as a real thread is modelled), so the object has many thin parts."""
    meshes, geoms = [], []
    pitch, r_in, r_out, seg = 0.0036, 0.0112, 0.0132, 12
    for k in range(3 * seg):
        a0, a1 = 2 * np.pi * k / seg, 2 * np.pi * (k + 1) / seg
        z0, z1 = 0.005 + pitch * k / seg, 0.005 + pitch * (k + 1) / seg
        verts = []
        for a, z in ((a0, z0), (a1, z1)):
            for r in (r_in, r_out):
                for dz in (0.0, 0.0012):
                    verts += [r * np.cos(a), r * np.sin(a), z + dz]
        meshes.append(f'<mesh name="t{k}" vertex="{" ".join(f"{v:.6f}" for v in verts)}"/>')
        geoms.append(f'<geom type="mesh" mesh="t{k}" mass="0.0005"/>')
    xml = (
        f'<mujoco><asset>{"".join(meshes)}</asset><worldbody>'
        f'<body name="bulb" pos="{pos[0]} {pos[1]} {pos[2]}" quat="0.7071068 0 0.7071068 0"><freejoint/>'
        f'<geom type="cylinder" size="0.0112 0.009" pos="0 0 0.011" mass="0.01" friction="0.8 0.005 0.001"/>'
        f'<geom type="sphere" size="0.03" pos="0 0 0.058" mass="0.017" friction="0.8 0.005 0.001"/>'
        f'{"".join(geoms)}</body></worldbody></mujoco>'
    )
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return extract_object_geometry(m, d, "bulb")


class ThinPartGraspTests(unittest.TestCase):
    """Objects made of many thin convex parts (a screw thread) must not read as penetrated from far away."""

    def setUp(self):
        clear_memory_cache()

    def test_thin_mesh_part_signed_distance_is_positive_away_from_the_object(self):
        obj = _bulb_object()
        far = obj.com_world + np.array([[0.0, 0.0, 0.15], [0.0, 0.15, 0.0], [0.15, 0.0, 0.0], [-0.15, 0.0, 0.0]])
        self.assertTrue(np.all(obj.signed_distance_world(far) > 0.05), obj.signed_distance_world(far))
        self.assertLess(float(obj.signed_distance_world(obj.com_world[None, :])[0]), 0.0)

    def test_leap_finds_candidates_for_a_bulb_with_a_thread(self):
        model, sem, xml = _load_pack("content/robots/hands/leap-hand-right")
        for constraints in ({}, {"approach_direction": [0.0, 0.0, -1.0]}):
            res = synthesize_grasps(model, sem, _bulb_object(), hand_model_xml=xml,
                                    constraints={**constraints, "num_candidates": 2, "sim_verify": False, "use_cache": False})
            self.assertGreaterEqual(len(res["candidates"]), 1, res.get("reason"))
            self.assertNotIn("reason", res)
            self.assertGreater(res["search"]["analytic_pool"], 0)

    def test_no_candidate_always_has_a_reason(self):
        model, sem, xml = _load_pack("content/robots/hands/leap-hand-right")
        obj = _box_object()
        res = synthesize_grasps(model, sem, obj, hand_model_xml=xml, constraints={
            "keep_out": [{"center": [0.0, 0.0, 0.03], "radius": 0.5}], "sim_verify": False, "use_cache": False})
        self.assertEqual(res["candidates"], [])
        self.assertIn("keep_out", res["reason"])


class GraspMetricsTests(unittest.TestCase):
    def test_antipodal_tetrahedron_has_positive_force_closure_and_gravity_margin(self):
        # Four opposing contacts around a 4 cm sphere centered at origin.
        r = 0.04
        pts = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0.01], [0, -r, -0.01]], dtype=float)
        nrms = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        com = np.zeros(3)
        is_fc, eps = ferrari_canny_epsilon(pts, nrms, com, friction=0.7, characteristic_radius_m=r)
        self.assertTrue(is_fc)
        self.assertGreater(eps, 0.02)
        margin_n, factor = gravity_wrench_margin(pts, nrms, com, mass_kg=0.2, friction=0.7, max_finger_force_n=10.0)
        self.assertGreater(margin_n, 0.0)
        self.assertGreater(factor, 1.5)

    def test_single_sided_contacts_fail_force_closure(self):
        # All contacts on +Z face with +Z outward normals cannot achieve force closure.
        pts = np.array([[0.01, 0.01, 0.04], [-0.01, 0.01, 0.04], [0.0, -0.01, 0.04]], dtype=float)
        nrms = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=float)
        is_fc, eps = ferrari_canny_epsilon(pts, nrms, np.zeros(3), friction=0.6, characteristic_radius_m=0.04)
        self.assertFalse(is_fc)
        self.assertLessEqual(eps, 1e-6)


class HandIntrospectionTests(unittest.TestCase):
    def test_introspect_all_hand_families(self):
        packs = [
            ("content/robots/hands/leap-hand-right", 4, False),
            ("content/robots/hands/wonik-allegro-right", 4, False),
            ("content/robots/hands/shadow-hand-e-right", 5, False),
            ("content/robots/hands/shadow-dexee", 3, False),
            ("content/robots/hands/tetheria-aero-hand-open-right", 5, False),
            ("content/robots/humanoids/unitree-g1-inspire-ftp", 5, True),
        ]
        for rel, expected_fingers, has_arm in packs:
            pack_dir = ROOT / rel
            if not pack_dir.exists():
                continue
            with self.subTest(pack=rel):
                model, sem, xml = _load_pack(rel)
                spec = introspect_hand(model, sem, model_xml=xml)
                self.assertEqual(len(spec.fingers), expected_fingers)
                self.assertGreater(spec.hand_span_m, 0.05)
                self.assertGreater(spec.cage_radius_m, 0.01)
                self.assertAlmostEqual(float(np.linalg.norm(spec.palm_normal_palm)), 1.0, places=4)
                if has_arm:
                    self.assertIsNotNone(spec.attached_arm_tcp)
                    self.assertGreater(len(spec.arm_joints), 0)
                else:
                    self.assertIsNone(spec.attached_arm_tcp)


class GraspSynthesisTests(unittest.TestCase):
    def setUp(self):
        clear_memory_cache()

    def test_pinch_lays_the_fingers_out_uncrossed_on_a_right_hand_and_its_mirror_image(self):
        model, semantics, xml = _load_pack("content/robots/hands/wonik-allegro-right")
        right = introspect_hand(model, semantics, model_xml=xml)
        flip = np.array([1.0, -1.0, 1.0])
        vectors = ("workspace_center_palm", "close_dir_palm", "open_tip_palm", "cage_tip_palm", "closed_tip_palm")
        left = replace(right, palm_normal_palm=right.palm_normal_palm * flip, fingers=tuple(
            replace(f, **{k: tuple(np.asarray(getattr(f, k)) * flip) for k in vectors}) for f in right.fingers))
        obj = _cylinder_object(radius=0.0195)
        for side, hand in (("right", right), ("left", left)):
            upright = [seed for seed in _pinch_seeds(hand, hand.fingers, obj, GraspConstraints()) if seed[3].startswith("pinch_0_")]
            self.assertTrue(upright, side)
            others = [f for f in hand.fingers if not f.is_opposable]
            thumb = next(f.name for f in hand.fingers if f.is_opposable)
            for _, palm_mat, _, tag, contacts in upright:
                across = np.cross([0.0, 0.0, 1.0], contacts[thumb][1])  # horizontal, beside the pinch line
                tips = [float(palm_mat @ np.asarray(f.cage_tip_palm) @ across) for f in others]
                points = [float(contacts[f.name][0] @ across) for f in others]
                self.assertEqual(np.argsort(tips).tolist(), np.argsort(points).tolist(), (side, tag))

    def test_synthesize_allegro_cylinder_sim_verified_and_l1_fields(self):
        model, sem, xml = _load_pack("content/robots/hands/wonik-allegro-right")
        obj = _cylinder_object()
        res = synthesize_grasps(
            model,
            sem,
            obj,
            hand_model_xml=xml,
            robot_instance="allegro_0",
            constraints={"num_candidates": 3, "sim_verify": True, "use_cache": False},
        )
        self.assertEqual(res["object"], "cyl")
        self.assertEqual(res["robot"], "allegro_0")
        self.assertFalse(res["cache_hit"])
        self.assertGreaterEqual(len(res["candidates"]), 1)
        top = res["candidates"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(len(top["wrist_pose"]), 7)
        self.assertEqual(len(top["wrist_pose_in_base"]), 7)
        self.assertEqual(len(top["pregrasp_wrist_pose"]), 7)
        # Layer 1 integration fields: fingertip targets & per-finger joint/actuator targets.
        self.assertGreaterEqual(len(top["fingertip_targets"]), 2)
        self.assertGreaterEqual(len(top["per_finger_joints"]), 2)
        self.assertGreaterEqual(len(top["per_finger_actuators"]), 2)
        for ft in top["fingertip_targets"].values():
            self.assertEqual(len(ft["point"]), 3)
            self.assertEqual(len(ft["normal"]), 3)
            self.assertEqual(len(ft["pregrasp_point"]), 3)
        # Quality & sim check fields.
        self.assertIn("force_closure_epsilon", top["quality"])
        self.assertIn("wrench_margin_gravity_n", top["quality"])
        self.assertIn("penetration_m", top["quality"])
        self.assertTrue(top["sim_check"]["checked"])
        self.assertTrue(top["sim_check"]["passed"], f"top candidate failed sim_check: {top['sim_check']}")
        self.assertGreater(top["sim_check"]["lift_m"], 0.055)

    def test_constraints_fingers_approach_keep_out_and_max_force(self):
        model, sem, xml = _load_pack("content/robots/hands/leap-hand-right")
        obj = _box_object()
        keep_center = [0.0, 0.0, 0.064]  # keep-out sphere on top face
        res = synthesize_grasps(
            model,
            sem,
            obj,
            hand_model_xml=xml,
            constraints={
                "fingers": ["thumb", "index", "middle"],
                "approach_direction": [1.0, 0.0, -0.2],
                "keep_out": [{"center": keep_center, "radius": 0.02}],
                "max_force": 8.0,
                "num_candidates": 2,
                "sim_verify": False,
                "use_cache": False,
            },
        )
        self.assertEqual(res["fingers_used"], ["thumb", "index", "middle"])
        self.assertGreaterEqual(len(res["candidates"]), 1)
        top = res["candidates"][0]
        self.assertEqual(set(top["contacts"].keys()), {"thumb", "index", "middle"})
        # Verify no contact lies inside the keep-out sphere.
        for cdata in top["contacts"].values():
            dist = float(np.linalg.norm(np.asarray(cdata["point"]) - np.asarray(keep_center)))
            self.assertGreater(dist, 0.019)

    def test_hash_cache_hits_and_transforms_on_object_move(self):
        model, sem, xml = _load_pack("content/robots/hands/wonik-allegro-right")
        with tempfile.TemporaryDirectory() as tmp:
            old_cache = os.environ.get("ARS_CACHE_ROOT")
            os.environ["ARS_CACHE_ROOT"] = tmp
            try:
                clear_memory_cache()
                obj1 = _cylinder_object(pos=(0.0, 0.0, 0.05))
                res1 = synthesize_grasps(
                    model, sem, obj1, hand_model_xml=xml,
                    constraints={"num_candidates": 2, "sim_verify": False, "use_cache": True},
                )
                self.assertFalse(res1["cache_hit"])
                # Move the exact same cylinder +0.35 m along X and +0.20 m along Y.
                obj2 = _cylinder_object(pos=(0.35, 0.20, 0.05))
                res2 = synthesize_grasps(
                    model, sem, obj2, hand_model_xml=xml,
                    constraints={"num_candidates": 2, "sim_verify": False, "use_cache": True},
                )
                self.assertTrue(res2["cache_hit"])
                self.assertEqual(res1["cache_key"], res2["cache_key"])
                p1 = np.asarray(res1["candidates"][0]["wrist_pose"][:3])
                p2 = np.asarray(res2["candidates"][0]["wrist_pose"][:3])
                np.testing.assert_allclose(p2 - p1, [0.35, 0.20, 0.0], atol=1e-4)
            finally:
                if old_cache is None:
                    os.environ.pop("ARS_CACHE_ROOT", None)
                else:
                    os.environ["ARS_CACHE_ROOT"] = old_cache

    def test_protocol_command_validation(self):
        cmd = Command.from_dict(
            {
                "schema": "ars.command.v2",
                "request_id": "req-1",
                "generation": 1,
                "name": "grasp_synthesize",
                "payload": {
                    "object": "mug",
                    "robot": "hand_0",
                    "fingers": ["thumb", "index", "middle"],
                    "approach_direction": [0.0, 0.0, -1.0],
                    "keep_out": [{"center": [0.0, 0.0, 0.1], "radius": 0.02}],
                    "max_force": 10.0,
                    "num_candidates": 4,
                    "sim_verify": True,
                    "use_cache": True,
                },
            }
        )
        self.assertEqual(cmd.name, "grasp_synthesize")
        with self.assertRaises(ValueError):
            Command.from_dict(
                {
                    "schema": "ars.command.v2",
                    "request_id": "req-2",
                    "generation": 1,
                    "name": "grasp_synthesize",
                    "payload": {"object": ""},
                }
            )


if __name__ == "__main__":
    unittest.main()
