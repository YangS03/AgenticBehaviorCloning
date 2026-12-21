"""Unit tests for general volumetric SDF cavity colliders and OpeningExitTracker (CPU-runnable)."""
from __future__ import annotations

import math
import os
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from ars.world.assets.collision.vessel import (
    build_cavity_collider,
    detect_cavity_openings,
    pouring_vessel_collider,
)
from ars.world.physics.core.particles.vessel import OpeningExitTracker


def _revolve_shell(
    r_z: list[tuple[float, float]],
    *,
    n_theta: int = 48,
    wall_t: float = 0.002,
    spout_bulge: float = 0.0,
    double_walled: bool = True,
) -> trimesh.Trimesh:
    """Build a thin-walled vessel of revolution (optionally single-walled / non-watertight, optional V-spout)."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    n_prof = len(r_z)
    outer_rings = []
    for k, (r0, z0) in enumerate(r_z):
        frac = k / max(1, n_prof - 1)
        pts = []
        for th in thetas:
            r = r0
            z = z0
            if spout_bulge > 0.0 and frac > 0.55:
                ang_w = max(0.0, math.cos(th)) ** 6
                h_w = (frac - 0.55) / 0.45
                r += spout_bulge * h_w * ang_w
                z += 0.35 * spout_bulge * h_w * ang_w
            pts.append([r * math.cos(th), r * math.sin(th), z])
        outer_rings.append(pts)
    outer_rings = np.asarray(outer_rings, dtype=np.float64)  # (n_prof, n_theta, 3)

    if not double_walled:
        # Open single-walled surface (non-watertight) with flat bottom cap and open top mouth.
        verts = outer_rings.reshape(-1, 3)
        center_bot = np.array([[0.0, 0.0, r_z[0][1]]], dtype=np.float64)
        bot_idx = len(verts)
        verts = np.vstack([verts, center_bot])
        faces = []
        for k in range(n_prof - 1):
            for j in range(n_theta):
                jn = (j + 1) % n_theta
                a = k * n_theta + j
                b = k * n_theta + jn
                c = (k + 1) * n_theta + jn
                d = (k + 1) * n_theta + j
                faces.append([a, b, c])
                faces.append([a, c, d])
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            faces.append([bot_idx, jn, j])
        return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int32), process=False)

    inner_rings = []
    for k, (r0, z0) in enumerate(r_z):
        frac = k / max(1, n_prof - 1)
        pts = []
        for th in thetas:
            r = max(0.004, r0 - wall_t)
            z = max(r_z[0][1] + wall_t, z0)
            if spout_bulge > 0.0 and frac > 0.55:
                ang_w = max(0.0, math.cos(th)) ** 6
                h_w = (frac - 0.55) / 0.45
                r += spout_bulge * h_w * ang_w
                z += 0.35 * spout_bulge * h_w * ang_w
            pts.append([r * math.cos(th), r * math.sin(th), z])
        inner_rings.append(pts)
    inner_rings = np.asarray(inner_rings, dtype=np.float64)

    n_o = n_prof * n_theta
    verts = np.vstack([
        outer_rings.reshape(-1, 3),
        inner_rings.reshape(-1, 3),
        [[0.0, 0.0, r_z[0][1]], [0.0, 0.0, r_z[0][1] + wall_t]],
    ])
    ob_idx = 2 * n_o
    ib_idx = 2 * n_o + 1
    faces = []
    # Outer wall
    for k in range(n_prof - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a, b = k * n_theta + j, k * n_theta + jn
            c, d = (k + 1) * n_theta + jn, (k + 1) * n_theta + j
            faces.extend([[a, b, c], [a, c, d]])
    # Inner wall (reversed winding)
    for k in range(n_prof - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a, b = n_o + k * n_theta + j, n_o + k * n_theta + jn
            c, d = n_o + (k + 1) * n_theta + jn, n_o + (k + 1) * n_theta + j
            faces.extend([[a, c, b], [a, d, c]])
    # Top rim bridge
    top_o = (n_prof - 1) * n_theta
    top_i = n_o + (n_prof - 1) * n_theta
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        faces.extend([[top_o + j, top_o + jn, top_i + jn], [top_o + j, top_i + jn, top_i + j]])
    # Bottom caps
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        faces.append([ob_idx, jn, j])
        faces.append([ib_idx, n_o + j, n_o + jn])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int32), process=True)


def _make_pitcher_with_handle() -> trimesh.Trimesh:
    profile = [(0.042, 0.0), (0.042, 0.03), (0.040, 0.065), (0.041, 0.10)]
    body = _revolve_shell(profile, n_theta=48, wall_t=0.002, spout_bulge=0.012, double_walled=True)
    # Attach a solid C-handle loop on the -X side (stays attached, never stripped).
    parts = [body]
    segs = [
        ([-0.042, 0.0, 0.082], [-0.068, 0.0, 0.082]),
        ([-0.068, 0.0, 0.082], [-0.068, 0.0, 0.025]),
        ([-0.068, 0.0, 0.025], [-0.042, 0.0, 0.025]),
    ]
    for p0, p1 in segs:
        p0, p1 = np.asarray(p0), np.asarray(p1)
        mid = 0.5 * (p0 + p1)
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        box = trimesh.creation.box(extents=[length + 0.008 if abs(vec[0]) > 1e-6 else 0.008,
                                            0.012,
                                            length + 0.008 if abs(vec[2]) > 1e-6 else 0.008])
        box.apply_translation(mid)
        parts.append(box)
    return trimesh.util.concatenate(parts)


def _make_teapot_tube_spout_and_lid() -> trimesh.Trimesh:
    """Hollow teapot body with an open side tube spout, attached C-handle, and seated lid gap."""
    # Construct via exact boolean union/difference on watertight trimesh primitives (via manifold3d)
    # so the tube spout bore cleanly connects the interior cavity to the exterior tip.
    outer_body = trimesh.creation.cylinder(radius=0.062, height=0.105, sections=48)
    outer_body.apply_translation([0.0, 0.0, 0.0525])
    inner_body = trimesh.creation.cylinder(radius=0.056, height=0.099, sections=48)
    inner_body.apply_translation([0.0, 0.0, 0.0585])

    # Angled hollow tube spout exiting at (+0.115, 0, 0.098)
    spout_dir = np.array([0.78, 0.0, 0.625])
    spout_dir /= np.linalg.norm(spout_dir)
    rot_sp = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], spout_dir)
    spout_mid = np.array([0.078, 0.0, 0.068])

    outer_spout = trimesh.creation.cylinder(radius=0.015, height=0.096, sections=32)
    outer_spout.apply_transform(rot_sp)
    outer_spout.apply_translation(spout_mid)

    inner_spout = trimesh.creation.cylinder(radius=0.0115, height=0.112, sections=32)
    inner_spout.apply_transform(rot_sp)
    inner_spout.apply_translation(spout_mid)

    # Seated lid shifted up by 14 mm (leaving a clean annular gap), supported by a rear hinge post.
    lid = trimesh.creation.cylinder(radius=0.058, height=0.010, sections=48)
    lid.apply_translation([0.0, 0.0, 0.124])
    hinge = trimesh.creation.box(extents=[0.014, 0.018, 0.030])
    hinge.apply_translation([-0.056, 0.0, 0.112])

    # Attached C-handle on -X side
    h_top = trimesh.creation.box(extents=[0.032, 0.014, 0.010])
    h_top.apply_translation([-0.074, 0.0, 0.088])
    h_side = trimesh.creation.box(extents=[0.010, 0.014, 0.064])
    h_side.apply_translation([-0.086, 0.0, 0.060])
    h_bot = trimesh.creation.box(extents=[0.032, 0.014, 0.010])
    h_bot.apply_translation([-0.074, 0.0, 0.032])

    outer_all = trimesh.boolean.union([outer_body, outer_spout, lid, hinge, h_top, h_side, h_bot], engine="manifold")
    inner_all = trimesh.boolean.union([inner_body, inner_spout], engine="manifold")
    return trimesh.boolean.difference([outer_all, inner_all], engine="manifold")


def _make_compartment_box() -> trimesh.Trimesh:
    """Rectangular 2x2 compartmentalized box with thin 3 mm walls and interior dividers."""
    L, W, H, t = 0.18, 0.14, 0.048, 0.003
    parts = [
        trimesh.creation.box(extents=[L, W, t], transform=trimesh.transformations.translation_matrix([0, 0, t / 2])),
        trimesh.creation.box(extents=[t, W, H], transform=trimesh.transformations.translation_matrix([-L / 2 + t / 2, 0, H / 2])),
        trimesh.creation.box(extents=[t, W, H], transform=trimesh.transformations.translation_matrix([L / 2 - t / 2, 0, H / 2])),
        trimesh.creation.box(extents=[L, t, H], transform=trimesh.transformations.translation_matrix([0, -W / 2 + t / 2, H / 2])),
        trimesh.creation.box(extents=[L, t, H], transform=trimesh.transformations.translation_matrix([0, W / 2 - t / 2, H / 2])),
        # Interior cross dividers splitting into 4 compartments
        trimesh.creation.box(extents=[t, W - t, H], transform=trimesh.transformations.translation_matrix([0, 0, H / 2])),
        trimesh.creation.box(extents=[L - t, t, H], transform=trimesh.transformations.translation_matrix([0, 0, H / 2])),
    ]
    return trimesh.util.concatenate(parts)


def _make_inward_decanter_non_watertight() -> trimesh.Trimesh:
    """Inward-curving wide-bellied decanter as an open single-walled (non-watertight) visual mesh."""
    profile = [
        (0.058, 0.000),
        (0.072, 0.035),
        (0.070, 0.080),
        (0.048, 0.125),
        (0.022, 0.160),
        (0.022, 0.195),
    ]
    return _revolve_shell(profile, n_theta=48, double_walled=False)


class CavityColliderUnitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = os.environ.get("ARS_TEST_DEVICE", "cpu")
        cls.pitch = 0.0028 if cls.dev == "cpu" else 0.0020
        cls.pitcher_vis = _make_pitcher_with_handle()
        cls.pitcher_col, cls.pitcher_stats = build_cavity_collider(
            cls.pitcher_vis, min_wall_m=0.0046, voxel_size_m=cls.pitch, target_faces=8000, device=cls.dev,
        )
        cls.teapot_vis = _make_teapot_tube_spout_and_lid()
        cls.teapot_col, cls.teapot_stats = build_cavity_collider(
            cls.teapot_vis, min_wall_m=0.0046, min_bore_m=0.012, voxel_size_m=cls.pitch, target_faces=10000, device=cls.dev,
        )
        cls.teapot_cav = detect_cavity_openings(
            cls.teapot_col, is_solid_collider=True, voxel_size_m=cls.pitch,
            opening_names={"spout": (0.115, 0.0, 0.098), "lid_gap": (0.04, 0.0, 0.112)},
            device=cls.dev,
        )

    def test_four_shapes_watertight_thickness_deviation_and_openings(self):
        # 1. Spouted pitcher with attached handle
        p_col, p_st = self.pitcher_col, self.pitcher_stats
        self.assertTrue(p_col.is_watertight and p_col.is_volume)
        self.assertTrue(p_st["watertight"])
        self.assertEqual(p_st["openings_count"], 1)
        self.assertGreaterEqual(p_st["min_wall_mm"], 2.8)
        self.assertLessEqual(p_st["outer_dev_mm_p50"], 2.5)
        self.assertLessEqual(p_st["opening_lip_dev_mm_p50"], 3.5)
        # Attached handle stays part of the collider (extends past -0.060 in X).
        self.assertLess(float(p_col.bounds[0, 0]), -0.060)

        # 2. Teapot with hollow tube spout, attached handle, and seated lid gap -> 2 distinct openings
        t_col, t_st = self.teapot_col, self.teapot_stats
        self.assertTrue(t_col.is_watertight and t_col.is_volume)
        self.assertEqual(t_st["openings_count"], 2)
        op_ids = {op.id for op in self.teapot_cav.openings}
        self.assertEqual(op_ids, {"spout", "lid_gap"})
        self.assertGreaterEqual(t_st["min_wall_mm"], 2.8)
        self.assertLessEqual(t_st["outer_dev_mm_p50"], 2.8)

        # 3. Rectangular 2x2 compartmentalized box -> 4 distinct openings
        box_vis = _make_compartment_box()
        b_col, b_st = build_cavity_collider(
            box_vis, min_wall_m=0.0046, voxel_size_m=self.pitch, target_faces=8000, device=self.dev,
        )
        self.assertTrue(b_col.is_watertight and b_col.is_volume)
        self.assertEqual(b_st["openings_count"], 4)
        self.assertGreaterEqual(b_st["min_wall_mm"], 2.8)
        self.assertLessEqual(b_st["outer_dev_mm_p50"], 2.5)

        # 4. Inward-curving non-watertight single-walled decanter -> watertight collider, 1 mouth opening
        dec_vis = _make_inward_decanter_non_watertight()
        self.assertFalse(dec_vis.is_watertight)
        d_col, d_st = build_cavity_collider(
            dec_vis, min_wall_m=0.0046, voxel_size_m=max(self.pitch, 0.0030), target_faces=8000, device=self.dev,
        )
        self.assertTrue(d_col.is_watertight and d_col.is_volume)
        self.assertEqual(d_st["openings_count"], 1)
        self.assertGreaterEqual(d_st["min_wall_mm"], 2.8)
        self.assertLessEqual(d_st["outer_dev_mm_p50"], 3.0)
        self.assertGreater(d_st["cavity_volume_ml"], 600.0)

    def test_rotation_invariance_no_up_axis_assumption(self):
        rot = Rotation.from_euler("xyz", [63.0, -118.0, 41.0], degrees=True)
        R = rot.as_matrix()
        t = np.array([0.17, -0.09, 0.23])
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        rot_vis = self.pitcher_vis.copy()
        rot_vis.apply_transform(T)

        c0, s0 = self.pitcher_col, self.pitcher_stats
        c1, s1 = build_cavity_collider(
            rot_vis, min_wall_m=0.0046, voxel_size_m=self.pitch, target_faces=8000, device=self.dev,
        )
        self.assertTrue(c0.is_watertight and c1.is_watertight)
        self.assertEqual(s0["openings_count"], 1)
        self.assertEqual(s1["openings_count"], 1)
        self.assertAlmostEqual(s0["cavity_volume_ml"], s1["cavity_volume_ml"], delta=0.12 * s0["cavity_volume_ml"])

        cav0 = detect_cavity_openings(c0, is_solid_collider=True, voxel_size_m=self.pitch, device=self.dev)
        cav1 = detect_cavity_openings(c1, is_solid_collider=True, voxel_size_m=self.pitch, device=self.dev)
        self.assertEqual(len(cav0.openings), 1)
        self.assertEqual(len(cav1.openings), 1)
        exp_centroid = R @ np.asarray(cav0.openings[0].centroid_m) + t
        got_centroid = np.asarray(cav1.openings[0].centroid_m)
        self.assertLess(float(np.linalg.norm(got_centroid - exp_centroid)), 0.008)
        exp_normal = R @ np.asarray(cav0.openings[0].normal)
        got_normal = np.asarray(cav1.openings[0].normal)
        self.assertGreater(float(np.dot(exp_normal, got_normal)), 0.92)

    def test_opening_exit_tracker_counts_openings_leaks_and_cling(self):
        cav = self.teapot_cav
        ops = {op.id: op for op in cav.openings}
        self.assertEqual(set(ops), {"spout", "lid_gap"})

        tracker = OpeningExitTracker(body_index=0, particle_count=5, cavity=cav)
        # Apply a non-trivial world pose to verify world->local transform handling too.
        body_rot = Rotation.from_euler("y", 35.0, degrees=True)
        body_pos = np.array([0.2, -0.1, 0.3])
        quat_xyzw = body_rot.as_quat()
        body_q = np.array([[body_pos[0], body_pos[1], body_pos[2], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2], quat_xyzw[3]]])

        def to_world(pts_local: np.ndarray) -> np.ndarray:
            return body_rot.apply(pts_local) + body_pos[None, :]

        spout_c = np.asarray(ops["spout"].centroid_m)
        spout_n = np.asarray(ops["spout"].normal)
        # For an annular opening (lid_gap), the geometric centroid lies inside the solid lid;
        # pick an actual voxel on the annular lid_gap opening surface instead.
        lid_idx = next(i for i, op in enumerate(cav.openings) if op.id == "lid_gap")
        lid_voxels = np.argwhere(cav.opening_surface_mask & (cav.opening_id_grid == (lid_idx + 1)))
        lid_pts = cav.origin[None, :] + (lid_voxels + 0.5) * cav.pitch
        # Pick the point on the +X side of the annular gap so outward normal is radially +X.
        lid_pt = lid_pts[int(np.argmax(lid_pts[:, 0]))]
        lid_out = np.array([1.0, 0.0, 0.0])

        # Exterior-wall cling point far from both openings (on the side wall at y = +0.064, z = 0.04).
        cling_pt = np.array([0.0, 0.064, 0.040])

        # Step 0: all 5 particles start inside the teapot cavity
        p0 = np.array([
            [0.0, 0.0, 0.045],   # p0 -> exits cleanly via spout
            [0.0, 0.0, 0.075],   # p1 -> exits cleanly via lid_gap
            [0.0, 0.0, 0.025],   # p2 -> wall leak through solid bottom
            [0.0, 0.0, 0.050],   # p3 -> exits via spout, then clings to exterior wall
            [0.0, 0.0, 0.040],   # p4 -> stays inside cavity
        ])
        # Step 1: p0, p3 inside spout throat; p1 inside cavity just behind lid_gap; p2 teleports beneath floor
        p1 = np.array([
            spout_c - 0.012 * spout_n,
            lid_pt - 0.014 * lid_out,
            [0.0, 0.0, -0.020],
            spout_c - 0.012 * spout_n,
            [0.0, 0.0, 0.040],
        ])
        # Step 2: p0, p3 cross spout outward; p1 crosses lid_gap outward; p2 stays outside
        p2 = np.array([
            spout_c + 0.025 * spout_n,
            lid_pt + 0.025 * lid_out,
            [0.0, 0.0, -0.040],
            spout_c + 0.015 * spout_n,
            [0.0, 0.0, 0.040],
        ])
        # Step 3: p0 falls into free space; p3 clings to exterior wall
        p3 = np.array([
            spout_c + 0.060 * spout_n,
            lid_pt + 0.050 * lid_out,
            [0.0, 0.0, -0.060],
            cling_pt,
            [0.0, 0.0, 0.040],
        ])

        flags = np.ones(5, dtype=np.int32)
        for step, pts in enumerate((p0, p1, p2, p3)):
            state = SimpleNamespace(
                body_q=SimpleNamespace(numpy=lambda bq=body_q: bq),
                particle_q=SimpleNamespace(numpy=lambda w=to_world(pts): w),
            )
            tracker.update_with_flags(state, SimpleNamespace(numpy=lambda f=flags: f), step)

        s = tracker.summary()
        self.assertEqual(s["initial_inside"], 5)
        self.assertEqual(s["total_exited"], 4)
        self.assertEqual(s["wall_leak_count"], 1)
        self.assertAlmostEqual(s["wall_leak_share"], 0.25, places=4)
        by_id = {o["id"]: o for o in s["openings"]}
        self.assertEqual(by_id["spout"]["count"], 2)
        self.assertEqual(by_id["lid_gap"]["count"], 1)
        self.assertEqual(s["opening_shares"]["spout"], 0.5)
        self.assertEqual(s["opening_shares"]["lid_gap"], 0.25)
        self.assertEqual(s["cling_count"], 1)
        self.assertAlmostEqual(s["cling_share"], 0.25, places=4)

    def test_pouring_vessel_collider_backwards_compat(self):
        col, st = pouring_vessel_collider(
            self.pitcher_vis, min_wall_m=0.0046, outer_inset_m=0.0002, voxel_size_m=self.pitch, device=self.dev,
        )
        self.assertTrue(col.is_watertight and st["watertight"])
        for key in ("faces", "vertices", "min_wall_mm", "spout_tip_deviation_mm", "outer_dev_mm_p50", "openings_count"):
            self.assertIn(key, st)
        self.assertLessEqual(st["spout_tip_deviation_mm"], 3.0)


if __name__ == "__main__":
    unittest.main()
