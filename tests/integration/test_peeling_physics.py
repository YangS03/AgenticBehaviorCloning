"""Independent Cartesian blade sweeps and hand-peeling trajectories."""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

import _peeling_harness as H


def _device() -> str:
    return os.environ.get("ARS_TEST_DEVICE", "cpu")


def _new_run_dir(base: Path, name: str) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _compile(cfg: SceneConfig, task_id: str):
    cache = RunContext.create(task_id=task_id, candidate_commit="0" * 40).cache
    return compile_scene(cfg, device=_device(), use_cuda_graph=False, cache=cache)


def run_01a_repeel_perpendicular(work: Path) -> dict:
    """Peel an equatorial band, then cross it perpendicularly along the meridian."""
    root = _new_run_dir(work, "t01a_repeel_perp")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg = H.make_peeling_scene(root, radii=radii, half_width=0.008, color=(0.72, 0.045, 0.015))
    sim = _compile(cfg, "t01a")
    try:
        stage = effect(sim, "peeling")

        # Pass 1: equatorial band phi: -0.9 -> +0.9, lat = 0
        wp1 = H.make_stroke_waypoints(
            centre, radii, lambda s: (-0.9 + 1.8 * s, 0.0),
            n_steps=90, intrusion=0.0012, alpha_deg=20.0, lead_in_steps=12, lift_out_steps=12,
        )
        res1 = H.drive_waypoint_trajectory(sim, stage, wp1, centre)
        st1 = stage.states()
        rem1 = float(st1["fruit_removed"])
        len1 = float(stage.ribbons.length.sum())
        area1 = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        s_area1 = sum(H.strip_areas(stage.ribbons))

        # Pass 2: meridian stroke phi = 0.0, lat: -0.95 -> +0.95 (crosses peeled band ~[-0.20, +0.20])
        wp2_core = H.make_stroke_waypoints(
            centre, radii, lambda s: (0.0, -0.95 + 1.90 * s),
            n_steps=120, intrusion=0.0012, alpha_deg=20.0, lead_in_steps=12, lift_out_steps=12,
        )
        xfer = H.make_air_transfer(wp1[-1], wp2_core[0], centre, radii, steps=25)
        res2 = H.drive_waypoint_trajectory(
            sim, stage, xfer + wp2_core, centre, already_settled=True,
        )

        # Let strips settle briefly and grab still
        for _ in range(15):
            sim.step()

        st2 = stage.states()
        trace2 = res2["trace"]
        # Inspect Pass 2 core steps (indices len(xfer)+12 .. len(xfer)+12+120)
        c0 = len(xfer) + 12
        core_trace = trace2[c0 : c0 + 120]
        # Inside the already-peeled band: roughly s in [0.42, 0.58] -> lat in [-0.15, +0.15] (band is +-0.20 rad)
        mid_slice = core_trace[50:70]  # lat in [-0.16, +0.16]
        before_slice = core_trace[10:35]  # lat in [-0.79, -0.40]
        after_slice = core_trace[85:115]  # lat in [+0.40, +0.87]

        open_before = any(t["stroke_open"] for t in before_slice)
        closed_inside = any(not t["stroke_open"] for t in mid_slice)
        open_after = any(t["stroke_open"] for t in after_slice)
        # Check exact delta_removed and delta_len while strictly inside peeled center (steps 54..66, lat in [-0.095, +0.095])
        center_slice = core_trace[54:66]
        center_delta_removed = center_slice[-1]["removed"] - center_slice[0]["removed"]
        center_delta_len = center_slice[-1]["total_len_m"] - center_slice[0]["total_len_m"]
        center_delta_sweeps = center_slice[-1]["sweeps"] - center_slice[0]["sweeps"]

        all_segs = res1["contact_segments"] + res2["contact_segments"]
        iou = H.compute_mask_iou(stage, all_segs)
        total_area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa = H.strip_areas(stage.ribbons)
        total_strip_area = sum(sa)
        pass2_fresh_area = total_area - area1
        pass2_strip_area = total_strip_area - s_area1

        return dict(
            pass1_strips=int(st1["fruit_strips"]),
            pass1_removed=round(rem1, 5),
            pass1_len_cm=round(len1 * 100, 3),
            final_strips=int(st2["fruit_strips"]),
            final_removed=round(float(st2["fruit_removed"]), 5),
            final_gouges=int(st2["fruit_gouges"]),
            strip_lengths_cm=[round(float(x) * 100, 3) for x in stage.ribbons.length if x > 0],
            strip_used=[int(u) for u in stage.ribbons.used if u > 0],
            open_before_band=open_before,
            detached_inside_band=closed_inside,
            restarted_after_band=open_after,
            center_delta_removed=round(center_delta_removed, 7),
            center_delta_len_mm=round(center_delta_len * 1e3, 4),
            center_delta_sweeps=int(center_delta_sweeps),
            pass1_strip_to_skin_ratio=round(s_area1 / max(area1, 1e-12), 4),
            pass2_strip_to_skin_ratio=round(pass2_strip_area / max(pass2_fresh_area, 1e-12), 4),
            total_strip_to_skin_ratio=round(total_strip_area / max(total_area, 1e-12), 4),
            atlas_iou=round(iou["atlas_iou"], 4),
            render_iou=round(iou["render_iou"], 4),
            max_track_err_mm=round(max(res1["max_track_err_m"], res2["max_track_err_m"]) * 1e3, 3),
        )
    finally:
        sim.close()


def run_01b_repeel_along_same_band(work: Path) -> dict:
    """Peel a band, then retrace exact same band and continue into fresh skin."""
    root = _new_run_dir(work, "t01b_repeel_along")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg = H.make_peeling_scene(root, radii=radii, half_width=0.008)
    sim = _compile(cfg, "t01b")
    try:
        stage = effect(sim, "peeling")

        # Pass 1: phi: -0.7 -> +0.5
        wp1 = H.make_stroke_waypoints(
            centre, radii, lambda s: (-0.7 + 1.2 * s, 0.0),
            n_steps=70, intrusion=0.0012, alpha_deg=20.0,
        )
        res1 = H.drive_waypoint_trajectory(sim, stage, wp1, centre)
        st1 = stage.states()
        rem1 = float(st1["fruit_removed"])
        len1 = float(stage.ribbons.length.sum())
        sw1 = int(stage.atlas.count[0])

        # Pass 2: retrace [-0.7, +0.5] and extend to +1.2
        wp2_core = H.make_stroke_waypoints(
            centre, radii, lambda s: (-0.7 + 1.9 * s, 0.0),
            n_steps=110, intrusion=0.0012, alpha_deg=20.0,
        )
        xfer = H.make_air_transfer(wp1[-1], wp2_core[0], centre, radii, steps=25)
        res2 = H.drive_waypoint_trajectory(
            sim, stage, xfer + wp2_core, centre, already_settled=True,
        )

        # Check trace at end of retraced section: phi = +0.40 -> s = 1.1/1.9 = 0.579 -> step 63 of 110
        c0 = len(xfer) + 12
        retrace_end = res2["trace"][c0 + 62]
        retrace_delta_removed = retrace_end["removed"] - rem1
        retrace_delta_len_mm = (retrace_end["total_len_m"] - len1) * 1e3
        retrace_delta_strips = retrace_end["strips"] - int(st1["fruit_strips"])
        retrace_delta_sweeps = retrace_end["sweeps"] - sw1

        st2 = stage.states()
        # Find exact step where Pass 2 first grows a strip
        first_new = next((i for i, t in enumerate(res2["trace"][c0 : c0 + 110]) if t["total_len_m"] > len1 + 1e-6), None)
        first_new_phi = (-0.7 + 1.9 * (first_new / 109.0)) if first_new is not None else float("nan")

        iou = H.compute_mask_iou(stage, res1["contact_segments"] + res2["contact_segments"])
        total_area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        total_strip_area = sum(H.strip_areas(stage.ribbons))

        return dict(
            pass1_strips=int(st1["fruit_strips"]),
            pass1_removed=round(rem1, 5),
            retrace_delta_removed=round(retrace_delta_removed, 7),
            retrace_delta_len_mm=round(retrace_delta_len_mm, 4),
            retrace_delta_strips=int(retrace_delta_strips),
            retrace_delta_sweeps=int(retrace_delta_sweeps),
            first_new_strip_phi_rad=round(first_new_phi, 3),
            expected_fresh_boundary_phi_rad=0.5,
            final_strips=int(st2["fruit_strips"]),
            final_removed=round(float(st2["fruit_removed"]), 5),
            strip_lengths_cm=[round(float(x) * 100, 3) for x in stage.ribbons.length if x > 0],
            total_strip_to_skin_ratio=round(total_strip_area / max(total_area, 1e-12), 4),
            atlas_iou=round(iou["atlas_iou"], 4),
            render_iou=round(iou["render_iou"], 4),
        )
    finally:
        sim.close()


def run_01c_partial_overlap_phantom(work: Path) -> dict:
    """Run a parallel pass overlapping ~70% of an already-peeled band; check phantom strip area."""
    root = _new_run_dir(work, "t01c_partial_overlap")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg = H.make_peeling_scene(root, radii=radii, half_width=0.010)
    sim = _compile(cfg, "t01c")
    try:
        stage = effect(sim, "peeling")

        # Pass 1: lat = 0.0, phi: -0.8 -> +0.8 (contact width ~19.7 mm => lat +-0.245 rad)
        wp1 = H.make_stroke_waypoints(centre, radii, lambda s: (-0.8 + 1.6 * s, 0.0), n_steps=80, intrusion=0.0012, alpha_deg=20.0)
        res1 = H.drive_waypoint_trajectory(sim, stage, wp1, centre)
        area1 = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa1 = sum(H.strip_areas(stage.ribbons))
        w1 = H.strip_mean_widths(stage.ribbons)[0]

        # Pass 2: shifted by lat = +0.14 rad (~5.6 mm shift -> ~72% overlaps already-peeled band!)
        wp2_core = H.make_stroke_waypoints(centre, radii, lambda s: (-0.8 + 1.6 * s, 0.14), n_steps=80, intrusion=0.0012, alpha_deg=20.0)
        xfer = H.make_air_transfer(wp1[-1], wp2_core[0], centre, radii, steps=25)
        res2 = H.drive_waypoint_trajectory(sim, stage, xfer + wp2_core, centre, already_settled=True)

        area2_total = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        fresh_area_pass2 = area2_total - area1
        sas = H.strip_areas(stage.ribbons)
        strip_area_pass2 = sum(sas) - sa1
        ws = H.strip_mean_widths(stage.ribbons)
        w2 = ws[1] if len(ws) > 1 else 0.0
        # Physical expected width of fresh skin removed in Pass 2 = fresh_area_pass2 / length_pass2
        len2 = float(stage.ribbons.length[1]) if stage.ribbons.used[1] >= 2 else 0.0
        true_fresh_width_mm = (fresh_area_pass2 / max(len2, 1e-12)) * 1e3

        return dict(
            pass1_removed_cm2=round(area1 * 1e4, 3),
            pass1_strip_area_cm2=round(sa1 * 1e4, 3),
            pass1_strip_width_mm=round(w1 * 1e3, 2),
            pass1_ratio=round(sa1 / max(area1, 1e-12), 4),
            pass2_fresh_skin_cm2=round(fresh_area_pass2 * 1e4, 3),
            pass2_strip_area_cm2=round(strip_area_pass2 * 1e4, 3),
            pass2_emitted_strip_width_mm=round(w2 * 1e3, 2),
            pass2_true_fresh_width_mm=round(true_fresh_width_mm, 2),
            pass2_phantom_area_ratio=round(strip_area_pass2 / max(fresh_area_pass2, 1e-12), 3),
            final_strips=int(stage.states()["fruit_strips"]),
        )
    finally:
        sim.close()


def run_narrow_1p6mm(work: Path) -> dict:
    """Cross a 1.6 mm bare band."""
    root = _new_run_dir(work, "t01d_narrow_1p6")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg = H.make_peeling_scene(root, radii=radii, half_width=0.0008)  # 1.6 mm blade
    sim = _compile(cfg, "t01d_1p6")
    try:
        stage = effect(sim, "peeling")
        wp1 = H.make_stroke_waypoints(centre, radii, lambda s: (-0.4 + 0.8 * s, 0.0), n_steps=45, intrusion=0.0012, alpha_deg=20.0)
        H.drive_waypoint_trajectory(sim, stage, wp1, centre)
        s1 = int(stage.states()["fruit_strips"])
        wp2 = H.make_stroke_waypoints(centre, radii, lambda s: (0.0, -0.4 + 0.8 * s), n_steps=50, intrusion=0.0012, alpha_deg=20.0)
        xfer = H.make_air_transfer(wp1[-1], wp2[0], centre, radii, steps=18)
        H.drive_waypoint_trajectory(sim, stage, xfer + wp2, centre, already_settled=True)
        s2 = int(stage.states()["fruit_strips"])
        return dict(gap_width_mm=1.6, strips_after_pass1=s1, strips_after_pass2=s2, broke=bool(s2 >= s1 + 2))
    finally:
        sim.close()


def run_01d_narrow_gap_and_diagonal_bridge(work: Path) -> dict:
    """Two re-peel edge cases: (A) crossing a 2.6 mm bare band (< 3 mm threshold), (B) diagonal bridge."""
    # Case A: narrow 2.6 mm peeled band crossed perpendicularly
    root_a = _new_run_dir(work, "t01d_narrow_gap")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg_a = H.make_peeling_scene(root_a, radii=radii, half_width=0.0013)  # 2.6 mm blade
    sim_a = _compile(cfg_a, "t01d_a")
    try:
        stage = effect(sim_a, "peeling")
        wp1 = H.make_stroke_waypoints(centre, radii, lambda s: (-0.5 + 1.0 * s, 0.0), n_steps=50, intrusion=0.0012, alpha_deg=20.0)
        H.drive_waypoint_trajectory(sim_a, stage, wp1, centre)
        s1 = int(stage.states()["fruit_strips"])
        wp2_core = H.make_stroke_waypoints(centre, radii, lambda s: (0.0, -0.5 + 1.0 * s), n_steps=60, intrusion=0.0012, alpha_deg=20.0)
        xfer = H.make_air_transfer(wp1[-1], wp2_core[0], centre, radii, steps=20)
        H.drive_waypoint_trajectory(sim_a, stage, xfer + wp2_core, centre, already_settled=True)
        narrow_strips_after = int(stage.states()["fruit_strips"])
        narrow_broke = narrow_strips_after >= s1 + 2
    finally:
        sim_a.close()

    # Case B: 13 mm bare band crossed diagonally by 20 mm blade (one tip always touches fresh skin)
    root_b = _new_run_dir(work, "t01d_diag_bridge")
    cfg_b = H.make_peeling_scene(root_b, radii=radii, half_width=0.010)
    sim_b = _compile(cfg_b, "t01d_b")
    try:
        stage = effect(sim_b, "peeling")
        # Pass 1 shallow (intrusion 0.7 mm, alpha 30 deg -> depth=1.3 mm >= 1.0 mm, chord ~15 mm)
        wp1 = H.make_stroke_waypoints(centre, radii, lambda s: (-0.8 + 1.6 * s, 0.0), n_steps=80, intrusion=0.00065, alpha_deg=35.0)
        H.drive_waypoint_trajectory(sim_b, stage, wp1, centre)
        area1 = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa1 = sum(H.strip_areas(stage.ribbons))
        w1_mm = H.strip_mean_widths(stage.ribbons)[0] * 1e3
        # Pass 2 crosses at 30 deg from equator (shallow diagonal) at intrusion=1.3mm (full 20mm blade!)
        wp2_core = H.make_stroke_waypoints(
            centre, radii, lambda s: (-0.65 + 1.3 * s, -0.45 + 0.90 * s),
            n_steps=90, intrusion=0.0013, alpha_deg=20.0,
        )
        xfer = H.make_air_transfer(wp1[-1], wp2_core[0], centre, radii, steps=25)
        H.drive_waypoint_trajectory(sim_b, stage, xfer + wp2_core, centre, already_settled=True)
        diag_strips_after = int(stage.states()["fruit_strips"])
        diag_broke = diag_strips_after >= 3
        fresh2 = float(stage.atlas.area[stage.atlas.depth > 0].sum()) - area1
        sa2 = sum(H.strip_areas(stage.ribbons)) - sa1
    finally:
        sim_b.close()

    return dict(
        narrow_gap_width_mm=2.6,
        narrow_gap_strips_after=narrow_strips_after,
        narrow_gap_broke=narrow_broke,
        diag_band_width_mm=round(w1_mm, 2),
        diag_strips_after=diag_strips_after,
        diag_broke=diag_broke,
        diag_pass2_strip_to_fresh_ratio=round(sa2 / max(fresh2, 1e-12), 3),
    )


def run_02_liftoff_and_tap(work: Path) -> dict:
    """Lift off mid-stroke, move in air, re-engage; also test brief <3mm tap ghost strip."""
    root = _new_run_dir(work, "t02_liftoff")
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    cfg = H.make_peeling_scene(root, radii=radii, half_width=0.008)
    sim = _compile(cfg, "t02")
    try:
        stage = effect(sim, "peeling")

        # Continuous trajectory with programmed mid-stroke lift-off at phi in [0.0, +0.40]
        n = 160
        phis = np.linspace(-1.0, 1.0, n)
        wps = []
        for k, phi in enumerate(phis):
            p, norm = H.ellipsoid_point_and_normal(radii, float(phi), 0.0)
            p_next, _ = H.ellipsoid_point_and_normal(radii, float(phi + 0.01), 0.0)
            t = H.ellipsoid_tangent(p, p_next, norm)
            if phi < -0.05:
                intr = 0.0012
            elif phi < 0.05:
                u = (phi + 0.05) / 0.10
                intr = 0.0012 * (1 - u) - 0.014 * u
            elif phi < 0.35:
                intr = -0.014
            elif phi < 0.45:
                u = (phi - 0.35) / 0.10
                intr = -0.014 * (1 - u) + 0.0012 * u
            else:
                intr = 0.0012
            pos, eul, _ = H.blade_pose_on_ellipsoid(centre, radii, p, t, intr, math.radians(20.0))
            wps.append((pos, eul))

        res = H.drive_waypoint_trajectory(sim, stage, wps, centre)
        trace = res["trace"]
        # Find lift-off step (first step after step 40 with intrusion <= 0)
        lift_step = next(t["step"] for t in trace[40:] if t["intrusion"] <= 0.0)
        detach_step = next(t["step"] for t in trace[40:] if not t["stroke_open"])
        # Record strip 0 length and tip Z at detach and 35 steps later (while blade is in air)
        len0_at_lift = trace[detach_step]["total_len_m"]
        # Check strip 0 Z drop over air phase by stepping/checking final strip 0
        # Wait: measure during air steps
        air_delta_len_mm = (trace[lift_step + 25]["total_len_m"] - len0_at_lift) * 1e3
        air_delta_removed = trace[lift_step + 25]["removed"] - trace[detach_step]["removed"]
        z_tip_strip0_final = float(stage.ribbons.x[0, 0, 2])
        z_root_strip0_final = float(stage.ribbons.x[0, stage.ribbons.used[0] - 1, 2])


        iou = H.compute_mask_iou(stage, res["contact_segments"])
        st = stage.states()

        # Subtest: brief < 2 mm tap on fresh skin (lat = +0.55) to test ghost strip (used[i] == 1)
        wp_tap = H.make_stroke_waypoints(
            centre, radii, lambda s: (-0.5 + 0.045 * s, 0.55),  # ~1.5 mm arc length < 3 mm
            n_steps=6, intrusion=0.0012, alpha_deg=20.0, lead_in_steps=8, lift_out_steps=8,
        )
        xfer_tap = H.make_air_transfer(wps[-1], wp_tap[0], centre, radii, steps=20)
        H.drive_waypoint_trajectory(sim, stage, xfer_tap + wp_tap, centre, already_settled=True)
        used_after_tap = [int(u) for u in stage.ribbons.used if u > 0]
        strips_after_tap = int(stage.states()["fruit_strips"])
        ghost_strips = sum(1 for u in used_after_tap if u == 1)

        return dict(
            lift_step=int(lift_step),
            detach_step=int(detach_step),
            detach_lag_steps=int(detach_step - lift_step),
            air_delta_len_mm=round(air_delta_len_mm, 5),
            air_delta_removed=round(air_delta_removed, 7),
            strips_after_liftoff_and_reengage=int(st["fruit_strips"]),
            strip_lengths_cm=[round(float(x) * 100, 3) for x in stage.ribbons.length[:2]],
            strip0_root_z_m=round(z_root_strip0_final, 4),
            strip0_tip_z_m=round(z_tip_strip0_final, 4),
            strip0_fell_below_fruit=bool(z_root_strip0_final < centre[2] - 0.05),
            atlas_iou=round(iou["atlas_iou"], 4),
            render_iou=round(iou["render_iou"], 4),
            tap_used_rows=used_after_tap,
            tap_strips_reported=strips_after_tap,
            tap_ghost_single_row_strips=int(ghost_strips),
        )
    finally:
        sim.close()


def run_03_arbitrary_paths(work: Path) -> dict:
    """Wavy path, helical spiral, zig-zag, skewed slicing angles, depth/angle/knife sweep, independent strokes."""
    radii = np.array([0.042, 0.042, 0.040])
    centre = np.array([0.0, 0.0, 0.16])
    out = {}

    # 3a: Random wavy path
    root = _new_run_dir(work, "t03a_wavy")
    sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.007), "t03a")
    try:
        stage = effect(sim, "peeling")
        wps = H.make_stroke_waypoints(
            centre, radii,
            lambda s: (-1.1 + 2.2 * s, 0.28 * math.sin(3.5 * math.pi * s) + 0.10 * math.cos(5.5 * math.pi * s)),
            n_steps=140, intrusion=0.0012, alpha_deg=20.0,
        )
        res = H.drive_waypoint_trajectory(sim, stage, wps, centre)
        iou = H.compute_mask_iou(stage, res["contact_segments"])
        area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa = sum(H.strip_areas(stage.ribbons))
        st = stage.states()
        out["wavy"] = dict(
            strips=int(st["fruit_strips"]), removed=round(float(st["fruit_removed"]), 4),
            longest_cm=round(float(st["fruit_longest_m"]) * 100, 2), gouges=int(st["fruit_gouges"]),
            strip_to_skin_ratio=round(sa / max(area, 1e-12), 4),
            atlas_iou=round(iou["atlas_iou"], 4), render_iou=round(iou["render_iou"], 4),
        )
    finally:
        sim.close()

    # 3b: Helical spiral (1.5 turns)
    root = _new_run_dir(work, "t03b_spiral")
    sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.006), "t03b")
    try:
        stage = effect(sim, "peeling")
        wps = H.make_stroke_waypoints(
            centre, radii, lambda s: (0.0 + 1.5 * 2 * math.pi * s, -0.60 + 1.20 * s),
            n_steps=260, intrusion=0.0012, alpha_deg=20.0,
        )
        res = H.drive_waypoint_trajectory(sim, stage, wps, centre)
        iou = H.compute_mask_iou(stage, res["contact_segments"])
        area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa = sum(H.strip_areas(stage.ribbons))
        st = stage.states()
        curls = H.strip_curl_radii(stage.ribbons)
        out["spiral"] = dict(
            strips=int(st["fruit_strips"]), removed=round(float(st["fruit_removed"]), 4),
            longest_cm=round(float(st["fruit_longest_m"]) * 100, 2), gouges=int(st["fruit_gouges"]),
            curl_radius_mm=round(curls[0] * 1e3, 2) if curls and np.isfinite(curls[0]) else None,
            strip_to_skin_ratio=round(sa / max(area, 1e-12), 4),
            atlas_iou=round(iou["atlas_iou"], 4), render_iou=round(iou["render_iou"], 4),
        )
    finally:
        sim.close()

    # 3c: Short zig-zag (4 legs with sharp 90 deg corners)
    root = _new_run_dir(work, "t03c_zigzag")
    sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.005), "t03c")
    try:
        stage = effect(sim, "peeling")
        nodes = [(-0.85, -0.25), (-0.42, 0.25), (0.0, -0.25), (0.42, 0.25), (0.85, -0.25)]
        all_segs = []
        prev_end = None
        for idx in range(len(nodes) - 1):
            p0, l0 = nodes[idx]
            p1, l1 = nodes[idx + 1]
            leg = H.make_stroke_waypoints(
                centre, radii, lambda s, a=p0, b=p1, c=l0, d=l1: (a + (b - a) * s, c + (d - c) * s),
                n_steps=45, intrusion=0.0012, alpha_deg=20.0, lead_in_steps=8, lift_out_steps=8,
            )
            seq = (H.make_air_transfer(prev_end, leg[0], centre, radii, steps=15) + leg) if prev_end is not None else leg
            res = H.drive_waypoint_trajectory(sim, stage, seq, centre, already_settled=(prev_end is not None))
            all_segs.extend(res["contact_segments"])
            prev_end = leg[-1]
        iou = H.compute_mask_iou(stage, all_segs)
        area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
        sa = sum(H.strip_areas(stage.ribbons))
        st = stage.states()
        out["zigzag"] = dict(
            strips=int(st["fruit_strips"]), removed=round(float(st["fruit_removed"]), 4),
            strip_lengths_cm=[round(float(x) * 100, 2) for x in stage.ribbons.length if x > 0],
            gouges=int(st["fruit_gouges"]),
            strip_to_skin_ratio=round(sa / max(area, 1e-12), 4),
            atlas_iou=round(iou["atlas_iou"], 4), render_iou=round(iou["render_iou"], 4),
        )
    finally:
        sim.close()

    # 3d: Skewed/slicing blade angles (0, 30, 50 deg) — tests atlas.py:171 |delta @ along| > travel cutoff!
    skew_results = {}
    for skew_deg in (0.0, 30.0, 50.0):
        root = _new_run_dir(work, f"t03d_skew_{int(skew_deg)}")
        sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.008), f"t03d_{int(skew_deg)}")
        try:
            stage = effect(sim, "peeling")
            wps = H.make_stroke_waypoints(
                centre, radii, lambda s: (-0.6 + 1.2 * s, 0.0),
                n_steps=60, intrusion=0.0012, alpha_deg=20.0, skew_deg=skew_deg,
            )
            H.drive_waypoint_trajectory(sim, stage, wps, centre)
            st = stage.states()
            skew_results[f"skew_{int(skew_deg)}deg"] = dict(
                strips=int(st["fruit_strips"]),
                removed=round(float(st["fruit_removed"]), 5),
                longest_cm=round(float(st["fruit_longest_m"]) * 100, 2),
            )
        finally:
            sim.close()
    out["skew_slice"] = skew_results

    # 3e: Depth, attack angle, and peeler vs knife sweep
    param_cases = [
        ("peeler_shallow_0p5mm_20d", "peeler", 0.0005, 20.0),
        ("peeler_0p8mm_20d", "peeler", 0.0008, 20.0),
        ("peeler_1p5mm_20d", "peeler", 0.0015, 20.0),
        ("peeler_1p2mm_10d", "peeler", 0.0012, 10.0),
        ("peeler_1p2mm_35d", "peeler", 0.0012, 35.0),
        ("peeler_1p2mm_45d_gouge", "peeler", 0.0012, 45.0),
        ("knife_0p8mm_30d", "knife", 0.0008, 30.0),
        ("knife_1p2mm_30d_gouge", "knife", 0.0012, 30.0),
    ]
    sweep_res = {}
    for label, tool, intr, adeg in param_cases:
        root = _new_run_dir(work, f"t03e_{label}")
        sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.012, tool=tool), f"t03e_{label}")
        try:
            stage = effect(sim, "peeling")
            wps = H.make_stroke_waypoints(
                centre, radii, lambda s: (-0.8 + 1.6 * s, 0.0),
                n_steps=90, intrusion=intr, alpha_deg=adeg,
            )
            H.drive_waypoint_trajectory(sim, stage, wps, centre)
            st = stage.states()
            ws = H.strip_mean_widths(stage.ribbons)
            curls = H.strip_curl_radii(stage.ribbons)
            n0 = int(stage.ribbons.used[0]) if len(stage.ribbons.used) else 0
            gauge_mm = float(np.mean(stage.ribbons.gauge[0, :n0]) * 1e3) if n0 >= 2 else 0.0
            sweep_res[label] = dict(
                strips=int(st["fruit_strips"]),
                removed=round(float(st["fruit_removed"]), 4),
                depth_mm=round(float(st["fruit_depth_m"]) * 1e3, 3),
                gauge_mm=round(gauge_mm, 3),
                width_mm=round(ws[0] * 1e3, 2) if ws else 0.0,
                curl_radius_mm=round(curls[0] * 1e3, 2) if curls and np.isfinite(curls[0]) else None,
                gouges=int(st["fruit_gouges"]),
            )
        finally:
            sim.close()
    out["depth_angle_tool"] = sweep_res

    # Thirteen disconnected strokes.
    root = _new_run_dir(work, "t03f_pool")
    sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=0.005), "t03f")
    try:
        stage = effect(sim, "peeling")
        prev_end = None
        for i in range(13):
            phi0 = -math.pi + i * (2 * math.pi / 13.0)
            lat0 = -0.35 + (i % 3) * 0.35
            leg = H.make_stroke_waypoints(
                centre, radii, lambda s, p=phi0, l=lat0: (p + 0.32 * s, l),
                n_steps=20, intrusion=0.0012, alpha_deg=20.0, lead_in_steps=6, lift_out_steps=6,
            )
            seq = (H.make_air_transfer(prev_end, leg[0], centre, radii, steps=12) + leg) if prev_end is not None else leg
            H.drive_waypoint_trajectory(sim, stage, seq, centre, already_settled=(prev_end is not None))
            stroke_count = int(stage.states()["fruit_strips"])
            prev_end = leg[-1]
    finally:
        sim.close()
    out["strokes"] = stroke_count

    return out


def run_04_fruit_shapes(work: Path) -> dict:
    """Small apple, large apple, potato triaxial ellipsoid, pear-sized ellipsoid (+ API check)."""
    centre = np.array([0.0, 0.0, 0.16])
    fruits = [
        ("small_apple", (0.025, 0.025, 0.024), 0.006, (0.32, 0.62, 0.14), (0.14, 0.04, 0.19), False),
        ("large_apple", (0.065, 0.065, 0.060), 0.011, (0.72, 0.045, 0.015), (0.28, 0.08, 0.23), False),
        ("potato_ellipsoid", (0.065, 0.032, 0.026), 0.010, (0.62, 0.48, 0.30), (0.24, 0.14, 0.22), True),
        ("pear_ellipsoid", (0.034, 0.034, 0.056), 0.008, (0.68, 0.64, 0.18), (0.22, 0.06, 0.21), False),
    ]
    out = {}
    for name, rad_t, hw, col, eye, make_mp4 in fruits:
        radii = np.array(rad_t)
        root = _new_run_dir(work, f"t04_{name}")
        sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=hw, color=col), f"t04_{name}")
        try:
            stage = effect(sim, "peeling")
            # Equatorial sweep covering varying curvature (for potato: phi -1.6..+1.6 passes both nose phi=0 and side phi=+-pi/2!)
            wps = H.make_stroke_waypoints(
                centre, radii, lambda s: (-1.6 + 3.2 * s, 0.0),
                n_steps=130, intrusion=0.0012, alpha_deg=20.0,
            )
            res = H.drive_waypoint_trajectory(sim, stage, wps, centre)
            iou = H.compute_mask_iou(stage, res["contact_segments"])
            area = float(stage.atlas.area[stage.atlas.depth > 0].sum())
            sa = sum(H.strip_areas(stage.ribbons))
            st = stage.states()
            n0 = int(stage.ribbons.used[0]) if len(stage.ribbons.used) else 0
            widths_mm = 2.0 * np.linalg.norm(stage.ribbons.half[0, :n0], axis=1) * 1e3 if n0 >= 2 else np.array([0.0])
            out[name] = dict(
                radii_mm=[round(r * 1e3, 1) for r in rad_t],
                strips=int(st["fruit_strips"]),
                removed=round(float(st["fruit_removed"]), 4),
                longest_cm=round(float(st["fruit_longest_m"]) * 100, 2),
                gouges=int(st["fruit_gouges"]),
                width_min_mm=round(float(widths_mm.min()), 2),
                width_max_mm=round(float(widths_mm.max()), 2),
                strip_to_skin_ratio=round(sa / max(area, 1e-12), 4),
                atlas_iou=round(iou["atlas_iou"], 4),
                render_iou=round(iou["render_iou"], 4),
            )
        finally:
            sim.close()
    return out


def run_06_hand_peel_rind(work: Path, wt: Path) -> dict:
    """Test hand-peel tear network (orange) with 2 new seeds and a different puncture point."""
    import importlib.util

    demo_path = wt / "examples/mechanics/peeling/demo.py"
    spec = importlib.util.spec_from_file_location("peel_demo_ext", demo_path)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    out = {}
    # Two new seeds with demo 4-nail top puncture
    for seed in (101, 202):
        root = _new_run_dir(work, f"t06_orange_s{seed}")
        cfg = demo.scene(root, hand=True, count=4, orange=True, seed=seed)
        sim = _compile(cfg, f"t06_s{seed}")
        try:
            stage = effect(sim, "cloth_uipc")
            steps = int(2.48 * cfg.control_hz)
            for k in range(steps):
                ctrl = demo.command(k / cfg.control_hz, True, orange=True)
                for rig in cfg.model_robots:
                    sim.robots.set_actuator_controls(rig.name, ctrl)
                sim.step()
            snap = stage.snapshot()
            st = stage.states()
            out[f"orange_seed_{seed}"] = dict(
                removed=round(float(st["orange_removed"]), 4),
                pieces=int(st["orange_pieces"]),
                largest=round(float(st["orange_largest"]), 4),
                smallest=round(float(st["orange_smallest"]), 4),
                median=round(float(st["orange_median"]), 4),
                punctures=int(st["orange_punctures"]),
                gouges=int(st["orange_gouges"]),
                piece_fractions=[round(float(x), 4) for x in snap.get("piece_fractions", [])],
            )
        finally:
            sim.close()

    # Different puncture point: 2 side-equatorial nail presses (azimuth 45 deg & 225 deg, equator z = 0.175)
    root = _new_run_dir(work, "t06_orange_side_puncture")
    rig0 = demo.robot(root / "supported", hand=True, orange=True, stand=True)
    rig1 = demo.robot(root / "side2", hand=True, orange=True, stand=False)
    # Orange center is at [0, 0, 0.135 + 0.04] = [0, 0, 0.175], radius 0.04.
    # Place rig0 & rig1 rotated by 45 deg & 225 deg AND lowered by 28 mm so nail punctures near the equator!
    robots = []
    for idx, (rdict, ang) in enumerate(((rig0, math.pi / 4), (rig1, 5 * math.pi / 4))):
        rdict = dict(
            rdict,
            name=f"rig{idx}",
            position=[0.0, 0.0, 0.097],  # 28 mm lower than demo's 0.125 -> punctures equatorial band!
            quaternion=[0.0, 0.0, math.sin(ang / 2), math.cos(ang / 2)],
        )
        robots.append(rdict)
    nails = [
        dict(body=r["name"] + "/left", tip=[0, 0, -0.008], radius=0.017, release_body=r["name"] + "/right", release_gap=0.013)
        for r in robots
    ]
    raw = dict(
        schema_version=1,
        solver="mujoco",
        bodies=[],
        model_robots=robots,
        control_hz=250,
        substeps=4,
        cloth_uipc=dict(
            auto_colliders=False,  # nail constraints drive the rind
            rind=dict(
                name="orange",
                position=[0, 0, 0.135],
                height=0.08,
                radius=0.04,
                roundness=1.0,
                anisotropy=1.0,
                fibre="axis",
                seed=101,
                cell_size=0.012,
                adhesion=0.22,
                strength=230.0,
                tensile_strength=135000.0,
                toughness_along=860.0,
                toughness_across=860.0,
                color=[1.0, 0.28, 0.02],
                nails=nails,
            )
        ),
    )
    cfg = SceneConfig.from_dict(raw)
    sim = _compile(cfg, "t06_side")
    try:
        stage = effect(sim, "cloth_uipc")
        steps = int(2.48 * cfg.control_hz)
        for k in range(steps):
            t = k / cfg.control_hz
            # Press inward radially (-x slightly) to puncture equator, then pull outward (+x) and downward (-z)
            u = 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, (t - 0.35) / 1.65)))
            grip = 0.00795 * min(1.0, t / 0.13, max(0.0, (2.35 - t) / 0.25))
            # Press inward slightly during t < 0.35 so nail indents equatorial hull
            press = -0.008 * min(1.0, t / 0.30)
            ctrl = dict(
                x=press * (1 - u) + 0.115 * (u ** 0.75),
                z=0.012 * math.sin(math.pi * u) - 0.055 * u,
                tilt=1.45 * u,
                l=grip,
                r=grip,
            )
            for rig in cfg.model_robots:
                sim.robots.set_actuator_controls(rig.name, ctrl)
            sim.step()
        snap = stage.snapshot()
        st = stage.states()
        out["orange_side_puncture_seed101"] = dict(
            removed=round(float(st["orange_removed"]), 4),
            pieces=int(st["orange_pieces"]),
            largest=round(float(st["orange_largest"]), 4),
            smallest=round(float(st["orange_smallest"]), 4),
            median=round(float(st["orange_median"]), 4),
            punctures=int(st["orange_punctures"]),
            gouges=int(st["orange_gouges"]),
            piece_fractions=[round(float(x), 4) for x in snap.get("piece_fractions", [])],
        )
    finally:
        sim.close()

    return out


# ---------------------------------------------------------------------------
# Reusable unittest.TestCase wrapper
# ---------------------------------------------------------------------------

class IndependentPeelingPhysicsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(dir=os.environ.get("ARS_TEST_TMP"))
        cls.work = Path(cls._tmp.name)
        cls.wt = Path(__file__).resolve().parents[2]

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_01a_repeel_perpendicular_crossing(self):
        r = run_01a_repeel_perpendicular(self.work)
        self.assertTrue(r["detached_inside_band"])
        self.assertTrue(r["restarted_after_band"])
        self.assertEqual(r["final_strips"], 3)
        self.assertEqual(r["center_delta_removed"], 0.0)
        self.assertEqual(r["center_delta_len_mm"], 0.0)
        self.assertGreater(r["atlas_iou"], 0.90)
        self.assertGreater(r["render_iou"], 0.90)

    def test_01b_repeel_along_same_band(self):
        r = run_01b_repeel_along_same_band(self.work)
        self.assertEqual(r["retrace_delta_removed"], 0.0)
        self.assertEqual(r["retrace_delta_len_mm"], 0.0)
        self.assertEqual(r["retrace_delta_strips"], 0)
        self.assertEqual(r["final_strips"], 2)

    def test_01c_partial_overlap_area_conservation(self):
        r = run_01c_partial_overlap_phantom(self.work)
        # Physical expectation: strip area must match freshly removed skin area (~1.0, within 25%)
        self.assertEqual(r["final_strips"], 2)
        self.assertGreater(r["pass2_phantom_area_ratio"], .75)
        self.assertLessEqual(
            r["pass2_phantom_area_ratio"], 1.25,
            f"Phantom strip material emitted over already-peeled skin: ratio={r['pass2_phantom_area_ratio']}",
        )

    def test_01d_narrow_gap_and_diagonal_crossing(self):
        r = run_01d_narrow_gap_and_diagonal_bridge(self.work)
        self.assertTrue(r["narrow_gap_broke"], "Strip failed to break across 2.6 mm already-peeled band")
        self.assertTrue(run_narrow_1p6mm(self.work)["broke"])
        self.assertAlmostEqual(r["diag_pass2_strip_to_fresh_ratio"], 1., delta=.25)
        self.assertTrue(r["diag_broke"], "Strip bridged across already-peeled band on diagonal pass")

    def test_02_liftoff_detachment(self):
        r = run_02_liftoff_and_tap(self.work)
        self.assertLessEqual(r["detach_lag_steps"], 1)
        self.assertEqual(r["air_delta_len_mm"], 0.0)
        self.assertEqual(r["air_delta_removed"], 0.0)
        self.assertEqual(r["strips_after_liftoff_and_reengage"], 2)
        self.assertTrue(r["strip0_fell_below_fruit"])
        self.assertEqual(r["tap_strips_reported"], 2)
        self.assertEqual(r["tap_ghost_single_row_strips"], 0, "Brief <3mm tap created invisible 1-row ghost strip")

    def test_03_arbitrary_paths_and_params(self):
        r = run_03_arbitrary_paths(self.work)
        for k in ("wavy", "spiral", "zigzag"):
            self.assertGreater(r[k]["atlas_iou"], 0.85, k)
            self.assertGreater(r[k]["render_iou"], 0.85, k)
            self.assertAlmostEqual(r[k]["strip_to_skin_ratio"], 1.0, delta=0.25)
        self.assertGreater(r["skew_slice"]["skew_50deg"]["removed"], 0.0, "50-deg slicing angle killed peeling")

        self.assertEqual(r["strokes"], 13)
        cases = r["depth_angle_tool"]
        self.assertEqual(cases["peeler_shallow_0p5mm_20d"]["strips"], 0)
        self.assertLess(cases["peeler_0p8mm_20d"]["width_mm"], cases["peeler_1p5mm_20d"]["width_mm"])
        self.assertGreater(cases["peeler_1p2mm_10d"]["curl_radius_mm"], cases["peeler_1p2mm_35d"]["curl_radius_mm"])
        self.assertEqual(cases["peeler_1p2mm_45d_gouge"]["gouges"], 1)
        self.assertEqual(cases["knife_1p2mm_30d_gouge"]["gouges"], 1)
        knife = r["depth_angle_tool"]["knife_0p8mm_30d"]
        self.assertAlmostEqual(knife["depth_mm"], knife["gauge_mm"], delta=.05)

    def test_off_centre_edge(self):
        root = _new_run_dir(self.work, "offset")
        radii = np.array([.042, .042, .04])
        centre = np.array([0.,0.,.16])
        sim = _compile(H.make_peeling_scene(root, radii=radii, half_width=.02), "offset")
        try:
            stage = effect(sim, "peeling")
            waypoints = H.make_stroke_waypoints(centre, radii, lambda t: (t-.5, 0.),
                                                 n_steps=60, intrusion=.0012, alpha_deg=20.)
            # Blade centre remains outside, one end straddles the equator.
            shifted = [(p+[0.,0.,.016], angles) for p,angles in waypoints]
            H.drive_waypoint_trajectory(sim, stage, shifted, centre)
            self.assertEqual(stage.states()["fruit_strips"], 1)
            self.assertGreater(stage.states()["fruit_removed"], 0.)
            self.assertLess(H.strip_mean_widths(stage.ribbons)[0], .016)
        finally:
            sim.close()

    def test_04_fruit_sizes_and_shapes(self):
        r = run_04_fruit_shapes(self.work)
        for k in ("small_apple", "large_apple", "potato_ellipsoid", "pear_ellipsoid"):
            self.assertGreater(r[k]["atlas_iou"], 0.85, k)
            self.assertGreater(r[k]["render_iou"], 0.85, k)
            self.assertEqual(r[k]["gouges"], 0, k)

    @unittest.skipUnless(os.environ.get("ARS_TEST_DEVICE", "cpu").startswith("cuda"), "libuipc needs CUDA")
    def test_06_hand_peel_seeds_and_puncture(self):
        r = run_06_hand_peel_rind(self.work, self.wt)
        self.assertGreater(r["orange_seed_101"]["removed"], 0.5)
        self.assertGreater(r["orange_seed_202"]["removed"], 0.5)
        self.assertNotEqual(r["orange_seed_101"]["piece_fractions"], r["orange_seed_202"]["piece_fractions"])
        self.assertGreater(r["orange_side_puncture_seed101"]["punctures"], 0)
        self.assertGreater(r["orange_side_puncture_seed101"]["removed"], 0.1)
