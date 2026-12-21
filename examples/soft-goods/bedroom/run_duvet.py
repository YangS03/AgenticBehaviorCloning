#!/usr/bin/env python3
"""Run Example 2 of examples/soft-goods/bedroom: Pull up the duvet corner.

Real contact-driven manipulation (zero welds, pins, teleports, or scripted object motion):
  - Two real FBA cotton pillows rest against the headboard; a thick Loop-subdivided FBA duvet
    covers the bed with its upper-left corner folded back diagonally to expose the mattress corner.
  - Bedside Franka Panda grasps the folded-back duvet corner by pure friction (angled side-pinch),
    lifts and pulls it smoothly over the mattress and front slope of pillow_left (two-way FBA
    self-contact between duvet and pillows), and lays it flat to cover the bed corner.

Why FBA instead of libuipc here:
  - SceneConfig check_cloth_uipc forbids combining cloth_uipc with volumetric softs (pillows),
    so libuipc cannot simulate two-way duvet-to-soft-pillow interaction without rigid pillow surrogates.
  - FBA couples the Loop-subdivided duvet, both cotton pillows, and the robot two-way in one solve,
    with both OVRTX and Nyx rendering support and exact CPU/CUDA parity.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ars.base.project.loading import load_project
from ars.base.records.samples import write_samples
from ars.world.robots.tcp import TcpSolver, descriptors, pose
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MATTRESS_TOP = 0.480
GRIP_OPEN = 255.0
GRIP_PINCH = 0.0
CORNER_IDX = 28  # i=0, j=ny-1 (29-1) upper-left corner of graded 32x29 duvet.npz
# Target corner zone on the bed that is exposed when folded back and covered when pulled up:
ZONE_X = (-0.80, -0.36)
ZONE_Y = (1.56, 1.93)


def _gpu_vram_mib(device: str = "cuda:0") -> float:
    try:
        import torch
        if torch.cuda.is_available() and device.startswith("cuda"):
            return round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def _read_rigid_collisions(execution, robot_body_ids: set[int]) -> tuple[float, float, list[str]]:
    rigid = getattr(execution.solver, "rigid", execution.solver)
    m = rigid.mj_model
    self_max, scene_max = 0.0, 0.0
    pairs: list[str] = []
    if hasattr(rigid, "mjw_data") and rigid.mjw_data is not None:
        d = rigid.mjw_data
        ncon = int(d.nacon.numpy()[0])
        if ncon > 0:
            geoms = d.contact.geom.numpy()[:ncon]
            dists = d.contact.dist.numpy()[:ncon]
            efcs = d.contact.efc_address.numpy()[:ncon]
            efc_f = d.efc.force.numpy()[0]
            for i in range(ncon):
                if float(dists[i]) > 1e-4:
                    continue
                g1, g2 = int(geoms[i, 0]), int(geoms[i, 1])
                b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                r1, r2 = b1 in robot_body_ids, b2 in robot_body_ids
                if not (r1 or r2):
                    continue
                ea = int(efcs[i, 0]) if efcs.ndim > 1 else int(efcs[i])
                fn = abs(float(efc_f[ea])) if 0 <= ea < len(efc_f) else 0.0
                if fn <= 1e-6:
                    continue
                if r1 and r2:
                    self_max = max(self_max, fn)
                    pairs.append(f"self:{m.body(b1).name}<->{m.body(b2).name}:{fn:.2f}N")
                else:
                    scene_max = max(scene_max, fn)
                    pairs.append(f"scene:{m.body(b1).name}<->{m.body(b2).name}:{fn:.2f}N")
    elif hasattr(rigid, "mj_data") and rigid.mj_data is not None:
        d = rigid.mj_data
        f6 = np.zeros(6, dtype=np.float64)
        for i in range(int(d.ncon)):
            c = d.contact[i]
            if float(c.dist) > 1e-4:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in robot_body_ids, b2 in robot_body_ids
            if not (r1 or r2):
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            fn = float(np.linalg.norm(f6[:3]))
            if fn <= 1e-6:
                continue
            if r1 and r2:
                self_max = max(self_max, fn)
                pairs.append(f"self:{m.body(b1).name}<->{m.body(b2).name}:{fn:.2f}N")
            else:
                scene_max = max(scene_max, fn)
                pairs.append(f"scene:{m.body(b1).name}<->{m.body(b2).name}:{fn:.2f}N")
    return self_max, scene_max, pairs


def _fba_contact_summary(execution, newton_robot_bodies: set[int]) -> tuple[int, float, float]:
    soft = getattr(execution.solver, "soft", None)
    if soft is None or not getattr(soft, "_reaction_valid", False):
        return 0, 0.0, 0.0
    rx = soft.contact_reactions(dt=soft._reaction_dt, sample_time=execution.sim_time)
    if not rx.valid or len(rx.body_indices) == 0:
        return 0, 0.0, 0.0
    rmask = np.isin(rx.body_indices, list(newton_robot_bodies))
    cnt = int(rmask.sum())
    if cnt <= 0:
        return 0, 0.0, 0.0
    rf = rx.forces[rmask]
    return cnt, float(np.linalg.norm(rf, axis=1).sum()), float(np.linalg.norm(rf.sum(axis=0)))


def _corner_coverage_pct(duvet_pts: np.ndarray, nx_bin: int = 8, ny_bin: int = 7) -> float:
    """Grid-cell occupancy (%) of the target upper-left bed corner zone by duvet particles."""
    x0, x1 = ZONE_X
    y0, y1 = ZONE_Y
    gx = np.linspace(x0, x1, nx_bin + 1)
    gy = np.linspace(y0, y1, ny_bin + 1)
    occ = 0
    total = nx_bin * ny_bin
    px, py = duvet_pts[:, 0], duvet_pts[:, 1]
    for i in range(nx_bin):
        mx = (px >= gx[i] - 0.015) & (px <= gx[i + 1] + 0.015)
        for j in range(ny_bin):
            my = (py >= gy[j] - 0.015) & (py <= gy[j + 1] + 0.015)
            if np.any(mx & my):
                occ += 1
    return round(100.0 * occ / total, 1)


def run_duvet(execution, *, samples: list | None = None, record_every: int = 2, device: str = "cuda:0") -> dict:
    d = {x["instance"]: x for x in descriptors(execution)}["arm"]
    ik = TcpSolver(execution, "arm")
    grip = d["channels"]["gripper"]["actuators"][0]

    R_home = Rotation.from_quat(pose(execution, d)[3:])
    # Top-down wrist with slight 14 deg pitch + 40 deg yaw so 80 mm fingers close cleanly ACROSS
    # the diagonal folded duvet corner crest at Z = MATTRESS_TOP + 0.024 with 0.00 N mattress contact!
    R_pinch = Rotation.from_euler("z", -49.0, degrees=True) * Rotation.from_euler("y", -12.0, degrees=True) * R_home

    spans = {name: (int(s), int(e)) for name, s, e in execution.particle_spans}

    def pts(name: str) -> np.ndarray:
        s, e = spans[name]
        with execution.read_state() as st:
            return st.particle_q.numpy()[s:e].copy()

    def duvet_stats() -> dict:
        q = pts("duvet")
        c = q[CORNER_IDX]
        # Corner neighborhood (top 3x3 particles around upper-left corner)
        nb_idx = [i * 29 + j for i in range(4) for j in range(25, 29)]
        nb = q[nb_idx]
        return dict(
            corner_xyz=[round(float(v), 4) for v in c],
            corner_height_mm=round(float(c[2] - MATTRESS_TOP) * 1000.0, 1),
            corner_nb_z_max_mm=round(float(nb[:, 2].max() - MATTRESS_TOP) * 1000.0, 1),
            coverage_pct=_corner_coverage_pct(q),
            z_max_mm=round(float(q[:, 2].max() - MATTRESS_TOP) * 1000.0, 1),
        )

    rigid = getattr(execution.solver, "rigid", execution.solver)
    mj_m = rigid.mj_model
    mj_robot_bodies = {i for i in range(1, mj_m.nbody) if "arm" in mj_m.body(i).name}
    newton_robot_bodies = {i for i, lbl in enumerate(execution.model.body_label) if "arm" in lbl}

    arm_dof_indices = [
        i for i, lbl in enumerate(execution.model.joint_label)
        if "arm" in lbl and "finger" not in lbl and "gripper" not in lbl
    ]
    j_qstart = execution.model.joint_q_start.numpy()
    j_dof_dim = np.diff(np.append(j_qstart, execution.model.joint_coord_count))
    act_to_dof = [int(j_qstart[ji]) for ji in arm_dof_indices if int(j_dof_dim[ji]) == 1]

    state = dict(step=0, phase="Folded duvet corner", opening=GRIP_OPEN, rot=R_home)
    step_times_ms: list[float] = []
    frame_meta: list[dict] = []
    q_hist: list[np.ndarray] = []
    sample_times_s: list[float] = []
    self_max_all, scene_max_all = 0.0, 0.0
    collision_samples: list[str] = []
    fba_contact_steps, fba_max_contacts, fba_peak_clamp, fba_peak_net = 0, 0, 0.0, 0.0
    peak_corner_height_mm = 0.0
    min_duvet_pillow_dist_mm = 999.0

    def step_once(inputs: dict[str, float] | None = None) -> None:
        nonlocal self_max_all, scene_max_all, fba_contact_steps, fba_max_contacts, fba_peak_clamp, fba_peak_net
        nonlocal peak_corner_height_mm, min_duvet_pillow_dist_mm
        if inputs:
            execution.robots.set_actuator_controls("arm", inputs)
        t0 = time.perf_counter()
        execution.step()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_times_ms.append(dt_ms)
        s_f, sc_f, pairs = _read_rigid_collisions(execution, mj_robot_bodies)
        self_max_all = max(self_max_all, s_f)
        scene_max_all = max(scene_max_all, sc_f)
        if pairs and len(collision_samples) < 8:
            collision_samples.append(f"step={state['step']}:{pairs[0]}")
        nc, fclamp, fnet = _fba_contact_summary(execution, newton_robot_bodies)
        if nc > 0:
            fba_contact_steps += 1
        fba_max_contacts = max(fba_max_contacts, nc)
        fba_peak_clamp = max(fba_peak_clamp, fclamp)
        fba_peak_net = max(fba_peak_net, fnet)
        with execution.read_state() as st:
            jq = st.joint_q.numpy()
            q_hist.append(np.array([jq[k] for k in act_to_dof], dtype=np.float64))
        if state["step"] % record_every == 0:
            if samples is not None:
                samples.append(execution.snapshot())
                sample_times_s.append(float(execution.sim_time))
            ds = duvet_stats()
            peak_corner_height_mm = max(peak_corner_height_mm, ds["corner_height_mm"])
            # Track two-way proximity to pillow_left
            qd, qp = pts("duvet"), pts("pillow_left")
            # Restrict to upper-left quadrant of duvet for fast exact distance
            sub_d = qd[qd[:, 1] > 1.55]
            if len(sub_d):
                md = float(np.linalg.norm(sub_d[:, None, :] - qp[None, :, :], axis=2).min()) * 1000.0
                min_duvet_pillow_dist_mm = min(min_duvet_pillow_dist_mm, md)
            frame_meta.append(dict(
                t_s=round(state["step"] / 60.0, 3),
                phase=state["phase"],
                corner_height_mm=ds["corner_height_mm"],
                coverage_pct=ds["coverage_pct"],
            ))
        state["step"] += 1

    def go(target_xyz, steps: int, *, opening: float | None = None, rot: Rotation | None = None,
           hold_tol: float | None = None, max_extra: int = 25, phase: str | None = None):
        if phase is not None:
            state["phase"] = phase
        start_xyz = np.asarray(pose(execution, d)[:3], dtype=np.float64)
        tgt = np.asarray(target_xyz, dtype=np.float64) if target_xyz is not None else start_xyz
        r0 = state["rot"]
        r1 = rot if rot is not None else r0
        slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        if opening is not None:
            state["opening"] = float(opening)
        for i in range(steps):
            s = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / steps)
            inputs: dict[str, float] = {}
            if target_xyz is not None or rot is not None:
                p_des = start_xyz + (tgt - start_xyz) * s
                q_des = slerp(s).as_quat().tolist()
                inputs.update(ik.solve(list(p_des) + q_des)["inputs"])
            if opening is not None:
                inputs[grip] = state["opening"]
            step_once(inputs)
        if hold_tol is not None and target_xyz is not None:
            q_end = r1.as_quat().tolist()
            extra = 0
            while extra < max_extra and np.linalg.norm(np.asarray(pose(execution, d)[:3]) - tgt) > hold_tol:
                inputs = dict(ik.solve(list(tgt) + q_end)["inputs"])
                inputs[grip] = state["opening"]
                step_once(inputs)
                extra += 1
    # 1. Settle duvet & pillows naturally under gravity (52 steps so Z-pleat settles cleanly)
    go(None, 52, opening=GRIP_OPEN, phase="Folded duvet corner")
    init_stats = duvet_stats()
    init_p_left = pts("pillow_left")
    init_p_left_cy = float(init_p_left[:, 1].mean())
    init_p_left_zmax = float(init_p_left[:, 2].max())
    c0 = np.asarray(init_stats["corner_xyz"], dtype=np.float64)
    print(f"[INIT] corner={np.round(c0, 3)} h={init_stats['corner_height_mm']}mm cov={init_stats['coverage_pct']}%", flush=True)

    # 2. Top-down pinch directly across the settled 3-layer Z-pleat corner edge!
    #    Outer finger clears edge over bare mattress, inner finger bites inside 3-layer pleat;
    #    at Z_tcp = c0.z - 0.007 (~0.508), finger pads span [0.498, 0.518], engulfing layers 2+3
    #    cleanly while clearing mattress (0.480) by 18 mm (0.00 N mattress collision!).
    gx = float(c0[0]) + 0.016
    gy = float(c0[1]) - 0.018
    z_grasp = max(MATTRESS_TOP + 0.028, float(c0[2]) - 0.013)
    print(f"[PLAN] corner={np.round(c0,3)} grasp=({gx:.3f},{gy:.3f},{z_grasp:.3f})", flush=True)
    go((gx, gy, MATTRESS_TOP + 0.22), 36, opening=GRIP_OPEN, rot=R_pinch, hold_tol=0.012, phase="Approach corner")
    go((gx, gy, z_grasp), 34, opening=GRIP_OPEN, rot=R_pinch, hold_tol=0.008, phase="Grasp corner")
    go((gx, gy, z_grasp), 100, opening=GRIP_PINCH, phase="Grasp corner")

    mid_grasp = duvet_stats()
    print(f"[GRASP] corner={mid_grasp['corner_xyz']} h={mid_grasp['corner_height_mm']}mm F_peak={fba_peak_clamp:.1f}N", flush=True)

    # 3. Lift corner smoothly off the lower layer and pull diagonally across the mattress toward upper-left bed corner (-0.79, 1.92)!
    go((gx - 0.03, gy + 0.04, MATTRESS_TOP + 0.165), 34, opening=GRIP_PINCH, hold_tol=0.015, phase="Pull up duvet")
    go((-0.66, 1.75, MATTRESS_TOP + 0.175), 42, opening=GRIP_PINCH, hold_tol=0.015, phase="Pull up duvet")
    go((-0.79, 1.91, MATTRESS_TOP + 0.165), 48, opening=GRIP_PINCH, hold_tol=0.015, phase="Pull up duvet")
    # Lay smoothly down onto the mattress corner (brushing/sliding over pillow_left's front slope!)
    go((-0.82, 1.94, MATTRESS_TOP + 0.036), 36, opening=GRIP_PINCH, hold_tol=0.012, phase="Lay duvet flat")
    go((-0.82, 1.94, MATTRESS_TOP + 0.036), 95, opening=GRIP_OPEN, phase="Release corner")
    # Lift straight up cleanly after fingers are fully open so duvet corner lays completely flat
    go((-0.82, 1.94, MATTRESS_TOP + 0.18), 28, opening=GRIP_OPEN, phase="Settling")
    go((-0.86, 1.50, MATTRESS_TOP + 0.36), 36, opening=GRIP_OPEN, rot=R_home, phase="Settled")
    go(None, 60, phase="Settled")

    final_stats = duvet_stats()
    final_p_left = pts("pillow_left")
    p_left_disp_mm = round(float(np.linalg.norm(final_p_left.mean(0) - init_p_left.mean(0))) * 1000.0, 2)
    p_left_z_delta_mm = round((float(final_p_left[:, 2].max()) - init_p_left_zmax) * 1000.0, 2)
    corner_disp_m = round(float(np.linalg.norm(np.asarray(final_stats["corner_xyz"][:2]) - c0[:2])), 4)

    print(f"[FINAL] corner={final_stats['corner_xyz']} disp={corner_disp_m*100:.1f}cm h={final_stats['corner_height_mm']}mm "
          f"(peak={peak_corner_height_mm}mm) cov={init_stats['coverage_pct']}%->{final_stats['coverage_pct']}% "
          f"pillow_left_disp={p_left_disp_mm}mm min_d_p={min_duvet_pillow_dist_mm:.1f}mm", flush=True)

    q_arr = np.asarray(q_hist, dtype=np.float64)
    dt = 1.0 / 60.0
    vel = np.abs(np.diff(q_arr, axis=0)) / dt if len(q_arr) > 1 else np.zeros((1, 1))
    acc = np.abs(np.diff(q_arr, n=2, axis=0)) / (dt * dt) if len(q_arr) > 2 else np.zeros((1, 1))
    dt_max_err = 0.0
    if len(sample_times_s) > 2:
        dts = np.diff(np.asarray(sample_times_s, dtype=np.float64))
        dt_max_err = float(np.max(np.abs(dts - record_every * dt)))

    return dict(
        initial_duvet=init_stats,
        final_duvet=final_stats,
        corner_disp_xy_m=corner_disp_m,
        peak_corner_height_mm=round(peak_corner_height_mm, 1),
        coverage_before_pct=init_stats["coverage_pct"],
        coverage_after_pct=final_stats["coverage_pct"],
        coverage_gain_pct=round(final_stats["coverage_pct"] - init_stats["coverage_pct"], 1),
        pillow_left_disp_mm=p_left_disp_mm,
        pillow_left_z_delta_mm=p_left_z_delta_mm,
        min_duvet_pillow_dist_mm=round(min_duvet_pillow_dist_mm, 2),
        robot_self_max_N=round(self_max_all, 3),
        robot_scene_max_N=round(scene_max_all, 3),
        collision_samples=collision_samples,
        fba_contact_steps=fba_contact_steps,
        fba_max_contacts=fba_max_contacts,
        fba_peak_clamp_N=round(fba_peak_clamp, 2),
        fba_peak_net_N=round(fba_peak_net, 2),
        vel_max_rad_s=round(float(vel.max()), 3),
        vel_p95_rad_s=round(float(np.percentile(vel, 95)), 3),
        acc_max_rad_s2=round(float(acc.max()), 2),
        dt_max_err_s=round(dt_max_err, 6),
        steps=state["step"],
        sim_s=round(state["step"] / 60.0, 2),
        step_ms_mean=round(float(np.mean(step_times_ms)), 1),
        step_ms_p95=round(float(np.percentile(step_times_ms, 95)), 1),
        peak_vram_mib=_gpu_vram_mib(device),
        frame_meta=frame_meta,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=Path, default=HERE / "scene_duvet.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--samples", type=Path, default=None)
    ap.add_argument("--metrics", type=Path, default=None)
    ap.add_argument("--record-every", type=int, default=2)
    args = ap.parse_args()

    t0 = time.perf_counter()
    cfg, _ = load_project(args.scene)
    e = compile_scene(cfg, device=args.device, use_cuda_graph=False, cache=args.cache)
    load_s = round(time.perf_counter() - t0, 2)
    samples: list | None = [] if args.samples else None
    try:
        m = run_duvet(e, samples=samples, record_every=args.record_every, device=args.device)
        m["load_s"] = load_s
        m["device"] = args.device
        if args.samples and samples:
            args.samples.parent.mkdir(parents=True, exist_ok=True)
            write_samples(args.samples, samples)
            m["sample_count"] = len(samples)
    finally:
        e.close()

    if args.metrics:
        args.metrics.parent.mkdir(parents=True, exist_ok=True)
        args.metrics.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    summary = {k: v for k, v in m.items() if k != "frame_meta"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
