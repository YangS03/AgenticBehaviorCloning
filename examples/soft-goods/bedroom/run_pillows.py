#!/usr/bin/env python3
"""Run Example 1 of examples/soft-goods/bedroom: Smooth and place the pillows.

Real contact-driven manipulation (zero welds, pins, teleports, or scripted object motion):
  0. Pre-clip physics setup: Franka Panda presses pillow_main to create a genuine cotton compaction dent.
  1. Pat & smooth (cotton re-fluff): rhythmic pats relax fibre compaction and recover pillow loft.
  2. Angled side-pinch grasp of pillow_main's corner, straighten & place flush against headboard.
  3. Angled side-pinch grasp of pillow_accent and stack/lean it onto pillow_main (FBA self-contact on).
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
GRIP_PAT = 22.0
GRIP_PINCH = 0.0  # full clamp on 65-80 mm thick cotton corner (cotton holds fingers ~4 mm apart -> 0.00 N self-collision)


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


def run_pillows(execution, *, samples: list | None = None, record_every: int = 2, device: str = "cuda:0") -> dict:
    d = {x["instance"]: x for x in descriptors(execution)}["arm"]
    ik = TcpSolver(execution, "arm")
    grip = d["channels"]["gripper"]["actuators"][0]

    R_home = Rotation.from_quat(pose(execution, d)[3:])
    # 55-deg angled side-pinch: proven 12+ N friction clamp with 0.0 N mattress contact at Z >= 0.545
    R_pinch1 = Rotation.from_euler("y", 55.0, degrees=True) * R_home
    R_pinch2 = Rotation.from_euler("y", 48.0, degrees=True) * R_home

    spans = {name: (int(s), int(e)) for name, s, e in execution.particle_spans}

    def pts(name: str) -> np.ndarray:
        s, e = spans[name]
        with execution.read_state() as st:
            return st.particle_q.numpy()[s:e].copy()

    def pillow_center_loft(name: str, radius: float = 0.075) -> float:
        q = pts(name)
        cxy = q[:, :2].mean(axis=0)
        mask = np.linalg.norm(q[:, :2] - cxy, axis=1) <= radius
        sub = q[mask] if mask.sum() >= 6 else q
        return float(np.ptp(sub[:, 2]))

    def pillow_corner(name: str) -> np.ndarray:
        q = pts(name)
        idx = int(np.argmax(q[:, 0] - 0.5 * q[:, 1]))
        return q[idx].copy()

    def pillow_bbox(name: str) -> dict:
        q = pts(name)
        return dict(
            cx=round(float(q[:, 0].mean()), 4), cy=round(float(q[:, 1].mean()), 4), cz=round(float(q[:, 2].mean()), 4),
            x_min=round(float(q[:, 0].min()), 4), x_max=round(float(q[:, 0].max()), 4),
            y_min=round(float(q[:, 1].min()), 4), y_max=round(float(q[:, 1].max()), 4),
            z_min=round(float(q[:, 2].min()), 4), z_max=round(float(q[:, 2].max()), 4),
            loft=round(float(np.ptp(q[:, 2])), 4),
            center_loft=round(pillow_center_loft(name), 4),
        )

    def plasticity_readout() -> dict:
        diag = execution.diagnostics().get("fba", {})
        return diag.get("plasticity", {"mean_compaction": 0.0, "max_compaction": 0.0})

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

    state = dict(step=0, rec_step=0, recording=False, phase="setup", opening=GRIP_OPEN, rot=R_home)
    step_times_ms: list[float] = []
    frame_meta: list[dict] = []
    q_hist: list[np.ndarray] = []
    sample_times_s: list[float] = []
    self_max_all, scene_max_all = 0.0, 0.0
    collision_samples: list[str] = []
    fba_contact_steps, fba_max_contacts, fba_peak_clamp, fba_peak_net = 0, 0, 0.0, 0.0
    rest_center_loft = [0.0]

    def step_once(inputs: dict[str, float] | None = None) -> None:
        nonlocal self_max_all, scene_max_all, fba_contact_steps, fba_max_contacts, fba_peak_clamp, fba_peak_net
        if inputs:
            execution.robots.set_actuator_controls("arm", inputs)
        t0 = time.perf_counter()
        execution.step()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        state["step"] += 1
        if state["recording"]:
            step_times_ms.append(dt_ms)
            s_f, sc_f, pairs = _read_rigid_collisions(execution, mj_robot_bodies)
            self_max_all = max(self_max_all, s_f)
            scene_max_all = max(scene_max_all, sc_f)
            if pairs and len(collision_samples) < 8:
                collision_samples.append(f"step={state['rec_step']}:{pairs[0]}")
            nc, fclamp, fnet = _fba_contact_summary(execution, newton_robot_bodies)
            if nc > 0:
                fba_contact_steps += 1
            fba_max_contacts = max(fba_max_contacts, nc)
            fba_peak_clamp = max(fba_peak_clamp, fclamp)
            fba_peak_net = max(fba_peak_net, fnet)
            with execution.read_state() as st:
                jq = st.joint_q.numpy()
                q_hist.append(np.array([jq[k] for k in act_to_dof], dtype=np.float64))
            if samples is not None and (state["rec_step"] % record_every == 0):
                samples.append(execution.snapshot())
                sample_times_s.append(float(execution.sim_time))
                bb = pillow_bbox("pillow_main")
                pl = plasticity_readout()
                loft_pct = 100.0 * bb["center_loft"] / max(rest_center_loft[0], 1e-6)
                frame_meta.append(dict(
                    t_s=round(state["rec_step"] / 60.0, 3),
                    phase=state["phase"],
                    loft_mm=round(bb["center_loft"] * 1000.0, 1),
                    loft_pct=round(loft_pct, 1),
                    compaction=round(pl["mean_compaction"], 4),
                    pillow_main_y=round(bb["cy"], 3),
                ))
            state["rec_step"] += 1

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
        state["rot"] = r1

    # ===== STAGE 0 (Pre-clip real-physics denting: zero faked state) =====
    go(None, 24, opening=GRIP_PAT, phase="setup_settle")
    rest_bb = pillow_bbox("pillow_main")
    rest_center_loft[0] = rest_bb["center_loft"]
    print(f"[STAGE 0] Rest pillow_main: loft={rest_bb['loft']*1000:.1f}mm center={rest_bb['center_loft']*1000:.1f}mm", flush=True)

    go((0.72, 1.72, MATTRESS_TOP + 0.24), 32, opening=GRIP_OPEN, rot=R_home, hold_tol=0.015, phase="setup_dent")
    go((0.72, 1.72, MATTRESS_TOP + 0.025), 28, opening=GRIP_OPEN, hold_tol=0.012, phase="setup_dent")
    go((0.72, 1.72, MATTRESS_TOP + 0.025), 24, opening=GRIP_PAT, phase="setup_dent_hold")
    go((0.77, 1.73, MATTRESS_TOP + 0.025), 20, opening=GRIP_PAT, hold_tol=0.012, phase="setup_dent_hold")
    go(None, 16, phase="setup_dent_hold")
    go((0.77, 1.73, MATTRESS_TOP + 0.26), 24, opening=GRIP_PAT, phase="setup_retract")
    go((0.94, 1.66, MATTRESS_TOP + 0.34), 24, opening=GRIP_PAT, phase="setup_retract")
    go(None, 42, phase="setup_unload")
    dented_bb = pillow_bbox("pillow_main")
    dented_pl = plasticity_readout()
    print(f"[STAGE 0] Dented pillow_main: loft={dented_bb['loft']*1000:.1f}mm center={dented_bb['center_loft']*1000:.1f}mm "
          f"({100*dented_bb['center_loft']/rest_center_loft[0]:.1f}% rest) comp={dented_pl['mean_compaction']:.4f}", flush=True)

    # ===== START RECORDING VIDEO (Frame 0 = "Before": pillow lies dented & crooked) =====
    state["recording"] = True
    go(None, 16, phase="Dented & crooked")

    # ===== STAGE 1: Pat & smooth pillow_main back to loft (Cotton Re-Fluff) =====
    pat_spots = [(0.74, 1.72), (0.70, 1.71), (0.78, 1.73), (0.74, 1.72)]
    pat_lofts = []
    for k, (px, py) in enumerate(pat_spots):
        go((px, py, MATTRESS_TOP + 0.20), 16, opening=GRIP_PAT, rot=R_home, phase=f"Pat & fluff ({k+1}/4)")
        go((px, py, MATTRESS_TOP + 0.050), 16, opening=GRIP_PAT, phase=f"Pat & fluff ({k+1}/4)")
        go((px, py, MATTRESS_TOP + 0.20), 16, opening=GRIP_PAT, phase=f"Pat & fluff ({k+1}/4)")
        go(None, 10, phase=f"Pat & fluff ({k+1}/4)")
        pat_lofts.append(round(pillow_center_loft("pillow_main") * 1000.0, 1))
    go((0.92, 1.68, MATTRESS_TOP + 0.24), 30, opening=GRIP_OPEN, rot=R_pinch1, hold_tol=0.015, phase="Loft recovered")
    go(None, 22, phase="Loft recovered")
    fluffed_bb = pillow_bbox("pillow_main")
    fluffed_pl = plasticity_readout()
    print(f"[STAGE 1] Fluffed pillow_main: loft={fluffed_bb['loft']*1000:.1f}mm center={fluffed_bb['center_loft']*1000:.1f}mm "
          f"({100*fluffed_bb['center_loft']/rest_center_loft[0]:.1f}% rest) pats={pat_lofts} comp={fluffed_pl['mean_compaction']:.4f}", flush=True)

    # ===== STAGE 2: Proven 55-deg corner pinch of pillow_main (135mm), carry & place flush against headboard =====
    c1 = pillow_corner("pillow_main")
    z1 = max(MATTRESS_TOP + 0.065, float(c1[2]) + 0.014)  # >= 0.545: proven 3/3 full carry to headboard & 0.00 N collision
    print(f"[STAGE 2] Corner-pinching pillow_main at {np.round(c1, 3)} (z_grasp={z1:.3f})", flush=True)
    go((c1[0] + 0.04, c1[1] - 0.01, z1 + 0.002), 30, opening=GRIP_OPEN, rot=R_pinch1, hold_tol=0.010, max_extra=20, phase="Grasp pillow 1")
    go((c1[0] - 0.105, c1[1] + 0.048, z1), 35, opening=GRIP_OPEN, rot=R_pinch1, hold_tol=0.010, max_extra=25, phase="Grasp pillow 1")
    go((c1[0] - 0.105, c1[1] + 0.048, z1), 105, opening=GRIP_PINCH, phase="Grasp pillow 1")
    go((c1[0] - 0.090, c1[1] + 0.048, MATTRESS_TOP + 0.25), 38, opening=GRIP_PINCH, hold_tol=0.015, max_extra=15, phase="Place at headboard")
    p1_lft = pillow_bbox("pillow_main")
    print(f"[LIFT1] p1 z=[{p1_lft['z_min']:.3f},{p1_lft['z_max']:.3f}] cy={p1_lft['cy']:.3f}", flush=True)
    go((0.80, 2.08, MATTRESS_TOP + 0.25), 50, opening=GRIP_PINCH, rot=R_pinch1, hold_tol=0.015, max_extra=20, phase="Place at headboard")
    go((0.80, 2.11, MATTRESS_TOP + 0.072), 34, opening=GRIP_PINCH, rot=R_pinch1, hold_tol=0.015, max_extra=15, phase="Place at headboard")
    go((0.80, 2.11, MATTRESS_TOP + 0.072), 70, opening=GRIP_OPEN, phase="Release pillow 1")
    go((0.95, 2.04, MATTRESS_TOP + 0.24), 30, opening=GRIP_OPEN, hold_tol=0.018, max_extra=15, phase="Pillow 1 placed")
    go(None, 18, phase="Pillow 1 placed")
    placed1_bb = pillow_bbox("pillow_main")
    print(f"[STAGE 2] Placed pillow_main: cx={placed1_bb['cx']:.3f} cy={placed1_bb['cy']:.3f} y_max={placed1_bb['y_max']:.3f} "
          f"loft={placed1_bb['center_loft']*1000:.1f}mm", flush=True)

    # ===== STAGE 3: Proven 48-deg corner pinch of pillow_accent (100mm), lift 132mm & stack/lean onto pillow_main =====
    c2 = pillow_corner("pillow_accent")
    z2 = max(MATTRESS_TOP + 0.058, float(c2[2]) + 0.022)  # ~0.538: proven 2/2 132mm pure-air lift & 0.00 N collision
    print(f"[STAGE 3] Corner-pinching pillow_accent at {np.round(c2, 3)} (z_grasp={z2:.3f})", flush=True)
    go((0.92, c2[1] - 0.01, MATTRESS_TOP + 0.24), 38, opening=GRIP_OPEN, rot=R_pinch2, hold_tol=0.015, max_extra=20, phase="Grasp pillow 2")
    go((c2[0] + 0.04, c2[1] - 0.01, z2 + 0.002), 28, opening=GRIP_OPEN, rot=R_pinch2, hold_tol=0.010, max_extra=20, phase="Grasp pillow 2")
    go((c2[0] - 0.105, c2[1] + 0.048, z2), 36, opening=GRIP_OPEN, rot=R_pinch2, hold_tol=0.010, max_extra=25, phase="Grasp pillow 2")
    go((c2[0] - 0.105, c2[1] + 0.048, z2), 110, opening=GRIP_PINCH, phase="Grasp pillow 2")
    go((c2[0] - 0.090, c2[1] + 0.048, MATTRESS_TOP + 0.30), 44, opening=GRIP_PINCH, hold_tol=0.015, max_extra=15, phase="Stack & lean pillow 2")
    p2_lft = pillow_bbox("pillow_accent")
    print(f"[LIFT2] p2 z=[{p2_lft['z_min']:.3f},{p2_lft['z_max']:.3f}] cy={p2_lft['cy']:.3f}", flush=True)
    tx2 = placed1_bb["cx"] + 0.09
    ty2 = placed1_bb["cy"] - 0.08  # corner grip is -0.06 in Y from p2 center -> p2 stacks/leans squarely onto p1 front slope!
    go((tx2, ty2, MATTRESS_TOP + 0.30), 65, opening=GRIP_PINCH, rot=R_pinch2, hold_tol=0.015, max_extra=20, phase="Stack & lean pillow 2")
    go((tx2, ty2, MATTRESS_TOP + 0.215), 34, opening=GRIP_PINCH, rot=R_pinch2, hold_tol=0.015, max_extra=15, phase="Stack & lean pillow 2")
    go((tx2, ty2, MATTRESS_TOP + 0.215), 80, opening=GRIP_OPEN, phase="Conforming (self-contact)")
    go((tx2 + 0.14, ty2 - 0.04, MATTRESS_TOP + 0.36), 28, opening=GRIP_OPEN, rot=R_home, phase="Conforming (self-contact)")
    go((0.96, 1.50, MATTRESS_TOP + 0.42), 26, opening=GRIP_OPEN, rot=R_home, phase="Settled")
    go(None, 54, phase="Settled")

    final1_bb = pillow_bbox("pillow_main")
    final2_bb = pillow_bbox("pillow_accent")
    final_pl = plasticity_readout()
    q1f, q2f = pts("pillow_main"), pts("pillow_accent")
    dmat = np.linalg.norm(q2f[:, None, :] - q1f[None, :, :], axis=2)
    min_pair_dist_mm = round(float(dmat.min()) * 1000.0, 2)
    xy_overlap = (
        max(0.0, min(final1_bb["x_max"], final2_bb["x_max"]) - max(final1_bb["x_min"], final2_bb["x_min"]))
        * max(0.0, min(final1_bb["y_max"], final2_bb["y_max"]) - max(final1_bb["y_min"], final2_bb["y_min"]))
    )

    print(f"[STAGE 3] Final pillow_main: cx={final1_bb['cx']:.3f} cy={final1_bb['cy']:.3f} y_max={final1_bb['y_max']:.3f} z=[{final1_bb['z_min']:.3f},{final1_bb['z_max']:.3f}]", flush=True)
    print(f"[STAGE 3] Final pillow_accent: cx={final2_bb['cx']:.3f} cy={final2_bb['cy']:.3f} z=[{final2_bb['z_min']:.3f},{final2_bb['z_max']:.3f}] "
          f"above_mattress={(final2_bb['z_max']-MATTRESS_TOP)*1000:.1f}mm pair_dist={min_pair_dist_mm}mm xy_overlap={xy_overlap*1e4:.1f}cm2", flush=True)

    q_arr = np.asarray(q_hist, dtype=np.float64)
    dt = 1.0 / 60.0
    vel = np.abs(np.diff(q_arr, axis=0)) / dt if len(q_arr) > 1 else np.zeros((1, 1))
    acc = np.abs(np.diff(q_arr, n=2, axis=0)) / (dt * dt) if len(q_arr) > 2 else np.zeros((1, 1))
    dt_max_err = 0.0
    if len(sample_times_s) > 2:
        dts = np.diff(np.asarray(sample_times_s, dtype=np.float64))
        dt_max_err = float(np.max(np.abs(dts - record_every * dt)))

    return dict(
        rest_loft_m=rest_bb["loft"],
        rest_center_loft_m=rest_bb["center_loft"],
        dented_center_loft_m=dented_bb["center_loft"],
        dented_loft_pct=round(100.0 * dented_bb["center_loft"] / rest_center_loft[0], 1),
        dented_compaction=round(dented_pl["mean_compaction"], 4),
        pat_lofts_mm=pat_lofts,
        fluffed_center_loft_m=fluffed_bb["center_loft"],
        fluffed_loft_pct=round(100.0 * fluffed_bb["center_loft"] / rest_center_loft[0], 1),
        fluffed_compaction=round(fluffed_pl["mean_compaction"], 4),
        placed_pillow1=placed1_bb,
        final_pillow1=final1_bb,
        final_pillow2=final2_bb,
        final_compaction=round(final_pl["mean_compaction"], 4),
        headboard_gap_m=round(max(0.0, 2.250 - final1_bb["y_max"]), 4),
        pillow1_moved_y_m=round(placed1_bb["cy"] - dented_bb["cy"], 4),
        pillow2_elevation_m=round(final2_bb["z_max"] - MATTRESS_TOP, 4),
        pillow2_moved_y_m=round(final2_bb["cy"] - 1.37, 4),
        pillow_pair_min_dist_mm=min_pair_dist_mm,
        pillow_stack_xy_overlap_cm2=round(xy_overlap * 1e4, 1),
        pillow1_compressed_under_p2_mm=round((placed1_bb["z_max"] - final1_bb["z_max"]) * 1000.0, 1),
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
        rec_steps=state["rec_step"],
        sim_s=round(state["rec_step"] / 60.0, 2),
        step_ms_mean=round(float(np.mean(step_times_ms)), 1),
        step_ms_p95=round(float(np.percentile(step_times_ms, 95)), 1),
        peak_vram_mib=_gpu_vram_mib(device),
        frame_meta=frame_meta,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", type=Path, default=HERE / "scene_pillows.json")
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
        m = run_pillows(e, samples=samples, record_every=args.record_every, device=args.device)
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
