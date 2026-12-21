"""Deterministic Flexiv Rizon 4 + Robotiq 2F-85 café-bar cleaning & bottle-righting run.

Phase 1: Picks up the dynamic cleaning sponge via real gripper contact, regulates
normal contact force via read_contact_forces, and wipes the espresso coffee rings
clean on the walnut café table.
Phase 2: Parks the sponge on its ceramic dish, grasps the tipped-over amber glass
syrup bottle via real friction contact, rotates it upright, sets it cleanly on the
table, and releases. Logs full physical-honesty, collision, smoothness, and timing
telemetry.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.world.physics.probes.contact_forces import read_contact_forces
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.740
GRIP_OPEN = 0.0
GRIP_SPONGE = 185.0
GRIP_BOTTLE = 185.0


def _gpu_vram_mib() -> float:
    pid = str(os.getpid())
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                return round(float(parts[1]), 1)
    except Exception:
        pass
    try:
        import warp as wp
        return round(wp.get_mempool_used_mem_high("cuda:0") / (1024 * 1024), 1)
    except Exception:
        return 0.0


def _body_index(execution, suffix: str) -> int:
    for i, label in enumerate(execution.model.body_label):
        if label.endswith(suffix):
            return i
    raise KeyError(suffix)


def _bottle_state(execution, idx: int) -> dict[str, float]:
    with execution.read_state() as st:
        q = st.body_q.numpy()[idx]
    rot = Rotation.from_quat(q[3:7])
    z_axis = rot.apply([0.0, 0.0, 1.0])
    tilt_deg = float(math.degrees(math.acos(np.clip(abs(z_axis[2]), 0.0, 1.0))))
    return {
        "pos": [round(float(v), 4) for v in q[:3]],
        "up_z": round(float(abs(z_axis[2])), 4),
        "tilt_deg": round(tilt_deg, 2),
    }


def run_cafe_cleaning(execution, *, samples: list | None = None, record_every: int = 2,
                      audit: bool = True) -> dict:
    ik = TcpSolver(execution, "arm", "default")
    home = pose(execution, ik.description)
    down = Rotation.from_quat(home[3:])
    grip_act = ik.description["channels"]["gripper"]["actuators"][0]
    arm_acts = list(ik.description["channels"]["arm"]["actuators"]) if "arm" in ik.description["channels"] else None

    bottle_idx = _body_index(execution, "/bottle")
    sponge_idx = _body_index(execution, "/pad")

    step_times: list[float] = []
    sample_times_s: list[float] = [0.0] if samples is not None else []
    cur_pos = np.array(home[:3], dtype=float)
    cur_rot = down
    cur_grip = GRIP_OPEN
    prev_arm_cmd: dict[str, float] | None = None

    # Physical-honesty, collision & smoothness telemetry
    q_hist: list[np.ndarray] = []
    sponge_pos_hist: list[np.ndarray] = []
    bottle_pos_hist: list[np.ndarray] = []
    sponge_rob_contacts: list[tuple[int, float]] = []
    sponge_tbl_forces: list[float] = []
    bottle_rob_contacts: list[tuple[int, float]] = []
    robot_self_max_n = 0.0
    robot_scene_max_n = 0.0
    robot_scene_hits: list[dict] = []

    def _record_audit() -> None:
        nonlocal robot_self_max_n, robot_scene_max_n
        with execution.read_state() as st:
            q_hist.append(st.joint_q.numpy()[:7].copy())
            bq = st.body_q.numpy()
            sponge_pos_hist.append(bq[sponge_idx, :3].copy())
            bottle_pos_hist.append(bq[bottle_idx, :3].copy())
            cf = read_contact_forces(execution, st)
            sc_n, sc_f, st_f = 0, 0.0, 0.0
            bc_n, bc_f = 0, 0.0
            for c in cf.get("contacts", []):
                b0 = c["shapes"][0]["body"]
                b1 = c["shapes"][1]["body"]
                fn = abs(float(c["force_normal_N"]))
                r0 = b0.startswith("arm/")
                r1 = b1.startswith("arm/")
                if r0 and r1:
                    if fn > robot_self_max_n:
                        robot_self_max_n = fn
                elif r0 or r1:
                    other = b1 if r0 else b0
                    rob = b0 if r0 else b1
                    if other.startswith("sponge/"):
                        sc_n += 1
                        sc_f += fn
                    elif other.startswith("bottle/"):
                        bc_n += 1
                        bc_f += fn
                    else:
                        if fn > robot_scene_max_n:
                            robot_scene_max_n = fn
                        if fn > 0.1 and len(robot_scene_hits) < 10:
                            robot_scene_hits.append({
                                "step": execution.step_count,
                                "link": rob.split("/")[-1],
                                "other": other,
                                "force_N": round(fn, 2),
                            })
                else:
                    if (b0.startswith("sponge/") and b1 == "world") or (b1.startswith("sponge/") and b0 == "world"):
                        st_f += fn
            sponge_rob_contacts.append((sc_n, sc_f))
            sponge_tbl_forces.append(st_f)
            bottle_rob_contacts.append((bc_n, bc_f))

    def sim_step(n: int = 1) -> None:
        for _ in range(n):
            t0 = time.perf_counter()
            execution.step(1)
            step_times.append(time.perf_counter() - t0)
            if audit:
                _record_audit()
            if samples is not None and execution.step_count % record_every == 0:
                samples.append(execution.snapshot())
                sample_times_s.append(execution.step_count / 60.0)

    def set_grip(val: float, hold: int = 26) -> None:
        nonlocal cur_grip
        cur_grip = val
        execution.robots.set_actuator_controls("arm", {grip_act: val})
        sim_step(hold)

    def drive(pos, rot, *, max_dq: float = 0.045) -> None:
        nonlocal prev_arm_cmd
        inputs = ik.solve([*pos, *rot.as_quat()])["inputs"]
        if prev_arm_cmd is None:
            prev_arm_cmd = {k: float(v) for k, v in inputs.items()}
            execution.robots.set_actuator_controls("arm", {**prev_arm_cmd, grip_act: cur_grip})
            sim_step(2)
            return
        # Smooth joint-space rate limiting prevents wrist-singularity jumps
        deltas = {k: float(inputs[k]) - prev_arm_cmd[k] for k in inputs}
        max_d = max((abs(d) for d in deltas.values()), default=0.0)
        n_sub = max(1, int(math.ceil(max_d / max_dq)))
        start_cmd = dict(prev_arm_cmd)
        for s in range(1, n_sub + 1):
            frac = s / n_sub
            cmd = {k: start_cmd[k] + deltas[k] * frac for k in inputs}
            execution.robots.set_actuator_controls("arm", {**cmd, grip_act: cur_grip})
            sim_step(2)
            prev_arm_cmd = cmd

    press_offset = 0.0

    def move(target, rot: Rotation | None = None, *, speed: float = 0.24, wipe: bool = False) -> None:
        nonlocal cur_pos, cur_rot, press_offset
        p0 = cur_pos.copy()
        p1 = np.asarray(target, dtype=float)
        r0 = cur_rot
        r1 = r0 if rot is None else rot
        sl = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
        dist = float(np.linalg.norm(p1 - p0))
        ang_deg = float(np.degrees((r0.inv() * r1).magnitude()))
        ticks = max(8, math.ceil(dist / (speed / 30.0)), math.ceil(ang_deg / 2.2))
        for k in range(1, ticks + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / ticks))
            p = p0 + (p1 - p0) * u
            if wipe:
                with execution.read_state() as st:
                    contacts = read_contact_forces(execution, st)["contacts"]
                load = sum(
                    c["force_normal_N"]
                    for c in contacts
                    if any("cafe_table" in s["shape"] for s in c["shapes"])
                    and any("sponge" in s["shape"] or "pad" in s["shape"] for s in c["shapes"])
                )
                # Force-regulated 2.5 N wipe pressure while keeping gripper pads safely clear of tabletop
                press_offset = float(np.clip(press_offset + np.clip((load - 2.5) * 0.00045, -0.0008, 0.0008), -0.001, 0.012))
                p[2] = max(TABLE_TOP + 0.036, p[2] + press_offset)
            drive(p, sl(u))
        cur_pos = p1.copy()
        cur_rot = r1

    # 0. Open gripper & let objects settle cleanly on café tabletop
    set_grip(GRIP_OPEN, hold=20)
    wiping = effect(execution, "wiping")
    stain_before = float(wiping.read()["surfaces"][0]["remaining"])
    bottle_before = _bottle_state(execution, bottle_idx)

    with execution.read_state() as st:
        sp_pos = st.body_q.numpy()[sponge_idx, :3].copy()

    # 1. Grasp upper half of compliant cleaning sponge so bottom protrudes ~22 mm below 2F-85 fingertips
    move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.14], down, speed=0.34)
    sim_step(14)
    move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.038], down, speed=0.16)
    sim_step(8)
    set_grip(GRIP_SPONGE, hold=32)
    move([sp_pos[0], sp_pos[1], TABLE_TOP + 0.10], down, speed=0.30)

    # 2. Wipe espresso rings, spill blob & droplets with force-regulated strokes
    move([-0.085, -0.108, TABLE_TOP + 0.075], down, speed=0.32)
    move([-0.085, -0.108, TABLE_TOP + 0.037], down, speed=0.15)
    press_offset = 0.0
    lanes_x = [round(-0.085 + 0.014 * k, 4) for k in range(16)]
    for i, x in enumerate(lanes_x):
        y_a, y_b = (0.088, -0.108) if i % 2 else (-0.108, 0.088)
        move([x, y_a, TABLE_TOP + 0.037], down, speed=0.25, wipe=True)
        move([x, y_b, TABLE_TOP + 0.037], down, speed=0.25, wipe=True)
    for y in (-0.085, -0.045, -0.005, 0.035, 0.075):
        move([-0.090, y, TABLE_TOP + 0.037], down, speed=0.25, wipe=True)
        move([0.135, y, TABLE_TOP + 0.037], down, speed=0.25, wipe=True)

    stain_after = float(wiping.read()["surfaces"][0]["remaining"])

    # 3. Park sponge neatly on the ceramic dish at [-0.22, 0.22]
    move([cur_pos[0], cur_pos[1], TABLE_TOP + 0.14], down, speed=0.34)
    move([-0.22, 0.22, TABLE_TOP + 0.14], down, speed=0.34)
    move([-0.22, 0.22, TABLE_TOP + 0.046], down, speed=0.20)
    set_grip(GRIP_OPEN, hold=22)
    move([-0.22, 0.22, TABLE_TOP + 0.16], down, speed=0.34)

    # 4. Grasp tipped-over amber glass syrup bottle & set it cleanly upright
    with execution.read_state() as st:
        bq = st.body_q.numpy()[bottle_idx]
        b_pos = bq[:3].copy()
        b_rot = Rotation.from_quat(bq[3:7])
    b_axis = b_rot.apply([0.0, 0.0, 1.0])
    b_yaw = math.atan2(b_axis[1], b_axis[0])
    rot_grab = Rotation.from_euler("z", b_yaw + math.pi * 0.5, degrees=False) * down
    axis_horiz = np.array([b_axis[0], b_axis[1], 0.0])
    axis_horiz /= max(np.linalg.norm(axis_horiz), 1e-6)
    rot_axis = np.cross(axis_horiz, np.array([0.0, 0.0, 1.0]))
    rot_axis /= max(np.linalg.norm(rot_axis), 1e-6)
    r_stand = Rotation.from_rotvec(rot_axis * (math.pi * 0.5))
    rot_upright = r_stand * rot_grab

    # Pad center is 19 mm above TCP along gripper -Z -> TCP at TABLE_TOP + 0.022 keeps pads clear of tabletop
    g_pt = b_pos - 0.005 * axis_horiz
    move([g_pt[0], g_pt[1], TABLE_TOP + 0.18], rot_grab, speed=0.32)
    move([g_pt[0], g_pt[1], TABLE_TOP + 0.022], rot_grab, speed=0.16)
    set_grip(GRIP_BOTTLE, hold=32)

    move([g_pt[0], g_pt[1], TABLE_TOP + 0.22], rot_grab, speed=0.24)
    move([0.08, 0.14, TABLE_TOP + 0.24], rot_upright, speed=0.18)
    move([0.08, 0.14, TABLE_TOP + 0.095], rot_upright, speed=0.14)
    set_grip(GRIP_OPEN, hold=26)

    move([-0.06, 0.14, TABLE_TOP + 0.13], rot_upright, speed=0.22)
    move([home[0] - 0.06, home[1] - 0.06, home[2] + 0.05], down, speed=0.26)
    sim_step(40)
    bottle_after = _bottle_state(execution, bottle_idx)

    result: dict = {
        "steps": execution.step_count,
        "sim_time_s": round(execution.step_count / 60.0, 2),
        "step_ms_mean": round(float(np.mean(step_times) * 1000.0), 3),
        "step_ms_p95": round(float(np.percentile(step_times, 95) * 1000.0), 3),
        "stain_before": round(stain_before, 4),
        "stain_after": round(stain_after, 4),
        "stain_removed_pct": round((1.0 - stain_after / max(stain_before, 1e-6)) * 100.0, 1),
        "bottle_before": bottle_before,
        "bottle_after": bottle_after,
    }

    if audit and q_hist:
        sp = np.asarray(sponge_pos_hist)
        sp_disp = np.linalg.norm(np.diff(sp, axis=0), axis=1)
        sp_moving = np.where(sp_disp > 5e-4)[0]
        sp_contact = [i for i in sp_moving if sponge_rob_contacts[i + 1][0] > 0 or sponge_rob_contacts[i][0] > 0]
        sp_forces = [f for n, f in sponge_rob_contacts if n > 0]

        bp = np.asarray(bottle_pos_hist)
        bp_disp = np.linalg.norm(np.diff(bp, axis=0), axis=1)
        bp_moving = np.where(bp_disp > 5e-4)[0]
        bp_contact = [i for i in bp_moving if bottle_rob_contacts[i + 1][0] > 0 or bottle_rob_contacts[i][0] > 0]
        bp_forces = [f for n, f in bottle_rob_contacts if n > 0]

        Q = np.asarray(q_hist)
        dQ = np.diff(Q, axis=0) * 60.0
        ddQ = np.diff(dQ, axis=0) * 60.0

        result["physical_honesty"] = {
            "sponge_moving_steps": int(len(sp_moving)),
            "sponge_contact_moving_steps": int(len(sp_contact)),
            "sponge_contact_pct": round(100.0 * len(sp_contact) / max(len(sp_moving), 1), 1),
            "sponge_robot_force_max_N": round(max(sp_forces, default=0.0), 2),
            "sponge_robot_force_mean_N": round(float(np.mean(sp_forces)) if sp_forces else 0.0, 2),
            "sponge_table_wipe_force_max_N": round(max(sponge_tbl_forces, default=0.0), 2),
            "bottle_moving_steps": int(len(bp_moving)),
            "bottle_contact_moving_steps": int(len(bp_contact)),
            "bottle_contact_pct": round(100.0 * len(bp_contact) / max(len(bp_moving), 1), 1),
            "bottle_robot_force_max_N": round(max(bp_forces, default=0.0), 2),
            "bottle_robot_force_mean_N": round(float(np.mean(bp_forces)) if bp_forces else 0.0, 2),
            "robot_self_collision_max_N": round(robot_self_max_n, 3),
            "robot_scene_collision_max_N": round(robot_scene_max_n, 3),
            "robot_scene_hits": robot_scene_hits,
        }
        result["motion_smoothness"] = {
            "arm_vel_max_radps": round(float(np.abs(dQ).max()), 3),
            "arm_vel_p95_radps": round(float(np.percentile(np.abs(dQ), 95)), 3),
            "arm_acc_max_radps2": round(float(np.abs(ddQ).max()), 3),
            "arm_acc_p95_radps2": round(float(np.percentile(np.abs(ddQ), 95)), 3),
        }

    if samples is not None:
        dts = np.diff(sample_times_s)
        expected_dt = record_every / 60.0
        result["video_timing"] = {
            "control_hz": 60,
            "record_every": record_every,
            "sample_count": len(samples),
            "sample_dt_s": round(expected_dt, 6),
            "dt_max_err_s": round(float(np.abs(dts - expected_dt).max()) if len(dts) else 0.0, 8),
        }

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=HERE / "scene.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--samples", type=Path, help="Write ars.samples.v1 recording")
    parser.add_argument("--metrics", type=Path, help="Write JSON performance & physics metrics")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg, _ = load_project(args.scene)
    execution = compile_scene(cfg, device=args.device, use_cuda_graph=False, cache=args.cache)
    load_s = round(time.perf_counter() - t0, 3)
    try:
        samples = [execution.snapshot()] if args.samples else None
        result = run_cafe_cleaning(execution, samples=samples)
        result["load_s"] = load_s
        result["device"] = args.device
        result["peak_vram_mib"] = _gpu_vram_mib()
        if samples is not None:
            from ars.base.records.samples import write_samples
            args.samples.parent.mkdir(parents=True, exist_ok=True)
            write_samples(args.samples, samples)
            result["sample_count"] = len(samples)
        print(json.dumps(result, indent=2))
        if args.metrics:
            args.metrics.parent.mkdir(parents=True, exist_ok=True)
            args.metrics.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        execution.close()


if __name__ == "__main__":
    main()
