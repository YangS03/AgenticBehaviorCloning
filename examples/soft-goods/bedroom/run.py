"""Bimanual ALOHA towel-folding run and R3/R4 physics audit baseline for examples/soft-goods/bedroom.

Executes a real-contact (no welding/pinning) bimanual fold of the FBA cotton terry
towel on the hotel bedroom folding bench, logs physical-honesty (FBA soft-rigid
contact reactions), collision-free (MuJoCo rigid self/scene collisions), smooth
joint kinematics, and load/VRAM/step performance metrics, and optionally writes
an ars.samples.v1 recording for rendering with `ars video`.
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
from ars.world.robots.tcp import TcpSolver, pose
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.720
OPEN_GRIP = 0.037
CLOSE_GRIP = 0.009


def _gpu_vram_mib() -> float:
    import os
    import subprocess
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


def _span(execution, name: str) -> tuple[int, int]:
    for n, start, end in execution.particle_spans:
        if n == name:
            return int(start), int(end)
    raise KeyError(name)


def _towel_span(execution) -> dict[str, float]:
    s0, s1 = _span(execution, "towel")
    with execution.read_state() as st:
        q = st.particle_q.numpy()[s0:s1]
    return {
        "x_min": round(float(q[:, 0].min()), 4),
        "x_max": round(float(q[:, 0].max()), 4),
        "y_min": round(float(q[:, 1].min()), 4),
        "y_max": round(float(q[:, 1].max()), 4),
        "z_min": round(float(q[:, 2].min()), 4),
        "z_max": round(float(q[:, 2].max()), 4),
        "y_extent": round(float(q[:, 1].max() - q[:, 1].min()), 4),
    }


def _read_rigid_collisions(execution, robot_body_ids: set[int]) -> tuple[float, float, list[str]]:
    """Read exact MuJoCo rigid contact forces: (robot_self_max_N, robot_scene_max_N, pairs)."""
    rigid = getattr(execution.solver, "rigid", execution.solver)
    m = rigid.mj_model
    self_max = 0.0
    scene_max = 0.0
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


def fold_towel(execution, *, samples: list | None = None, record_every: int = 2) -> dict:
    """Bimanual ALOHA grasps the front terry towel crest, lifts, folds in half, and releases cleanly."""
    ik_l = TcpSolver(execution, "aloha", "left")
    ik_r = TcpSolver(execution, "aloha", "right")
    home_l = pose(execution, ik_l.description)
    home_r = pose(execution, ik_r.description)
    grip_l = ik_l.description["channels"]["gripper"]["actuators"][0]
    grip_r = ik_r.description["channels"]["gripper"]["actuators"][0]

    # Identify robot body indices in both MuJoCo (rigid collisions) and Newton (FBA soft-rigid reactions)
    rigid = getattr(execution.solver, "rigid", execution.solver)
    mj_m = rigid.mj_model
    mj_robot_bodies = {i for i in range(1, mj_m.nbody) if "aloha" in mj_m.body(i).name}
    newton_robot_bodies = {i for i, lbl in enumerate(execution.model.body_label) if "aloha" in lbl}

    # Identify all ALOHA arm (non-gripper) joint indices in Newton joint_q for velocity/acceleration smoothness telemetry
    arm_dof_indices = [
        i for i, lbl in enumerate(execution.model.joint_label)
        if "aloha" in lbl and "finger" not in lbl and "gripper" not in lbl
    ]
    # Note: joint_q has 1 scalar per hinge/slide joint; map joint index -> q_start
    j_qstart = execution.model.joint_q_start.numpy()
    j_dof_dim = np.diff(np.append(j_qstart, execution.model.joint_coord_count))
    act_to_dof: list[int] = []
    for ji in arm_dof_indices:
        if int(j_dof_dim[ji]) == 1:
            act_to_dof.append(int(j_qstart[ji]))

    # Gentle wrist pitch (~16 deg) keeps lower fingertips safely above the folding tabletop (0.0 N table contact)
    rot_l_home = Rotation.from_quat(home_l[3:])
    rot_r_home = Rotation.from_quat(home_r[3:])
    rot_l_grasp = Rotation.from_euler("y", 16.0, degrees=True) * rot_l_home
    rot_r_grasp = Rotation.from_euler("y", -16.0, degrees=True) * rot_r_home

    step_times: list[float] = []
    sample_times_s: list[float] = [float(execution.sim_time)] if samples is not None else []
    cur_l = [np.array(home_l[:3], dtype=float), rot_l_home]
    cur_r = [np.array(home_r[:3], dtype=float), rot_r_home]
    cur_grip = [OPEN_GRIP, OPEN_GRIP]
    prev_cmd: dict[str, float] = {}

    # Telemetry accumulators
    q_hist: list[np.ndarray] = []
    robot_self_max_N = 0.0
    robot_scene_max_N = 0.0
    collision_samples: list[str] = []

    towel_robot_contact_steps = 0
    towel_robot_contact_max_N = 0.0
    towel_robot_net_force_max_N = 0.0
    towel_robot_contact_peak_count = 0
    phase_active = False
    phase_steps = 0
    phase_contact_steps = 0

    def _read_arm_q() -> np.ndarray:
        with execution.read_state() as st:
            jq = st.joint_q.numpy()
        return np.array([float(jq[i]) for i in act_to_dof], dtype=np.float64) if act_to_dof else np.zeros(1)

    def _record_step_telemetry() -> None:
        nonlocal robot_self_max_N, robot_scene_max_N
        nonlocal towel_robot_contact_steps, towel_robot_contact_max_N, towel_robot_net_force_max_N, towel_robot_contact_peak_count
        nonlocal phase_steps, phase_contact_steps

        q_hist.append(_read_arm_q())
        s_max, sc_max, pairs = _read_rigid_collisions(execution, mj_robot_bodies)
        if s_max > robot_self_max_N:
            robot_self_max_N = s_max
        if sc_max > robot_scene_max_N:
            robot_scene_max_N = sc_max
        if pairs and len(collision_samples) < 8:
            collision_samples.append(f"step={execution.step_count}:" + ",".join(pairs[:2]))

        # FBA soft-rigid reactions: real particle-on-robot-finger forces
        soft = getattr(execution.solver, "soft", None)
        if soft is not None and getattr(soft, "_reaction_valid", False):
            rx = soft.contact_reactions(dt=soft._reaction_dt, sample_time=execution.sim_time)
            if rx.valid and len(rx.body_indices) > 0:
                rmask = np.isin(rx.body_indices, list(newton_robot_bodies))
                cnt = int(rmask.sum())
                if cnt > 0:
                    rf = rx.forces[rmask]
                    # Total scalar contact load (captures opposing clamping forces) & net vector lift force
                    f_clamp = float(np.linalg.norm(rf, axis=1).sum())
                    f_net = float(np.linalg.norm(rf.sum(axis=0)))
                    towel_robot_contact_steps += 1
                    towel_robot_contact_max_N = max(towel_robot_contact_max_N, f_clamp)
                    towel_robot_net_force_max_N = max(towel_robot_net_force_max_N, f_net)
                    towel_robot_contact_peak_count = max(towel_robot_contact_peak_count, cnt)
                    if phase_active:
                        phase_contact_steps += 1
        if phase_active:
            phase_steps += 1

    def sim_step(n: int = 1) -> None:
        for _ in range(n):
            t0 = time.perf_counter()
            execution.step(1)
            step_times.append(time.perf_counter() - t0)
            _record_step_telemetry()
            if samples is not None and execution.step_count % record_every == 0:
                samples.append(execution.snapshot())
                sample_times_s.append(float(execution.sim_time))

    def _apply_smooth_controls(target_controls: dict[str, float], max_dq: float = 0.045) -> None:
        if not prev_cmd:
            smoothed = dict(target_controls)
        else:
            smoothed = {}
            for k, v in target_controls.items():
                if k in (grip_l, grip_r):
                    smoothed[k] = float(v)
                else:
                    p = prev_cmd.get(k, float(v))
                    dv = float(v) - p
                    if abs(dv) > max_dq:
                        smoothed[k] = p + math.copysign(max_dq, dv)
                    else:
                        smoothed[k] = float(v)
        prev_cmd.update(smoothed)
        execution.robots.set_actuator_controls("aloha", smoothed)

    def set_grippers(gl: float, gr: float, hold_steps: int = 20) -> None:
        cur_grip[0], cur_grip[1] = gl, gr
        prev_cmd[grip_l] = gl
        prev_cmd[grip_r] = gr
        execution.robots.set_actuator_controls("aloha", {grip_l: gl, grip_r: gr})
        sim_step(hold_steps)

    def move_both(target_l, rot_l, target_r, rot_r, duration_s: float = 0.8) -> None:
        p0_l, r0_l = cur_l
        p0_r, r0_r = cur_r
        p1_l = np.asarray(target_l, dtype=float)
        p1_r = np.asarray(target_r, dtype=float)
        sl_l = Slerp([0.0, 1.0], Rotation.concatenate([r0_l, rot_l]))
        sl_r = Slerp([0.0, 1.0], Rotation.concatenate([r0_r, rot_r]))
        n_ticks = max(10, int(round(duration_s * 60 / 2)))
        for k in range(1, n_ticks + 1):
            u = 0.5 * (1.0 - math.cos(math.pi * k / n_ticks))
            pl = p0_l + (p1_l - p0_l) * u
            pr = p0_r + (p1_r - p0_r) * u
            ql = sl_l(u).as_quat()
            qr = sl_r(u).as_quat()
            in_l = ik_l.solve([*pl, *ql])["inputs"]
            in_r = ik_r.solve([*pr, *qr])["inputs"]
            controls = {**in_l, **in_r, grip_l: cur_grip[0], grip_r: cur_grip[1]}
            _apply_smooth_controls(controls)
            sim_step(2)
        cur_l[:] = p1_l, rot_l
        cur_r[:] = p1_r, rot_r

    # 1. Open grippers and let towel + soft sponge settle naturally onto the table
    set_grippers(OPEN_GRIP, OPEN_GRIP, hold_steps=20)
    initial_span = _towel_span(execution)

    # Read settled towel Z-pleat crest height near left/right pinch spots (y_world ~ -0.614)
    s0, s1 = _span(execution, "towel")
    with execution.read_state() as st:
        pts = st.particle_q.numpy()[s0:s1]
    front_mask = np.abs(pts[:, 1] - (-0.614)) < 0.025
    crest_z = float(np.percentile(pts[front_mask, 2], 95)) if front_mask.any() else TABLE_TOP + 0.012
    # Keep TCP >= TABLE_TOP + 0.032 (0.752 m at 16 deg pitch): generous +4 mm margin above table (0.0 N guaranteed)
    # while pinching deeply into the self-supported 3-layer Z-pleat gather (~11-12 mm tall)
    grasp_z = max(TABLE_TOP + 0.032, crest_z + 0.018)

    # 2. Pre-grasp smoothly above left & right front pleat points
    move_both(
        [-0.042, -0.614, grasp_z + 0.068], rot_l_grasp,
        [+0.142, -0.614, grasp_z + 0.068], rot_r_grasp,
        duration_s=0.65,
    )
    # 3. Descend smoothly around the front Z-pleat gather (0.65 s avoids PD sag onto tabletop)
    move_both(
        [-0.042, -0.614, grasp_z], rot_l_grasp,
        [+0.142, -0.614, grasp_z], rot_r_grasp,
        duration_s=0.65,
    )
    # 4. Close both grippers on the terry towel (pure FBA friction contact — no weld/pin/attach)
    phase_active = True
    set_grippers(CLOSE_GRIP, CLOSE_GRIP, hold_steps=22)

    # 5. Low anchored lift: lift front edge ~9 cm so the back half remains anchored by friction on the table
    move_both(
        [-0.042, -0.595, TABLE_TOP + 0.095], rot_l_grasp,
        [+0.142, -0.595, TABLE_TOP + 0.095], rot_r_grasp,
        duration_s=0.65,
    )
    mid_lift_span = _towel_span(execution)

    # 6. Arc gently over the anchored crease (y ~ -0.54) onto the back half (y ~ -0.44)
    move_both(
        [-0.042, -0.535, TABLE_TOP + 0.102], rot_l_grasp,
        [+0.142, -0.535, TABLE_TOP + 0.102], rot_r_grasp,
        duration_s=0.60,
    )
    move_both(
        [-0.042, -0.482, TABLE_TOP + 0.068], rot_l_grasp,
        [+0.142, -0.482, TABLE_TOP + 0.068], rot_r_grasp,
        duration_s=0.60,
    )
    # Lay gently down above folded back half so front flap lands squarely on back edge (-0.44) without overshooting
    move_both(
        [-0.042, -0.475, TABLE_TOP + 0.046], rot_l_grasp,
        [+0.142, -0.475, TABLE_TOP + 0.046], rot_r_grasp,
        duration_s=0.40,
    )
    phase_active = False

    # 7. Clean snag-free release: open jaws wide, pause for gravity drop, then slide HORIZONTALLY
    #    outward past the towel's +-X edges (ALOHA fingertips reach ~5 cm past TCP!) BEFORE lifting up!
    set_grippers(OPEN_GRIP, OPEN_GRIP, hold_steps=22)
    move_both(
        [-0.180, -0.475, TABLE_TOP + 0.058], rot_l_grasp,
        [+0.280, -0.475, TABLE_TOP + 0.058], rot_r_grasp,
        duration_s=0.55,
    )
    move_both(
        [-0.180, -0.470, TABLE_TOP + 0.190], rot_l_home,
        [+0.280, -0.470, TABLE_TOP + 0.190], rot_r_home,
        duration_s=0.45,
    )
    move_both(home_l[:3], rot_l_home, home_r[:3], rot_r_home, duration_s=0.60)
    sim_step(24)
    final_span = _towel_span(execution)

    # Joint smoothness statistics (dt = 1/60 s)
    q_arr = np.asarray(q_hist, dtype=np.float64)
    dt_step = 1.0 / 60.0
    dq = np.diff(q_arr, axis=0) if len(q_arr) > 1 else np.zeros((1, q_arr.shape[1]))
    vel = np.abs(dq) / dt_step
    acc = np.abs(np.diff(dq, axis=0)) / (dt_step ** 2) if len(dq) > 1 else np.zeros((1, q_arr.shape[1]))

    # Sample timestamp uniformity check
    dt_max_err = 0.0
    if samples is not None and len(sample_times_s) > 2:
        dts = np.diff(np.asarray(sample_times_s, dtype=np.float64))
        expected_dt = record_every / 60.0
        dt_max_err = float(np.max(np.abs(dts - expected_dt)))

    return {
        "steps": execution.step_count,
        "sim_time_s": round(execution.step_count / 60.0, 2),
        "step_ms_mean": round(float(np.mean(step_times) * 1000.0), 3),
        "step_ms_p95": round(float(np.percentile(step_times, 95) * 1000.0), 3),
        "grasp_z": round(grasp_z, 4),
        "crest_z": round(crest_z, 4),
        "initial_towel": initial_span,
        "mid_lift_towel": mid_lift_span,
        "final_towel": final_span,
        "fold_ratio_y": round(final_span["y_extent"] / max(initial_span["y_extent"], 1e-6), 3),
        "towel_robot_contact_steps": towel_robot_contact_steps,
        "towel_robot_contact_max_N": round(towel_robot_contact_max_N, 3),
        "towel_robot_net_force_max_N": round(towel_robot_net_force_max_N, 3),
        "towel_robot_contact_peak_count": towel_robot_contact_peak_count,
        "towel_grasp_lift_contact_frac": round(phase_contact_steps / max(phase_steps, 1), 3),
        "robot_self_collision_max_N": round(robot_self_max_N, 3),
        "robot_scene_collision_max_N": round(robot_scene_max_N, 3),
        "collision_samples": collision_samples,
        "arm_joint_vel_max_rad_s": round(float(vel.max()), 3),
        "arm_joint_vel_p95_rad_s": round(float(np.percentile(vel, 95)), 3),
        "arm_joint_acc_max_rad_s2": round(float(acc.max()), 3),
        "arm_joint_acc_p95_rad_s2": round(float(np.percentile(acc, 95)), 3),
        "arm_joint_smooth_max_step_rad": round(float(np.abs(dq).max()), 4),
        "sample_dt_max_err_s": round(dt_max_err, 6),
    }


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
        result = fold_towel(execution, samples=samples)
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
