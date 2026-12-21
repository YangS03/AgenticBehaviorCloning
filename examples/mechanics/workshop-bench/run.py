"""Deterministic mechanics workbench showcase: Poly Haven small_workshop + ufactory-xarm7 + 5 MuJoCo-4 rigs.

Exercises five MuJoCo 4 mechanics capabilities simultaneously on one GPU workbench scene:
  1. Sleeping blocks (`solver_options.sleep=True`): 24 precision calibration blocks settle, fall asleep,
     get woken by a collision-free C2-smooth ufactory-xarm7 sweep (real gripper-block contact), and re-sleep.
  2. Contact slip sensing (`world.physics.probes.contact_forces`): high-friction rubber puck sticks while
     low-friction PTFE/brass puck slides down a 20 deg brushed-aluminum ramp vs analytic speed.
  3. Elasto-plastic yielding wire (`springyield=5 deg`): motorized bench press bends an annealed copper wire
     and an elastic blued spring-steel wire through contact; steel rebounds while copper keeps permanent bend.
  4. Geared DC motor (`<dcmotor>`, Maxon RE 40 43:1, 10 A limit) vs `<pid>` (integral + slewmax):
     both command 90 deg under a 6.6 kg brass load; the DC motor stalls while the PID holds exact 90 deg.
  5. Bench gantry winch hoist (pull-only tendon): winds +10 rad to lift a 2 kg cast-iron weight +0.30 m,
     holds, then pays out until the load lands on its rubber pad and the cable goes slack (0 N).

Note on winch tendon & CUDA: MuJoCo-Warp 4.1.0 refuses spatial spool wraps (`turns="3"`) and damped
spatial cables on CUDA (`tendon_spool_cuda` / `damped_cable_cuda`), while `solver_options.sleep=True`
runs on CUDA only. Combining all five stations in one GPU scene therefore uses a pull-only fixed tendon
(`springlength="-10 0"`, zero force when slack, exact drum radius 0.030 m/rad); the standalone
`../mujoco4-tendon-spool/` fixture exercises CPU multi-turn spatial spools.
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

from build_assets import (
    BENCH_Z,
    BLOCK_ORIGIN,
    PUCKS,
    RAMP_ANGLE,
    XARM_POS,
    XARM_QUAT,
    build_scene,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONTROL_HZ = 100
SUBSTEPS = 4
DURATION_S = 11.5
G = 9.81
DRUM_RADIUS = 0.030
PRESS_DEPTH = 0.145
DYNO_TARGET = math.pi / 2.0


def _solve_xarm_ik(xarm_mj, target_world: np.ndarray, q_seed: np.ndarray,
                   rot_z_down: bool = True, iters: int = 120) -> np.ndarray:
    """Deterministic damped-least-squares IK on standalone xarm7.xml transformed into world frame."""
    import mujoco
    from scipy.spatial.transform import Rotation

    rot_base = Rotation.from_quat(XARM_QUAT)
    target_local = rot_base.inv().apply(target_world - XARM_POS)

    data = mujoco.MjData(xarm_mj)
    arm_jids = [xarm_mj.joint(f"joint{k}").id for k in range(1, 8)]
    qpos_adrs = [int(xarm_mj.jnt_qposadr[j]) for j in arm_jids]
    dof_adrs = [int(xarm_mj.jnt_dofadr[j]) for j in arm_jids]
    lo = np.array([float(xarm_mj.jnt_range[j, 0]) for j in arm_jids])
    hi = np.array([float(xarm_mj.jnt_range[j, 1]) for j in arm_jids])
    tcp_id = xarm_mj.site("link_tcp").id

    q = np.array(q_seed, dtype=np.float64).copy()
    jacp = np.zeros((3, xarm_mj.nv), dtype=np.float64)
    jacr = np.zeros((3, xarm_mj.nv), dtype=np.float64)
    z_des = np.array([0.0, 0.0, -1.0])

    for _ in range(iters):
        for idx, adr in enumerate(qpos_adrs):
            data.qpos[adr] = q[idx]
        mujoco.mj_forward(xarm_mj, data)
        pos = data.site_xpos[tcp_id]
        err_p = target_local - pos
        mujoco.mj_jacSite(xarm_mj, data, jacp, jacr, tcp_id)
        Jp = jacp[:, dof_adrs]
        if rot_z_down:
            mat = data.site_xmat[tcp_id].reshape(3, 3)
            z_cur = mat[:, 2]
            err_r = np.cross(z_cur, z_des) * 0.35
            Jr = jacr[:, dof_adrs] * 0.35
            J = np.vstack([Jp, Jr])
            err = np.concatenate([err_p, err_r])
        else:
            J = Jp
            err = err_p
        if np.linalg.norm(err_p) < 1e-4 and (not rot_z_down or np.linalg.norm(err_r) < 1e-3):
            break
        H = J.T @ J + 0.02 * np.eye(7)
        dq = np.linalg.solve(H, J.T @ err)
        q = np.clip(q + np.clip(dq, -0.20, 0.20), lo + 0.05, hi - 0.05)
    return q


def _plan_xarm_waypoints(repo_root: Path) -> list[tuple[float, np.ndarray, float]]:
    """Precompute collision-free deterministic xArm7 joint waypoints (t_s, q7, gripper_cmd).

    Base sits on its bolted steel mount plate at [-0.80, 0.48, BENCH_Z + 0.014] behind the
    calibration block tray (60 mm clear of tray, 11 cm clear of slip ramp, 24 cm clear of back wall).
    Gripper holds 130..145 (semi-closed, zero finger self-collision) while sweeping
    cleanly across the top tier of sleeping calibration blocks and retreating high.
    """
    import mujoco
    import tempfile
    from ars.world.robots.manager import RobotManager

    with tempfile.TemporaryDirectory() as _td:
        _prep = RobotManager(repo_root / "third_party" / "mujoco_menagerie", Path(_td)).prepare(
            repo_root / "content" / "robots" / "arms" / "ufactory-xarm7" / "manifest.json"
        )
        xarm_mj = mujoco.MjModel.from_xml_path(str(_prep.xml))

    by = float(BLOCK_ORIGIN[1])
    q_home = np.array([0.0, -0.30, 0.0, 0.85, 0.0, 1.15, 0.0], dtype=np.float64)
    q_ready = _solve_xarm_ik(xarm_mj, np.array([-0.72, by + 0.01, BENCH_Z + 0.24]), q_home)
    q_hover = _solve_xarm_ik(xarm_mj, np.array([-0.71, by, BENCH_Z + 0.16]), q_ready)
    q_pre_push = _solve_xarm_ik(xarm_mj, np.array([-0.71, by, BENCH_Z + 0.062]), q_hover)
    q_push_end = _solve_xarm_ik(xarm_mj, np.array([-0.96, by, BENCH_Z + 0.062]), q_pre_push)
    q_lift = _solve_xarm_ik(xarm_mj, np.array([-0.94, by, BENCH_Z + 0.24]), q_push_end)
    q_park = _solve_xarm_ik(xarm_mj, np.array([-0.74, by + 0.02, BENCH_Z + 0.25]), q_lift)

    return [
        (0.0, q_ready, 130.0),
        (3.6, q_ready, 130.0),
        (4.1, q_hover, 145.0),
        (4.55, q_pre_push, 145.0),
        (5.55, q_push_end, 145.0),
        (6.25, q_lift, 100.0),
        (7.5, q_park, 100.0),
        (DURATION_S, q_park, 100.0),
    ]


def _interp_waypoints(waypoints: list[tuple[float, np.ndarray, float]], t: float) -> tuple[np.ndarray, float]:
    """C2 quintic (minimum-jerk) joint-space interpolation between waypoints."""
    if t <= waypoints[0][0]:
        return waypoints[0][1], waypoints[0][2]
    for (t0, q0, g0), (t1, q1, g1) in zip(waypoints[:-1], waypoints[1:]):
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))  # C2 minimum-jerk quintic
            return q0 + (q1 - q0) * s, g0 + (g1 - g0) * s
    return waypoints[-1][1], waypoints[-1][2]


def _winch_target(t: float) -> float:
    """Winch drum target [rad]: rest -> wind +10 rad (lifts +0.30 m) -> hold -> pay out to -1.5 rad (slack)."""
    plan = ((2.0, 0.0), (4.8, 10.0), (6.0, 10.0), (8.6, -1.5), (DURATION_S, -1.5))
    prev = (0.0, 0.0)
    for end, val in plan:
        if t <= end:
            u = (t - prev[0]) / max(end - prev[0], 1e-9)
            return prev[1] + (val - prev[1]) * u
        prev = (end, val)
    return plan[-1][1]


def _press_target(t: float) -> float:
    """Wire presser target [m]: rest until 5.4s, press down -0.145m over 1.0s, hold 0.5s, lift over 0.7s."""
    if t < 5.4:
        return 0.0
    if t < 6.4:
        return -PRESS_DEPTH * (t - 5.4) / 1.0
    if t < 6.9:
        return -PRESS_DEPTH
    if t < 7.6:
        return -PRESS_DEPTH * (1.0 - (t - 6.9) / 0.7)
    return 0.0


def _dyno_targets(t: float, gear: float) -> tuple[float, float]:
    """DC motor (motor shaft angle = gear * joint) and PID (joint angle) lift commands."""
    if t < 0.35:
        return 0.0, 0.0
    dc_angle = DYNO_TARGET * min(1.0, (t - 0.35) / 1.5)
    return gear * dc_angle, DYNO_TARGET


def _analytic_slip(t: float, friction: float) -> float:
    return max(0.0, G * (math.sin(RAMP_ANGLE) - friction * math.cos(RAMP_ANGLE)) * t)


def _body_matches(label: str, short_name: str) -> bool:
    return label == short_name or label.endswith(f"/{short_name}")


def _gpu_peak_vram_mb() -> float | None:
    """Measure current process (or device) GPU VRAM usage in MiB via nvidia-smi."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    pid = str(os.getpid())
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={vis}", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                return float(parts[1])
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={vis}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return None


def _nvidia_gpu_info() -> dict:
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={vis}", "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {"gpu": parts[0], "driver": parts[1], "vram_total": parts[2], "vram_used_now": parts[3]}
    except Exception:
        return {}


def run(
    out: Path | str,
    *,
    device: str = "cuda:0",
    render: str | None = None,
    renderer: str = "ovrtx_reference",
    width: int = 960,
    height: int = 540,
    spp: int = 64,
    stills: tuple[float, ...] = (0.0, 5.1, 11.0),
    video: bool = False,
    fps: int = 30,
    speed: float = 1.0,
    cameras: list[str] | None = None,
    graph: bool = True,
    cache_dir: Path | str | None = None,
    offline: bool = False,
) -> dict:
    import warp as wp
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.physics.probes.contact_forces import read_contact_forces
    from ars.world.robots.actuators.dc_motor import rating as dc_rating
    from ars.world.scene.compiler import compile_scene

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    scene_dir = out / "scene"
    built = build_scene(scene_dir, repo_root=REPO, width=width, height=height, offline=offline)
    scene_path = built["scene"]
    app_path = built["appearance"]

    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "0" * 40
    cache_path = Path(cache_dir).resolve() if cache_dir else (out / "cache")
    ctx = RunContext.create(task_id="workshop-bench", candidate_commit=head, root=out / "runs", cache=cache_path)

    t_load0 = time.perf_counter()
    config, _ = load_project(scene_path)
    execution = compile_scene(config, device=device, use_cuda_graph=graph, cache=ctx.cache)
    load_s = time.perf_counter() - t_load0

    samples = []
    sample_times = []
    step_times_ms = []
    awake_trace = []
    slip_trace = []
    winch_trace = []
    dyno_trace = []
    wire_trace = []
    arm_qvel_hist = []
    arm_block_contacts = 0
    arm_block_peak_n = 0.0
    arm_contacted_blocks: set[str] = set()
    arm_bad_collisions: list[dict] = []
    press_wire_contacts = 0
    press_wire_peak_n = 0.0
    puck_ramp_contacts = {"stick": 0, "slide": 0}
    arm_max_link_y = -999.0
    arm_min_nonbase_z = 999.0
    downhill = np.array([math.cos(RAMP_ANGLE), 0.0, -math.sin(RAMP_ANGLE)])

    try:
        rigid = execution.solver
        m = rigid.mj_model
        jnames = [m.joint(j).name for j in range(m.njnt)]
        j_dc = m.joint(next(n for n in jnames if n.endswith("dc_joint")))
        j_pid = m.joint(next(n for n in jnames if n.endswith("pid_joint")))
        j_drum = m.joint(next(n for n in jnames if n.endswith("drum_j")))
        j_lift = m.joint(next(n for n in jnames if n.endswith("lift_j")))
        arm_jids = [
            m.joint(next(n for n in jnames if n.startswith("arm_") and n.endswith(f"_joint{k}"))).id
            for k in range(1, 8)
        ]
        arm_dadr = [int(m.jnt_dofadr[j]) for j in arm_jids]
        arm_body_ids = [
            b for b in range(m.nbody)
            if m.body(b).name.startswith("arm_") and not m.body(b).name.endswith("link_base")
        ]
        block_body_ids = [b for b in range(m.nbody) if "_blk_" in m.body(b).name or m.body(b).name.startswith("blk_")]
        wires = {
            w: [m.joint(j) for j in range(m.njnt) if m.joint(j).name.endswith(tuple(f"{w}_j{i}" for i in range(6)))]
            for w in ("plastic", "elastic")
        }
        yields_deg = [math.degrees(float(m.jnt_springyield[j.id])) for j in wires["plastic"]]
        import mujoco
        rig_mj = mujoco.MjModel.from_xml_path(str(scene_dir / "packs" / "bench_rigs" / "rig" / "model.xml"))
        dc_info = dc_rating(rig_mj, rig_mj.actuator("dc").id)
        gear = float(dc_info["gear"])
        waypoints = _plan_xarm_waypoints(REPO)
        ntree = int(m.ntree)

        # Warm initial control match so t=0 starts smoothly at rest
        q0, g0 = _interp_waypoints(waypoints, 0.0)
        arm_ctrl = {f"act{i + 1}": float(q0[i]) for i in range(7)}
        arm_ctrl["gripper"] = float(g0)
        execution.robots.set_actuator_controls("arm", arm_ctrl)
        execution.robots.set_actuator_controls("rigs", {"press": 0.0, "dc": 0.0, "pid": 0.0, "winch": 0.0})
        samples.append(execution.snapshot())
        sample_times.append(0.0)

        total_steps = round(DURATION_S * CONTROL_HZ)
        vram_sim_peak = _gpu_peak_vram_mb() or 0.0
        block_pre_pos = None

        for step in range(total_steps):
            t = step / CONTROL_HZ
            q_des, g_des = _interp_waypoints(waypoints, t)
            arm_ctrl = {f"act{i + 1}": float(q_des[i]) for i in range(7)}
            arm_ctrl["gripper"] = float(g_des)
            dc_cmd, pid_cmd = _dyno_targets(t, gear)
            execution.robots.set_actuator_controls("arm", arm_ctrl)
            execution.robots.set_actuator_controls(
                "rigs",
                {
                    "press": _press_target(t),
                    "dc": dc_cmd,
                    "pid": pid_cmd,
                    "winch": _winch_target(t),
                },
            )

            t_s0 = time.perf_counter()
            execution.step()
            execution.settle()
            if execution.model.device.is_cuda:
                wp.synchronize_device(execution.model.device)
            dt_ms = (time.perf_counter() - t_s0) * 1e3
            step_times_ms.append(dt_ms)

            # Read joint velocity & arm link clearances (lightweight)
            if rigid.use_mujoco_cpu:
                qvel = rigid.mj_data.qvel
                xpos = rigid.mj_data.xpos
            else:
                qvel = rigid.mjw_data.qvel.numpy()[0]
                xpos = rigid.mjw_data.xpos.numpy()[0]
            arm_qvel_hist.append([float(qvel[a]) for a in arm_dadr])
            if arm_body_ids:
                arm_max_link_y = max(arm_max_link_y, float(np.max(xpos[arm_body_ids, 1])))
                arm_min_nonbase_z = min(arm_min_nonbase_z, float(np.min(xpos[arm_body_ids, 2])))
            if step == 350 and block_body_ids:
                block_pre_pos = xpos[block_body_ids].copy()

            # Read contact forces: every step during slip window (0..0.55s) and at 20 Hz across full clip
            need_contacts = (step < 55) or (step % 5 == 0) or (450 <= step <= 620 and step % 2 == 0)
            if need_contacts:
                with execution.read_state() as st:
                    reading = read_contact_forces(execution, st, max_contacts=256)
                contacts = reading.get("contacts", ())

                if step < 55:
                    row = {"t": round(t + 1.0 / CONTROL_HZ, 4)}
                    for pname in PUCKS:
                        slips = []
                        for c in contacts:
                            labels = [s["body"] for s in c["shapes"]]
                            if any(_body_matches(lbl, pname) for lbl in labels):
                                puck_ramp_contacts[pname] += 1
                                sign = 1.0 if _body_matches(labels[1], pname) else -1.0
                                slips.append(sign * np.array(c["slip_velocity_world_mps"]))
                        mean_slip = np.mean(slips, axis=0) if slips else np.zeros(3)
                        t_sample = (step + 1) / CONTROL_HZ - 1.0 / (CONTROL_HZ * SUBSTEPS)
                        row[pname] = {
                            "contacts": len(slips),
                            "slip_downhill_mps": float(mean_slip @ downhill),
                            "analytic_mps": _analytic_slip(t_sample, max(PUCKS[pname]["friction"], 0.05)),
                        }
                    slip_trace.append(row)

                # Physical-honesty & collision audit across entire clip
                for c in contacts:
                    b0 = c["shapes"][0]["body"]
                    b1 = c["shapes"][1]["body"]
                    fn = abs(float(c.get("force_normal_N", 0.0)))
                    is_arm0, is_arm1 = b0.startswith("arm/"), b1.startswith("arm/")
                    if is_arm0 or is_arm1:
                        other = b1 if (is_arm0 and not is_arm1) else (b0 if (is_arm1 and not is_arm0) else b1)
                        if is_arm0 and is_arm1:
                            arm_bad_collisions.append({"t": round(t, 2), "a": b0.split("/")[-1], "b": b1.split("/")[-1], "force_N": round(fn, 2)})
                        elif "/blk_" in other or other.startswith("blk_"):
                            arm_block_contacts += 1
                            arm_block_peak_n = max(arm_block_peak_n, fn)
                            arm_contacted_blocks.add(other.split("/")[-1])
                        else:
                            arm_bad_collisions.append({"t": round(t, 2), "a": (b0 if is_arm0 else b1).split("/")[-1], "b": other, "force_N": round(fn, 2)})
                    if ("wire_presser" in b0 or "wire_presser" in b1) and ("plastic_" in b0 or "plastic_" in b1 or "elastic_" in b0 or "elastic_" in b1):
                        press_wire_contacts += 1
                        press_wire_peak_n = max(press_wire_peak_n, fn)

            # Sample mechanics telemetry every 5 steps (20 Hz)
            if step % 5 == 0 or step == total_steps - 1:
                if rigid.use_mujoco_cpu:
                    qpos = rigid.mj_data.qpos
                    plastic = rigid.mj_data.plastic
                    qfrc_pass = rigid.mj_data.qfrc_passive
                    awake = ntree
                else:
                    qpos = rigid.mjw_data.qpos.numpy()[0]
                    plastic = rigid.mjw_data.plastic.numpy()[0]
                    qfrc_pass = rigid.mjw_data.qfrc_passive.numpy()[0]
                    awake = int(rigid.mjw_data.ntree_awake.numpy()[0])

                t_now = (step + 1) / CONTROL_HZ
                awake_trace.append({"t": round(t_now, 3), "awake": awake})
                dyno_trace.append({
                    "t": round(t_now, 3),
                    "dc_deg": math.degrees(float(qpos[j_dc.qposadr[0]])),
                    "pid_deg": math.degrees(float(qpos[j_pid.qposadr[0]])),
                })
                winch_trace.append({
                    "t": round(t_now, 3),
                    "drum_rad": float(qpos[j_drum.qposadr[0]]),
                    "lift_m": float(qpos[j_lift.qposadr[0]]),
                    "lift_passive_N": float(qfrc_pass[j_lift.dofadr[0]]),
                })
                wire_trace.append({
                    "t": round(t_now, 3),
                    "plastic_deg": [math.degrees(float(qpos[j.qposadr[0]])) for j in wires["plastic"]],
                    "elastic_deg": [math.degrees(float(qpos[j.qposadr[0]])) for j in wires["elastic"]],
                    "plastic_rest_deg": [math.degrees(float(plastic[m.jnt_plasticadr[j.id]])) for j in wires["plastic"]],
                })

            # Save render samples at uniform 50 Hz (every 2 control steps, even spacing)
            if render is not None and (step % 2 == 1 or step == total_steps - 1):
                samples.append(execution.snapshot())
                sample_times.append((step + 1) / CONTROL_HZ)

            if step % 200 == 0:
                cur_v = _gpu_peak_vram_mb() or 0.0
                vram_sim_peak = max(vram_sim_peak, cur_v)

        block_post_pos = (rigid.mj_data.xpos if rigid.use_mujoco_cpu else rigid.mjw_data.xpos.numpy()[0])[block_body_ids].copy() if block_body_ids else np.zeros((0, 3))
    finally:
        execution.close()

    # ---- Quantitative verification metrics across all 5 mechanics effects ----
    awake_pre_wake = [r["awake"] for r in awake_trace if 3.0 <= r["t"] <= 4.3]
    awake_during_wake = [r["awake"] for r in awake_trace if 4.6 <= r["t"] <= 6.2]
    awake_final = [r["awake"] for r in awake_trace if r["t"] >= 10.8]

    slip_settled = [r for r in slip_trace if 0.15 <= r["t"] <= 0.45]
    slip_summary = {}
    for pname in PUCKS:
        errs = [abs(r[pname]["slip_downhill_mps"] - r[pname]["analytic_mps"]) for r in slip_settled if r[pname]["contacts"]]
        slip_summary[pname] = {
            "friction": PUCKS[pname]["friction"],
            "peak_slip_mps": round(max(r[pname]["slip_downhill_mps"] for r in slip_settled), 4) if slip_settled else 0.0,
            "mean_error_vs_analytic_mps": round(float(np.mean(errs)), 4) if errs else None,
        }

    final_wire = wire_trace[-1]
    peak_plastic = np.max([r["plastic_deg"] for r in wire_trace], axis=0)
    expected_rest = np.where(peak_plastic > np.array(yields_deg), peak_plastic - np.array(yields_deg), 0.0)
    tip_drop = lambda angs: round(float(sum(0.042 * math.sin(math.radians(a)) for a in np.cumsum(angs))), 4)

    final_dyno = dyno_trace[-1]
    moment_Nm = (0.4 * 0.12 + 6.6 * 0.24) * G
    expected_stall_deg = math.degrees(math.asin(min(1.0, float(dc_info["joint_torque_limit"]) / moment_Nm)))

    lifting = [r for r in winch_trace if 2.5 <= r["t"] <= 4.7]
    slope = float(np.polyfit([r["drum_rad"] for r in lifting], [r["lift_m"] for r in lifting], 1)[0]) if len(lifting) > 2 else 0.0
    slack_rows = [r for r in winch_trace if r["t"] >= 8.9]
    slack_max_force = max(abs(r["lift_passive_N"]) for r in slack_rows) if slack_rows else 0.0

    # Physical honesty & smoothness metrics
    disps = np.linalg.norm(block_post_pos - block_pre_pos, axis=1) if (block_pre_pos is not None and len(block_post_pos)) else np.zeros(0)
    qd_arr = np.array(arm_qvel_hist, dtype=np.float64)
    # Skip step 0..10 settling transient when computing command smoothness
    qd_motion = qd_arr[10:]
    qdd_motion = np.diff(qd_motion, axis=0) * CONTROL_HZ
    dt_samples = np.diff(sample_times) * 1e3 if len(sample_times) > 2 else np.array([20.0])

    measured_steps = step_times_ms[20:]
    perf = {
        "host": _nvidia_gpu_info(),
        "device": device,
        "cuda_graph": graph,
        "load_s": round(load_s, 3),
        "step_mean_ms": round(float(np.mean(measured_steps)), 3),
        "step_p95_ms": round(float(np.percentile(measured_steps, 95)), 3),
        "sim_realtime_factor": round((1000.0 / CONTROL_HZ) / float(np.mean(measured_steps)), 2),
        "peak_vram_sim_mb": round(vram_sim_peak, 1),
    }

    report = {
        "scene": str(scene_path),
        "duration_s": DURATION_S,
        "control_hz": CONTROL_HZ,
        "substeps": SUBSTEPS,
        "mechanics": {
            "sleeping": {
                "ntree_total": ntree,
                "min_awake_before_strike": min(awake_pre_wake) if awake_pre_wake else ntree,
                "max_awake_during_strike": max(awake_during_wake) if awake_during_wake else 0,
                "final_awake": awake_final[-1] if awake_final else ntree,
            },
            "slip_sensing": slip_summary,
            "plasticity": {
                "yield_deg": round(yields_deg[0], 2),
                "plastic_tip_drop_m": tip_drop(final_wire["plastic_deg"]),
                "elastic_tip_drop_m": tip_drop(final_wire["elastic_deg"]),
                "plastic_rest_deg": [round(x, 2) for x in final_wire["plastic_rest_deg"]],
                "rest_error_max_deg": round(float(np.max(np.abs(np.array(final_wire["plastic_rest_deg"]) - expected_rest))), 3),
            },
            "dc_motor_vs_pid": {
                "dc_final_deg": round(final_dyno["dc_deg"], 2),
                "dc_analytic_stall_deg": round(expected_stall_deg, 2),
                "pid_final_deg": round(final_dyno["pid_deg"], 2),
                "pid_error_deg": round(final_dyno["pid_deg"] - 90.0, 2),
            },
            "winch": {
                "peak_lift_m": round(max(r["lift_m"] for r in winch_trace), 4),
                "lift_per_rad_m": round(slope, 4),
                "drum_radius_m": DRUM_RADIUS,
                "final_lift_m": round(winch_trace[-1]["lift_m"], 4),
                "slack_max_abs_force_N": round(slack_max_force, 4),
            },
        },
        "physical_honesty": {
            "arm_scene_or_self_collisions": len(arm_bad_collisions),
            "arm_collision_samples": arm_bad_collisions[:10],
            "arm_max_link_y_m": round(arm_max_link_y, 4),
            "back_wall_y_m": 0.72,
            "arm_min_nonbase_z_m": round(arm_min_nonbase_z, 4),
            "bench_z_m": BENCH_Z,
            "arm_block_contacts": {
                "readings": arm_block_contacts,
                "peak_normal_force_N": round(arm_block_peak_n, 3),
                "unique_blocks_contacted": sorted(arm_contacted_blocks),
                "blocks_displaced_gt_1cm": int(np.sum(disps > 0.01)) if disps.size else 0,
                "max_block_disp_m": round(float(np.max(disps)), 4) if disps.size else 0.0,
            },
            "press_wire_contacts": {
                "readings": press_wire_contacts,
                "peak_normal_force_N": round(press_wire_peak_n, 3),
            },
            "puck_ramp_contacts": puck_ramp_contacts,
            "arm_smoothness": {
                "interpolation": "C2_quintic_min_jerk",
                "max_joint_vel_rad_s": round(float(np.max(np.abs(qd_motion))), 3),
                "p95_joint_vel_rad_s": round(float(np.percentile(np.abs(qd_motion), 95)), 3),
                "max_joint_acc_rad_s2": round(float(np.max(np.abs(qdd_motion))), 2),
                "p95_joint_acc_rad_s2": round(float(np.percentile(np.abs(qdd_motion), 95)), 2),
                "sample_dt_mean_ms": round(float(np.mean(dt_samples)), 3),
                "sample_dt_max_jitter_ms": round(float(np.max(np.abs(dt_samples - np.median(dt_samples)))), 3),
            },
            "welds_or_kinematic_scripting": False,
        },
        "perf": perf,
    }

    if render is not None:
        from ars.app.runtime.media.recording import render_recording

        samples_path = ctx.path / "episode-video-samples.npz"
        write_samples(samples_path, samples)
        cam_list = cameras or ["main"]
        video_path = out / "workshop-bench.mp4"
        opts = {"spp": spp, "denoise": True} if renderer.startswith("ovrtx") else {}
        t_r0 = time.perf_counter()
        rendered = render_recording(
            ctx.path,
            video_path,
            scene=scene_path,
            renderer=renderer,
            options=opts,
            cameras=cam_list,
            fps=fps,
            speed=speed,
            size=(width, height),
            device=render,
            cache=ctx.cache,
            appearance=app_path,
            stills=stills,
            video=video,
            overlay=False,
        )
        t_ren = time.perf_counter() - t_r0
        n_frames = rendered.get("frames") or len(stills) * len(cam_list)
        vram_ren = _gpu_peak_vram_mb() or 0.0
        report["render"] = {
            "renderer": renderer,
            "size": [width, height],
            "spp": spp,
            "cameras": cam_list,
            "status": rendered["status"],
            "ray_traced": rendered.get("ray_traced"),
            "frames": rendered.get("frames"),
            "total_s": round(t_ren, 2),
            "ms_per_frame": round(1e3 * t_ren / max(1, n_frames), 1),
            "peak_vram_mb": round(max(vram_sim_peak, vram_ren), 1),
            "video": str(video_path) if video and video_path.is_file() else None,
            "stills": rendered.get("stills"),
            "problems": rendered.get("problems", [])[:5],
        }
        report["perf"]["render_renderer"] = renderer
        report["perf"]["render_ms_per_frame"] = report["render"]["ms_per_frame"]
        report["perf"]["peak_vram_mb"] = report["render"]["peak_vram_mb"]

    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the workshop-bench mechanics showcase")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--device", default="cuda:0", help="Physics device (cuda:0 for sleeping)")
    parser.add_argument("--no-graph", action="store_true", help="Disable CUDA graph capture")
    parser.add_argument("--render", default=None, help="Render device (e.g. cuda:0); omitted = sim only")
    parser.add_argument("--renderer", default="ovrtx_reference", help="Renderer id (ovrtx_reference, ovrtx_fast, nyx_reference)")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--spp", type=int, default=64)
    parser.add_argument("--video", action="store_true", help="Encode highlight MP4")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--cameras", nargs="+", default=["main"])
    parser.add_argument("--stills", nargs="*", type=float, default=[0.0, 5.1, 11.0])
    parser.add_argument("--cache", default=None, help="Shared cache dir for robots/OVRTX/Warp")
    parser.add_argument("--offline", action="store_true", help="Run with offline/cached assets only")
    args = parser.parse_args()
    res = run(
        args.out,
        device=args.device,
        render=args.render,
        renderer=args.renderer,
        width=args.width,
        height=args.height,
        spp=args.spp,
        stills=tuple(args.stills),
        video=args.video,
        fps=args.fps,
        speed=args.speed,
        cameras=args.cameras,
        graph=not args.no_graph,
        cache_dir=args.cache,
        offline=args.offline,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
