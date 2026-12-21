"""Lebombo living-room mobile-manipulator showcase: smooth drive and elbow-up contact pick.

Recreates Poly Haven 'lebombo' (CC0 1.0, https://polyhaven.com/a/lebombo) with real meshes
(ARS asset library simready CC-BY-4.0 / usdcraft Apache-2.0 -> Poly Haven CC0 -> Blender 4.5),
a composed wheeled mobile manipulator (agilex-ranger + 0.20 m column + kinova-gen3 + robotiq-2f85),
C2 minimum-jerk continuous elbow-up IK trajectories (no stop-go jerks), exact 25 fps / 100 Hz
frame timing (4 steps/frame at 1.0x speed), and pure contact+friction grasping (no welds/scripting).

    PYTHONPATH=src python examples/mobile-robots/living-room/run.py --out <dir> [--device cuda:0] [--renderer ovrtx_reference]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = REPO / "third_party/mujoco_menagerie"
SPEC = HERE / "ranger-gen3-2f85.json"
STACKED_SPEC = HERE / "ur10e-piper-stacked.json"

CONTROL_HZ = 100
TABLE_TOP_M = 0.750
CANISTER_HALF_H = 0.0560
# Partial closure of the 2F-85 on the 56 mm / 0.25 kg canister. The pack maps the command 0..255 to a finger target
# of 0..0.8655 rad, 8 % past the closed stop, so that a full close reaches the force limit on thin parts. The pads
# touch the canister near 82; each unit above adds about 7 N, and 255 squeezes with the full force of the gripper.
GRIP_CLOSE_CTRL = 85.5
DECK_FRONT_M = 0.624
START_X = -0.30
DRIVE_X = 0.75
TABLE_EDGE_M = 1.43
CANISTER_XY = [TABLE_EDGE_M + 0.20, 0.0]
LIFT_M = 0.16


def _look_at_quat(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> list[float]:
    from scipy.spatial.transform import Rotation

    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=float))
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return Rotation.from_matrix(np.column_stack([right, down, forward])).as_quat().tolist()


def _pinhole(cam_id: str, eye, target, width: int, height: int, fov_x_deg: float) -> dict:
    fx = 0.5 * width / np.tan(np.radians(fov_x_deg) * 0.5)
    return dict(
        id=cam_id,
        model="pinhole",
        width=width,
        height=height,
        intrinsics=dict(fx=float(fx), fy=float(fx), cx=(width - 1) * 0.5, cy=(height - 1) * 0.5),
        mount=dict(
            kind="world",
            position=[float(v) for v in eye],
            quaternion=_look_at_quat(np.asarray(eye, float), np.asarray(target, float)),
        ),
    )


def _gpu_vram_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        pid = os.getpid()
        total = 0.0
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                total += float(parts[1])
        if total > 0:
            return total
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    except Exception:
        pass
    return None


MOUNT_MESH = HERE / "mounts" / "ranger_gen3_mount.obj"


def compose_mobile(out: Path, cache: Path) -> dict:
    from ars.world.robots.parts.compose import compose_tree
    from ars.world.robots.parts.mounts import accepted, key

    spec = json.loads(SPEC.read_bytes())
    adapters = dict(accepted(REPO))
    k = key("content/robots/mobile_bases/agilex-ranger", "top_plate", "content/robots/arms/kinova-gen3", "base")
    base_adapter = adapters[k]
    # Keep the exact reviewed collision geometry & mass (group=3) and attach the Blender 4.5 CNC 4040 pedestal visual mesh (group=2).
    col_geoms = [{**g, "group": 3, "rgba": [0.66, 0.69, 0.73, 0.0]} for g in base_adapter["geometry"]]
    vis_geom = {
        "name": "ranger_gen3_pedestal_visual",
        "type": "mesh",
        "file": str(MOUNT_MESH.resolve()),
        "pos": list(base_adapter["mount"]["offset_m"]),
        "quat": [1.0, 0.0, 0.0, 0.0],
        "group": 2,
        "contype": 0,
        "conaffinity": 0,
        "density": 0,
        "rgba": [0.66, 0.69, 0.73, 1.0],
    }
    adapters[k] = {**base_adapter, "geometry": [vis_geom, *col_geoms]}
    return compose_tree(spec, out, repo=REPO, source_root=MODELS, cache_root=cache, control_hz=CONTROL_HZ, adapters=adapters)


def verify_stacked_spec(out: Path, cache: Path) -> dict:
    from ars.world.robots.parts.compose import compose_tree

    spec = json.loads(STACKED_SPEC.read_bytes())
    rep = compose_tree(spec, out, repo=REPO, source_root=MODELS, cache_root=cache, control_hz=50)
    return dict(
        spec="ur10e-piper-stacked.json",
        passed=all(r["passed"] for r in rep["home_contacts"]),
        warnings=len(rep.get("warnings", [])),
    )


def build_scene(pack: Path, out: Path) -> Path:
    """Create scene.json in `out` referencing this showcase's packs, looks, textures, and elbow_up.py."""
    from ars.world.robots.adapters.verified import scene_options
    from ars.world.robots.manager import RobotManager
    from ars.world.robots.parts.verification import ground_at_home

    for sub in ("packs", "textures", "evidence"):
        dst = out / sub
        if not dst.exists():
            shutil.copytree(HERE / sub, dst)
    if not (out / "elbow_up.py").exists():
        shutil.copy2(HERE / "elbow_up.py", out / "elbow_up.py")

    manifest = pack / "manifest.json"
    options = json.loads((pack / "provenance.json").read_bytes())["physics_verification"]["options"]
    prepared = RobotManager(pack, out / "cache").prepare(manifest, reference_assets=True)
    z0 = float(ground_at_home(prepared))

    def pack_entry(name: str, pos, quat=(0, 0, 0, 1)) -> dict:
        mp = HERE / "packs" / name / "manifest.json"
        return dict(
            name=name,
            pack=f"packs/{name}/manifest.json",
            pack_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
            source_root="packs",
            position=list(pos),
            quaternion=list(quat),
        )

    lighting = dict(
        key_light=False,
        environment=dict(
            hdr=(REPO / "content/environments/lebombo_2k.hdr").as_posix(),
            multiplier=0.88,
            rotation_deg=265.0,
        ),
        lights=[
            dict(
                type="directional",
                direction=[0.66, -0.54, -0.52],
                color=[1.0, 0.982, 0.942],
                intensity_lux=145.0,
                angular_diameter_deg=0.75,
            ),
            dict(
                type="area",
                position=[1.20, 2.16, 1.12],
                size=2.65,
                size_y=1.55,
                quaternion=[0.7071068, 0.0, 0.0, 0.7071068],
                color=[0.91, 0.96, 1.0],
                intensity_lm=430.0,
                camera_visible=False,
            ),
            dict(
                type="area",
                position=[0.55, -0.20, 2.66],
                size=3.4,
                size_y=2.6,
                quaternion=[0.0, 0.0, 0.0, 1.0],
                color=[0.93, 0.96, 1.0],
                intensity_lm=55.0,
                camera_visible=False,
            ),
        ],
        view=dict(tone_mapper="Neutral", exposure_ev=0.38),
    )

    document = dict(
        schema_version=1,
        solver="mujoco",
        control_hz=CONTROL_HZ,
        ground_height=z0,
        ground_friction=0.8,
        contact_gap=0,
        bodies=[],
        statics=[],
        objects=[
            pack_entry("room", [0.0, 0.0, z0]),
            pack_entry("furniture", [0.0, 0.0, z0]),
            pack_entry("canister", [CANISTER_XY[0], CANISTER_XY[1], z0 + TABLE_TOP_M + CANISTER_HALF_H]),
        ],
        robots=[
            dict(
                name="robot",
                pack=str(manifest),
                source_root=str(pack),
                position=[START_X, 0.0, 0.0],
                quaternion=[0, 0, 0, 1],
                ik=dict(
                    backend="local_lm",
                    options=dict(max_joint_jump=0.5),
                    objective=dict(path="elbow_up.py", params=dict(centre_blend=0.5, elbow_margin=0.08, elbow_weight=0.4)),
                ),
            )
        ],
        lighting=lighting,
        camera_rig=dict(
            schema="ars.camera-rig.v1",
            cameras=[
                _pinhole("hero", [-1.35, -1.65, z0 + 1.32], [1.28, 0.92, z0 + 0.90], 960, 600, 76.0),
                _pinhole("ref_match", [-1.45, -0.82, z0 + 1.36], [1.15, 2.32, z0 + 0.98], 800, 500, 84.0),
                _pinhole("grasp", [0.85, -1.05, z0 + 1.24], [1.66, 0.05, z0 + 0.86], 960, 600, 54.0),
                _pinhole("mezzanine", [2.15, 1.55, z0 + 1.42], [-0.15, -1.75, z0 + 0.92], 800, 500, 74.0),
            ],
        ),
    )
    document.update(scene_options(options, CONTROL_HZ))
    scene_path = out / "scene.json"
    scene_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return scene_path


def top_down(yaw: float) -> list[float]:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("zx", [yaw, np.pi]).as_quat().tolist()


def _min_jerk(u: np.ndarray | float) -> np.ndarray | float:
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _analyze_smoothness(arm_q_hist: list[np.ndarray], phase_ranges: dict[str, tuple[int, int]], dt: float) -> dict:
    """Compute joint velocity, acceleration, jerk profiles and check absence of stop-go pauses."""
    q = np.asarray(arm_q_hist, dtype=float)
    vel = np.diff(q, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    speed_norm = np.linalg.norm(vel, axis=1)

    phases = {}
    for pname, (i0, i1) in phase_ranges.items():
        s0, s1 = max(0, i0), min(len(vel), i1 - 1)
        if s1 <= s0 + 4:
            continue
        sp = speed_norm[s0:s1]
        v_max = float(np.max(np.abs(vel[s0:s1])))
        a_max = float(np.max(np.abs(acc[max(0, s0) : min(len(acc), s1 - 1)])))
        j_rms = float(np.sqrt(np.mean(jerk[max(0, s0) : min(len(jerk), s1 - 2)] ** 2)))
        # Check interior [20%, 80%] of active motion phase for stop-go stalls (bell curve s'(0.20)/peak = 0.41)
        n = len(sp)
        mid = sp[int(0.20 * n) : int(0.80 * n)]
        peak_sp = float(np.max(sp))
        min_mid_ratio = float(np.min(mid) / peak_sp) if peak_sp > 1e-4 and len(mid) else 1.0
        phases[pname] = dict(
            duration_s=round((i1 - i0) * dt, 3),
            peak_joint_vel_rad_s=round(v_max, 4),
            peak_joint_acc_rad_s2=round(a_max, 3),
            rms_joint_jerk_rad_s3=round(j_rms, 3),
            peak_speed_norm_rad_s=round(peak_sp, 4),
            mid_phase_min_speed_ratio=round(min_mid_ratio, 4),
            no_stop_go=bool(min_mid_ratio >= 0.20),
        )
    return dict(
        dt_s=dt,
        total_samples=len(q),
        overall_peak_vel_rad_s=round(float(np.max(np.abs(vel))), 4),
        overall_peak_acc_rad_s2=round(float(np.max(np.abs(acc))), 3),
        phases=phases,
        all_motion_phases_smooth=all(v["no_stop_go"] for v in phases.values()),
    )


def run_showcase(
    out: Path,
    *,
    device: str = "cuda:0",
    renderer: str = "ovrtx_reference",
    pack: Path | None = None,
    cache_root: Path | None = None,
    still_only: bool = False,
    verify_stacked: bool = False,
    render_video: bool = True,
    fps: int = 25,
    grip_close_ctrl: float = GRIP_CLOSE_CTRL,
) -> dict:
    from ars.app.runtime.media.recording import render_recording
    from ars.app.runtime.session.commands import CommandService
    from ars.base.project.loading import load_project
    from ars.base.records.artifacts import RunContext
    from ars.base.records.samples import write_samples
    from ars.world.robots.tcp import TcpSolver, pose as tcp_pose
    from ars.world.scene.compiler import compile_scene

    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_root).resolve() if cache_root else (out / "cache")
    cache.mkdir(parents=True, exist_ok=True)

    if pack is None:
        pack = out / "pack"
        compose_mobile(pack, cache)
    pack = Path(pack).resolve()

    stacked_report = None
    if verify_stacked:
        stacked_out = out / "stacked_ur10e_piper"
        if not stacked_out.exists():
            stacked_report = verify_stacked_spec(stacked_out, cache)

    scene_path = build_scene(pack, out)

    if still_only:
        t0 = time.perf_counter()
        stills_summary = render_recording(
            None,
            out / "stills.mp4",
            scene=scene_path,
            renderer=renderer,
            cameras=["hero", "ref_match", "grasp", "mezzanine"],
            size=(960, 600),
            device=device,
            cache=cache,
            stills=(0.0,),
            video=False,
            overlay=False,
        )
        dt = time.perf_counter() - t0
        report = dict(mode="still_only", renderer=renderer, render_s=dt, peak_vram_mb=_gpu_vram_mb(), stills=stills_summary)
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report

    t_load0 = time.perf_counter()
    config, _ = load_project(scene_path)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "0" * 40
    context = RunContext.create(task_id="living-room-showcase", candidate_commit=head, root=out / "runs", cache=cache)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    load_s = time.perf_counter() - t_load0

    samples, step_times_ms, trace = [], [], []
    arm_q_hist: list[np.ndarray] = []
    contact_timeline: list[dict] = []
    unintended_collisions: list[dict] = []
    phase_ranges: dict[str, tuple[int, int]] = {}

    service = CommandService(execution, context)
    service.allow_ik_objectives = True
    try:
        snap0 = execution.snapshot()
        can_idx = next(i for i, n in enumerate(snap0["body_names"]) if "canister" in n)
        solver_arm = TcpSolver(execution, "robot", "arm", allow_objectives=True)
        tcp = solver_arm.description
        arm_act_names = list(tcp["actuators"])
        arm_joint_names = list(tcp["joints"])
        arm_q_indices = [int(solver_arm.binding.coordinates[j]) for j in arm_joint_names]

        def canister_pose() -> np.ndarray:
            return np.asarray(execution.snapshot()["body_q"][can_idx], dtype=float)

        def read_arm_q() -> np.ndarray:
            with execution.read_state() as st:
                jq = st.joint_q.numpy()
                return np.array([float(jq[i]) for i in arm_q_indices], dtype=float)

        def sample_contacts(phase_label: str) -> dict:
            res = service.execute(
                dict(
                    schema="ars.command.v1",
                    request_id=f"c-{execution.step_count}",
                    generation=execution.generation,
                    name="contact_forces",
                    payload=dict(max_contacts=512),
                )
            )
            contacts = (res.get("data") or {}).get("contacts", [])
            can_rows = [c for c in contacts if any("canister" in s["body"] for s in c["shapes"])]
            fingers = [c for c in can_rows if any("gripper" in s["body"] for s in c["shapes"])]
            support = [c for c in can_rows if any("table" in s["shape"] or "furniture" in s["body"] or s["body"] == "world" for s in c["shapes"])]

            # Check ALL robot links for unintended scene collisions (exclude wheel/ground and gripper/canister)
            for c in contacts:
                bodies = [s["body"] for s in c["shapes"]]
                shapes = [s["shape"] for s in c["shapes"]]
                has_robot = any(b.startswith("robot") or "arm" in b or "gripper" in b or "base" in b or "ranger" in b or "column" in b for b in bodies)
                has_scene = any("furniture" in b or "room" in b or "table" in sh for b, sh in zip(bodies, shapes))
                if has_robot and has_scene and float(c.get("force_normal_N", 0.0)) > 0.5:
                    unintended_collisions.append(
                        dict(step=int(execution.step_count), phase=phase_label, bodies=bodies, force_N=round(float(c["force_normal_N"]), 2))
                    )

            row = dict(
                step=int(execution.step_count),
                t_s=round(execution.step_count / CONTROL_HZ, 4),
                phase=phase_label,
                canister_z=round(float(canister_pose()[2]), 5),
                finger_contacts=len(fingers),
                finger_normal_N=round(float(sum(c["force_normal_N"] for c in fingers)), 3),
                table_normal_N=round(float(sum(c["force_normal_N"] for c in support)), 3),
            )
            contact_timeline.append(row)
            return row

        active_phase = ["settle"]

        def run_steps(count, *, before_step=None, after_step=None):
            for idx in range(count):
                if before_step and (reason := before_step(idx)):
                    return reason
                ts0 = time.perf_counter()
                service.advance_steps(1)
                step_times_ms.append((time.perf_counter() - ts0) * 1000.0)
                # Record EVERY step (100 Hz) so 25 fps @ 1.0x speed hits exact 4.000 steps/frame!
                samples.append(service.publish_state())
                arm_q_hist.append(read_arm_q())
                if execution.step_count % 4 == 0:
                    sample_contacts(active_phase[0])
                if after_step and (reason := after_step(idx)):
                    return reason
            return None

        service.motion_runner = service.step_runner = run_steps
        samples.append(service.publish_state())
        arm_q_hist.append(read_arm_q())

        def execute(rid: str, name: str, **payload) -> dict:
            res = service.execute(
                dict(schema="ars.command.v1", request_id=rid, generation=execution.generation, name=name, payload=payload)
            )
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            trace.append(dict(step=rid, receipt=res["status"], error=res.get("error"), canister_z=float(canister_pose()[2])))
            if res["status"] != "APPLIED":
                raise RuntimeError(f"{rid}: {res['status']} {res.get('error') or data.get('reason')}")
            return data

        def stream_joint_trajectory(phase_name: str, q_traj: np.ndarray, grip_val: float) -> None:
            """Stream a continuous C2 joint-space trajectory at 100 Hz with zero stop-go pauses."""
            active_phase[0] = phase_name
            i0 = len(arm_q_hist) - 1
            for q_cmd in q_traj:
                ctrl = {k: float(v) for k, v in zip(arm_act_names, q_cmd)}
                ctrl["gripper__fingers_actuator"] = float(grip_val)
                execution.robots.set_actuator_controls("robot", ctrl, generation=execution.generation)
                run_steps(1)
            phase_ranges[phase_name] = (i0, len(arm_q_hist))

        def plan_cartesian_z_spline(
            cx: float,
            cy: float,
            z0_m: float,
            z1_m: float,
            quat: list[float],
            q_init: np.ndarray,
            duration_s: float,
            n_knots: int = 7,
        ) -> tuple[np.ndarray, dict]:
            """Solve warm-started elbow-up IK along uniform geometric arc-length s in [0,1], fit C2 CubicSpline q(s),
            then evaluate along minimum-jerk time scaling s(t) = 10u^3 - 15u^4 + 6u^5 (zero knot jitter, zero stop-go)."""
            s_knots = np.linspace(0.0, 1.0, n_knots)
            z_knots = z0_m + (z1_m - z0_m) * s_knots
            prev_inputs = {k: float(v) for k, v in zip(arm_act_names, q_init)}
            prev_pose = [cx, cy, float(z_knots[0])] + list(quat)
            q_knots = [q_init.copy()]
            max_ik_err = 0.0
            for ki in range(1, n_knots):
                pose = [cx, cy, float(z_knots[ki])] + list(quat)
                solved = solver_arm.solve(pose, previous=prev_inputs, previous_target=prev_pose)
                if solved["position_error_m"] > 0.005:
                    raise RuntimeError(f"IK knot {ki} residual {solved['position_error_m']:.4f} m > 5 mm")
                max_ik_err = max(max_ik_err, float(solved["position_error_m"]))
                prev_inputs = dict(solved["inputs"])
                prev_pose = pose
                q_knots.append(np.array([float(prev_inputs[k]) for k in arm_act_names], dtype=float))
            q_knots_arr = np.asarray(q_knots, dtype=float)
            cs_s = CubicSpline(s_knots, q_knots_arr, axis=0, bc_type="not-a-knot")
            n_steps = int(round(duration_s * CONTROL_HZ))
            u_eval = np.linspace(1.0 / n_steps, 1.0, n_steps)
            s_eval = _min_jerk(u_eval)
            return cs_s(s_eval), dict(knots=n_knots, max_ik_error_m=round(max_ik_err, 6), final_q=q_knots_arr[-1].tolist())

        # 1. Settle (0.4 s)
        active_phase[0] = "settle"
        execute("settle", "step", count=40)
        start_pos = canister_pose()[:3].tolist()

        # 2. Drive wheeled Ranger base 1.05 m across the sunlit oak floor to the walnut dining table
        active_phase[0] = "drive"
        drive = execute("drive", "base_move", instance="robot", target=dict(x=DRIVE_X, y=0.0, yaw_deg=0.0), frame="world", timeout_s=14.0)
        if drive["status"] != "reached":
            raise RuntimeError(f"base_move failed: {drive}")
        execute("arrive", "step", count=25)

        # Verify canister has NOT moved before the arm touches it (physical honesty!)
        seen = canister_pose()
        pre_contact_drift_mm = float(np.linalg.norm(seen[:3] - np.asarray(start_pos)) * 1000.0)
        grasp_z = float(seen[2]) + 0.030  # center silicone pads on upper half of canister with palm clearance
        quat = top_down(0.0)
        cx, cy = float(seen[0]), float(seen[1])

        # 3. Phase A: Smooth C2 minimum-jerk approach (home -> pregrasp, 1.80 s)
        q_home = read_arm_q()
        pre_pose = [cx, cy, grasp_z + 0.16] + list(quat)
        pre_sol = solver_arm.solve(pre_pose)
        if pre_sol["position_error_m"] > 0.005:
            raise RuntimeError(f"pregrasp IK residual {pre_sol['position_error_m']:.4f} m > 5 mm")
        q_pre = np.array([float(pre_sol["inputs"][k]) for k in arm_act_names], dtype=float)
        u_app = np.linspace(1.0 / 180.0, 1.0, 180)
        s_app = _min_jerk(u_app)[:, None]
        q_app = q_home[None, :] + s_app * (q_pre - q_home)[None, :]
        stream_joint_trajectory("approach", q_app, grip_val=0.0)
        pre_actual = tcp_pose(execution, tcp)

        # 4. Phase B: Single continuous C2 minimum-jerk vertical descent (1.60 s, ZERO stop-go!)
        q_desc, desc_meta = plan_cartesian_z_spline(cx, cy, grasp_z + 0.16, grasp_z, quat, q_pre, duration_s=1.60, n_knots=7)
        stream_joint_trajectory("descend", q_desc, grip_val=0.0)
        desc_actual = tcp_pose(execution, tcp)

        # 5. Phase C: Smooth quintic gripper close (0.80 s) + squeeze settle (0.30 s)
        active_phase[0] = "grasp"
        q_grasp = q_desc[-1]
        for gi in range(1, 81):
            gv = float(grip_close_ctrl * _min_jerk(gi / 80.0))
            ctrl = {k: float(v) for k, v in zip(arm_act_names, q_grasp)}
            ctrl["gripper__fingers_actuator"] = gv
            execution.robots.set_actuator_controls("robot", ctrl, generation=execution.generation)
            run_steps(1)
        run_steps(30)
        closed = sample_contacts("grasp_closed")

        # 6. Phase D: Single continuous C2 minimum-jerk vertical lift (1.80 s, ZERO stop-go!)
        q_lift, lift_meta = plan_cartesian_z_spline(cx, cy, grasp_z, grasp_z + LIFT_M, quat, q_grasp, duration_s=1.80, n_knots=7)
        stream_joint_trajectory("lift", q_lift, grip_val=grip_close_ctrl)
        lift_actual = tcp_pose(execution, tcp)

        # 7. Hold (0.80 s)
        active_phase[0] = "hold"
        run_steps(80)
        held = sample_contacts("hold_end")
        lifted_pos = canister_pose()[:3].tolist()
        sim_steps = execution.step_count
        sim_s = sim_steps / CONTROL_HZ
        sim_vram_mb = _gpu_vram_mb()
    finally:
        service.close()
        execution.close()

    lift_m = float(lifted_pos[2] - seen[2])
    lift_rows = [r for r in contact_timeline if r["phase"] in ("lift", "hold", "hold_end")]
    min_lift_contacts = min((r["finger_contacts"] for r in lift_rows), default=0)
    min_lift_force_N = min((r["finger_normal_N"] for r in lift_rows), default=0.0)
    mean_lift_force_N = float(np.mean([r["finger_normal_N"] for r in lift_rows])) if lift_rows else 0.0
    max_lift_force_N = max((r["finger_normal_N"] for r in lift_rows), default=0.0)
    lifted_by_contact = bool(
        lift_m >= 0.88 * LIFT_M
        and min_lift_contacts > 0
        and held["finger_contacts"] > 0
        and held["table_normal_N"] == 0.0
        and len(unintended_collisions) == 0
        and pre_contact_drift_mm <= 2.0
    )

    smoothness = _analyze_smoothness(arm_q_hist, phase_ranges, 1.0 / CONTROL_HZ)
    ik_log = dict(
        pregrasp=dict(
            ik_position_error_m=round(float(pre_sol["position_error_m"]), 6),
            tcp_error_m=round(float(np.linalg.norm(np.subtract(pre_actual[:3], [cx, cy, grasp_z + 0.16]))), 6),
        ),
        descend=dict(
            **desc_meta,
            tcp_error_m=round(float(np.linalg.norm(np.subtract(desc_actual[:3], [cx, cy, grasp_z]))), 6),
        ),
        lift=dict(
            **lift_meta,
            tcp_error_m=round(float(np.linalg.norm(np.subtract(lift_actual[:3], [cx, cy, grasp_z + LIFT_M]))), 6),
        ),
    )

    write_samples(context.path / "episode-video-samples.npz", samples)
    sample_ts = np.array([float(s.get("time_s", i / CONTROL_HZ)) for i, s in enumerate(samples)], dtype=float)
    render_info = None
    frame_timing = dict(
        sim_hz=CONTROL_HZ,
        sample_hz=CONTROL_HZ,
        video_fps=fps,
        speed=1.0,
        steps_per_video_frame=CONTROL_HZ / fps,
    )
    if render_video:
        t_ren0 = time.perf_counter()
        video_path = out / "living-room-showcase.mp4"
        render_summary = render_recording(
            context.path,
            video_path,
            scene=scene_path,
            renderer=renderer,
            cameras=["hero", "grasp"],
            fps=fps,
            speed=1.0,
            size=(640, 400),
            device=device,
            cache=cache,
            stills=(0.4, max(1.0, sim_s - 0.4)),
            video=True,
            overlay=False,
        )
        render_s = time.perf_counter() - t_ren0
        n_frames = int(render_summary.get("frames", 0)) if isinstance(render_summary, dict) else 0
        # Inspect exact video frame sample timing
        expected_frames = int(round(sim_s * fps))
        frame_dts_ms = np.diff(sample_ts[:: max(1, CONTROL_HZ // fps)]) * 1000.0
        frame_timing.update(
            rendered_frames=n_frames,
            expected_frames=expected_frames,
            dt_mean_ms=round(float(np.mean(frame_dts_ms)), 3) if len(frame_dts_ms) else 0.0,
            dt_min_ms=round(float(np.min(frame_dts_ms)), 3) if len(frame_dts_ms) else 0.0,
            dt_max_ms=round(float(np.max(frame_dts_ms)), 3) if len(frame_dts_ms) else 0.0,
            dt_std_ms=round(float(np.std(frame_dts_ms)), 4) if len(frame_dts_ms) else 0.0,
            dropped_frames=max(0, expected_frames - n_frames),
            duplicated_frames=max(0, n_frames - expected_frames - 1),
        )
        render_info = dict(
            renderer=renderer,
            video=str(video_path),
            frames=n_frames,
            render_s=round(render_s, 3),
            render_ms_per_frame=round(render_s * 1000.0 / n_frames, 2) if n_frames else None,
            peak_vram_mb=_gpu_vram_mb(),
        )

    report = dict(
        showcase="examples/mobile-robots/living-room",
        device=device,
        sim_steps=sim_steps,
        sim_duration_s=round(sim_s, 3),
        perf=dict(
            load_s=round(load_s, 3),
            physics_step_median_ms=round(float(np.median(step_times_ms)), 3),
            physics_step_mean_ms=round(float(np.mean(step_times_ms)), 3),
            physics_peak_vram_mb=round(sim_vram_mb, 1) if sim_vram_mb else None,
            render=render_info,
        ),
        task=dict(
            drive=dict(status=drive["status"], error=drive.get("error"), duration_s=drive.get("duration_s")),
            canister_start=start_pos,
            canister_observed=seen[:3].tolist(),
            canister_lifted=lifted_pos,
            pre_contact_drift_mm=round(pre_contact_drift_mm, 3),
            lift_m=round(lift_m, 4),
            commanded_lift_m=LIFT_M,
            grip_closed=closed,
            grip_held=held,
            lift_contact_summary=dict(
                frames_checked=len(lift_rows),
                min_finger_contacts=min_lift_contacts,
                grip_close_ctrl=float(grip_close_ctrl),
                min_finger_normal_N=round(min_lift_force_N, 3),
                mean_finger_normal_N=round(mean_lift_force_N, 3),
                max_finger_normal_N=round(max_lift_force_N, 3),
                end_table_normal_N=held["table_normal_N"],
            ),
            unintended_robot_collisions=len(unintended_collisions),
            collision_events=unintended_collisions[:10],
            lifted_by_contact=lifted_by_contact,
            ik=ik_log,
        ),
        smoothness=smoothness,
        frame_timing=frame_timing,
        contact_timeline=contact_timeline,
        stacked_ur10e_piper=stacked_report,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--renderer", default="ovrtx_reference")
    p.add_argument("--pack", type=Path, default=None, help="Reuse a pre-composed ranger-gen3-2f85 pack")
    p.add_argument("--cache-root", type=Path, default=None, help="Persistent Warp/OVRTX shader cache directory")
    p.add_argument("--still-only", action="store_true")
    p.add_argument("--verify-stacked", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args()
    rep = run_showcase(
        args.out,
        device=args.device,
        renderer=args.renderer,
        pack=args.pack,
        cache_root=args.cache_root,
        still_only=args.still_only,
        verify_stacked=args.verify_stacked,
        render_video=not args.no_video,
        fps=args.fps,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "contact_timeline"}, indent=2))


if __name__ == "__main__":
    main()
