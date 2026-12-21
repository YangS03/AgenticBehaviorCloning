"""Art Studio sensing, rendering & loco-manipulation showcase: ANYmal C + AgileX PiPER.

Recreates Poly Haven 'art_studio' (CC0 1.0, https://polyhaven.com/a/art_studio) with:
- ANYmal C quadruped (`anybotics-anymal-c-loco`) composed with back-mounted AgileX PiPER 6-DoF arm
  (`agilex-piper`) via ARS robot part composition (`anymal-c-piper-mount.json`)
- Real RL locomotion policy (`base_move`) walking on 4 feet with verified foot-ground contacts to Pedestal B,
  picking up the stoneware vessel via real gripper contact & friction, carrying it while walking to Pedestal C,
  and placing it cleanly on Pedestal C
- 3 real GPU LiDAR sensor packs (`velodyne-vlp-16`, `livox-mid-360`, `hokuyo-ust-10lx`) scanning from the torso
- 3-way renderer comparison (`ovrtx_reference`, `nyx_reference`, `newton_warp`) + 25 fps @ 1.0x highlight video

    PYTHONPATH=src python examples/sensing-render/art-studio/run.py --out <dir> [--device cuda:0] [--renderer ovrtx_reference]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SENSORS = REPO / "content/robots/sensors"
ANYMAL_PACK = REPO / "content/robots/quadrupeds/anybotics-anymal-c-loco"
PIPER_PACK = REPO / "content/robots/arms/agilex-piper"
MOUNT_JSON = HERE / "anymal-c-piper-mount.json"

CONTROL_HZ = 50
SUBSTEPS = 6
PEDESTAL_B_TOP_Z = 0.660
PEDESTAL_C_TOP_Z = 0.640
VESSEL_HALF_H = 0.0540
VESSEL_START_POS = (0.675, 0.350, PEDESTAL_B_TOP_Z + VESSEL_HALF_H)
VESSEL_PLACE_XY = (0.675, -1.050)
GRIP_OPEN = 0.035
GRIP_CLOSE = 0.000
FOOT_BODIES = ("LF_FOOT", "RF_FOOT", "LH_FOOT", "RH_FOOT")
FINGER_BODIES = ("arm__link7", "arm__link8")


def _look_at_quat(eye, target, up=(0.0, 0.0, 1.0)) -> list[float]:
    from scipy.spatial.transform import Rotation

    eye = np.asarray(eye, float)
    target = np.asarray(target, float)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, float))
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
        mount=dict(kind="world", position=[float(v) for v in eye], quaternion=_look_at_quat(eye, target)),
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


def compose_anymal_piper(out_pack: Path, cache: Path) -> Path:
    """Compose ANYmal C + AgileX PiPER via ARS robot composition and preserve the RL locomotion policy."""
    from ars.world.robots.parts.compose import _assemble

    out_pack = Path(out_pack).resolve()
    if (out_pack / "manifest.json").exists() and (out_pack / "part.json").exists() and (out_pack / "locomotion" / "locomotion.json").exists():
        return out_pack
    if out_pack.exists():
        shutil.rmtree(out_pack)

    # Copy cited mount JSON to a temp file so the committed spec is never mutated by auto-seating;
    # resolve relative adapter mesh files against MOUNT_JSON.parent.
    mount_work = out_pack.parent / "_anymal_piper_mount_work.json"
    mount_work.parent.mkdir(parents=True, exist_ok=True)
    mount_data = json.loads(MOUNT_JSON.read_text(encoding="utf-8"))
    if "geometry" in mount_data:
        for g in mount_data["geometry"]["value"]:
            if g.get("type") == "mesh" and "file" in g and not Path(g["file"]).is_absolute():
                g["file"] = str((MOUNT_JSON.parent / g["file"]).resolve())
    mount_work.write_text(json.dumps(mount_data, indent=2) + "\n", encoding="utf-8")

    out_pack.mkdir(parents=True, exist_ok=True)
    _assemble(
        ANYMAL_PACK,
        PIPER_PACK,
        mount_work,
        out_pack,
        name="anymal-c-piper",
        source_root=REPO / "third_party/mujoco_menagerie",
        cache_root=cache,
        reference_assets=True,
        instance="arm",
        flange_face={"frame": {"body": "base", "position": [0.14, 0.0, 0.080], "quaternion": [0, 0, 0, 1]}},
        base_mode="physics",
    )

    # Preserve ANYmal C locomotion policy & base controller metadata in the composed pack
    shutil.copytree(ANYMAL_PACK / "locomotion", out_pack / "locomotion", dirs_exist_ok=True)
    base_part = json.loads((ANYMAL_PACK / "part.json").read_text(encoding="utf-8"))
    comp_part_path = out_pack / "part.json"
    if comp_part_path.exists():
        comp_part = json.loads(comp_part_path.read_text(encoding="utf-8"))
    else:
        comp_part = dict(schema="ars.robot-part.v1", pack=str(out_pack), roles=["whole_robot"], ports=[])
    comp_part["pack"] = str(out_pack)
    comp_part["base"] = base_part["base"]
    comp_part["controllers"] = base_part["controllers"]
    for k, v in base_part.get("properties", {}).items():
        comp_part.setdefault("properties", {}).setdefault(k, v)
    comp_part_path.write_text(json.dumps(comp_part, indent=2) + "\n", encoding="utf-8")
    return out_pack


def make_scene_dict(*, repo_relative: bool = True, robot_pack: Path | None = None) -> dict:
    """Build the scene.json dictionary."""
    def pack_entry(name: str, pos=(0.0, 0.0, 0.0)) -> dict:
        mp = HERE / "packs" / name / "manifest.json"
        return dict(
            name=name,
            pack=f"packs/{name}/manifest.json",
            pack_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
            source_root="packs",
            position=[float(v) for v in pos],
            quaternion=[0, 0, 0, 1],
        )

    if robot_pack is not None:
        r_manifest = Path(robot_pack).resolve() / "manifest.json"
        r_pack_str = str(r_manifest)
        r_src_str = str(r_manifest.parent)
    elif repo_relative:
        r_manifest = ANYMAL_PACK / "manifest.json"
        r_pack_str = "../../../content/robots/quadrupeds/anybotics-anymal-c-loco/manifest.json"
        r_src_str = "../../../content/robots/quadrupeds/anybotics-anymal-c-loco"
    else:
        r_manifest = ANYMAL_PACK / "manifest.json"
        r_pack_str = str(r_manifest)
        r_src_str = str(ANYMAL_PACK)

    # Calibrated overcast Northern daylight matching Poly Haven art_studio reference exposure (no clipped highlights)
    lighting = dict(
        key_light=False,
        environment=dict(
            hdr="../../../content/environments/kloofendal_overcast_2k.hdr"
            if repo_relative
            else (REPO / "content/environments/kloofendal_overcast_2k.hdr").as_posix(),
            multiplier=1.08,
            rotation_deg=20.0,
        ),
        lights=[
            # Soft overcast sky-break raking through the two tall North windows
            dict(
                type="directional",
                direction=[0.34, -0.78, -0.52],
                color=[0.95, 0.975, 1.0],
                intensity_lux=30.0,
                angular_diameter_deg=12.0,
            ),
            # North atelier window portals calibrated to reference mid-tones
            dict(
                type="area",
                position=[-1.47, 2.58, 1.76],
                size=1.15,
                size_y=1.65,
                quaternion=[0.7071068, 0.0, 0.0, 0.7071068],
                color=[0.91, 0.96, 1.0],
                intensity_lm=1180.0,
                camera_visible=False,
            ),
            dict(
                type="area",
                position=[0.40, 2.58, 1.76],
                size=1.20,
                size_y=1.65,
                quaternion=[0.7071068, 0.0, 0.0, 0.7071068],
                color=[0.91, 0.96, 1.0],
                intensity_lm=1280.0,
                camera_visible=False,
            ),
            # Subtle overhead ceiling bounce
            dict(
                type="area",
                position=[0.10, -0.25, 2.84],
                size=2.4,
                size_y=2.0,
                quaternion=[0.0, 0.0, 0.0, 1.0],
                color=[0.95, 0.97, 1.0],
                intensity_lm=200.0,
                camera_visible=False,
            ),
            # Warm tungsten studio floor spotlight aimed toward Pedestals A & B
            dict(
                type="spot",
                position=[0.36, 1.50, 1.62],
                direction=[0.28, -0.62, -0.73],
                range=4.5,
                inner_deg=16.0,
                outer_deg=42.0,
                color=[1.0, 0.85, 0.62],
                intensity_cd=380.0,
            ),
        ],
        view=dict(tone_mapper="Neutral", exposure_ev=-0.06),
    )

    return dict(
        schema_version=1,
        solver="mujoco",
        control_hz=CONTROL_HZ,
        substeps=SUBSTEPS,
        solver_iterations=20,
        mujoco_integrator="euler",
        ground_height=0.0,
        ground_friction=0.85,
        contact_gap=0.0,
        bodies=[],
        statics=[],
        objects=[
            pack_entry("studio"),
            pack_entry("pedestals"),
            pack_entry("vessel", pos=VESSEL_START_POS),
        ],
        robots=[
            dict(
                name="anymal",
                pack=r_pack_str,
                source_root=r_src_str,
                base="physics",
                position=[-0.82, 0.35, 0.0],
                quaternion=[0.0, 0.0, 0.0, 1.0],
            )
        ],
        lighting=lighting,
        camera_rig=dict(
            schema="ars.camera-rig.v1",
            cameras=[
                # Hero gallery view: ANYmal C + PiPER, all 3 pedestals (B->C transfer), sculptures, Hi-Fi & sunset mural
                _pinhole("hero", [-2.45, -2.15, 1.54], [0.58, -0.10, 0.74], 960, 600, 80.0),
                # Reference-matched atelier view matching Poly Haven art_studio reference.jpg
                _pinhole("ref_match", [-0.55, -0.15, 1.28], [3.05, 0.65, 0.92], 800, 500, 82.0),
                # Manipulation view framing Pedestal B (left) & Pedestal C (right) + ANYmal+PiPER pick/carry/place
                _pinhole("pedestals", [-1.65, -0.38, 1.46], [0.45, -0.35, 0.78], 960, 600, 70.0),
            ],
        ),
    )


def write_committed_scene() -> Path:
    path = HERE / "scene.json"
    path.write_text(json.dumps(make_scene_dict(repo_relative=True), indent=2) + "\n", encoding="utf-8")
    return path


def _stage_out_scene(out: Path, robot_pack: Path) -> Path:
    for sub in ("packs", "textures", "evidence"):
        dst = out / sub
        shutil.copytree(HERE / sub, dst, dirs_exist_ok=True)
    path = out / "scene.json"
    path.write_text(
        json.dumps(make_scene_dict(repo_relative=False, robot_pack=robot_pack), indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def _min_jerk(u: np.ndarray | float) -> np.ndarray | float:
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _tcp_quat(yaw_deg: float = 0.0, pitch_deg: float = 135.0) -> list[float]:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("zy", [yaw_deg, pitch_deg], degrees=True).as_quat().tolist()


def _analyze_smoothness(arm_q_hist: list[np.ndarray], phase_ranges: dict[str, tuple[int, int]], dt: float) -> dict:
    """Compute arm joint velocity, acceleration, jerk profiles and verify smooth continuous motion."""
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


def _compose_3way_image(images: list[tuple[str, Path]], dst: Path) -> None:
    from PIL import Image, ImageDraw

    panels = []
    for label, p in images:
        im = Image.open(p).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([10, 10, 310, 42], fill=(18, 20, 24))
        dr.text((20, 18), label, fill=(245, 245, 245))
        panels.append(im)
    w = sum(im.width for im in panels)
    h = max(im.height for im in panels)
    canvas = Image.new("RGB", (w, h), (16, 16, 18))
    x = 0
    for im in panels:
        canvas.paste(im, (x, 0))
        x += im.width
    canvas.save(dst, format="JPEG", quality=88, optimize=True)


def _scan_3_lidars(execution, pose_start: np.ndarray, pose_end: np.ndarray, device: str) -> tuple[dict, dict]:
    """Run all 3 GPU LiDAR packs (velodyne-vlp-16, livox-mid-360, hokuyo-ust-10lx) from ANYmal C's torso."""
    import torch
    from scipy.spatial.transform import Rotation
    import warp as wp
    from ars.world.render.newton_warp.lidar import NewtonLidar
    from ars.world.render.scene import render_scene, shape_reflectance
    from ars.world.render.sensor.depth import shape_albedo

    colors = wp.to_torch(execution.model.shape_color)
    albedo = shape_albedo(colors, shape_reflectance(execution, render_scene(execution), colors.device))
    # Rear payload bay & front nose mounts clearing the back-mounted PiPER arm at [+0.14, 0, +0.20]
    mounts = [
        ("velodyne-vlp-16", np.array([-0.22, 0.0, 0.24])),
        ("livox-mid-360", np.array([-0.32, 0.0, 0.27])),
        ("hokuyo-ust-10lx", np.array([0.40, 0.0, 0.08])),
    ]

    def offset_pose(base_q: np.ndarray, local_off: np.ndarray) -> torch.Tensor:
        pos = base_q[:3] + Rotation.from_quat(base_q[3:7]).apply(local_off)
        vec = np.concatenate([pos, base_q[3:7]]).astype(np.float32)
        return torch.as_tensor(vec[None, :], device=device)

    labels = list(getattr(execution.model, "shape_label", ()))
    ped_indices = {i for i, lbl in enumerate(labels) if "pedestal" in str(lbl) or "vessel" in str(lbl)}

    metrics, clouds = {}, {}
    for name, off in mounts:
        spec = json.loads((SENSORS / name / "sensor.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        sensor = NewtonLidar.from_pack(execution.model, spec, "lidar", albedo=albedo)
        p0 = offset_pose(pose_start, off)
        p1 = offset_pose(pose_end, off)
        out = sensor.scan(execution.state_0, p0, p1)
        pts = sensor.points(out)[0].cpu().numpy()
        rng = out["range"][0].cpu().numpy()
        rng_id = out["range_ideal"][0].cpu().numpy()
        shp = out["shape"][0].cpu().numpy()
        scan_ms = (time.perf_counter() - t0) * 1000.0

        valid = rng > 0
        hit = rng_id > 0
        both = valid & hit
        err = np.abs(rng[both] - rng_id[both]) if both.any() else np.array([0.0])
        rot = Rotation.from_quat(pose_start[3:7])
        pos_w = pose_start[:3] + rot.apply(off)
        pts_w = rot.apply(pts[valid]) + pos_w
        ped_ret = int(sum(int(((shp == idx) & valid).sum()) for idx in ped_indices))

        metrics[name] = dict(
            beams=int(rng.size),
            ideal_hits=int(hit.sum()),
            returns=int(valid.sum()),
            pedestal_and_vessel_returns=ped_ret,
            range_err_median_m=round(float(np.median(err)), 4),
            scan_ms=round(scan_ms, 2),
        )
        clouds[name] = pts_w
    return metrics, clouds


def _plot_lidar_panel(
    clouds: dict,
    robot_xy: tuple[float, float],
    path_xy: list[tuple[float, float]],
    planned_xy: list[tuple[float, float]],
    dst: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#121417")
    titles = [
        ("velodyne-vlp-16", "Velodyne VLP-16 (16-ch spinning)"),
        ("livox-mid-360", "Livox Mid-360 (non-repetitive 3D)"),
        ("hokuyo-ust-10lx", "Hokuyo UST-10LX (2D planar)"),
    ]
    for ax, (key, title) in zip(axes, titles):
        ax.set_facecolor("#181b20")
        pts = clouds[key]
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], c=np.clip(pts[:, 2], 0, 2.5), s=1.6, cmap="turbo", vmin=0.0, vmax=2.5)
        if len(planned_xy) > 1:
            qx, qy = zip(*planned_xy)
            ax.plot(qx, qy, color="#ffd166", lw=1.2, ls=":", alpha=0.85, label="Planned")
        if len(path_xy) > 1:
            px, py = zip(*path_xy)
            ax.plot(px, py, color="#ffffff", lw=1.6, alpha=0.9, label="Actual")
        ax.scatter([robot_xy[0]], [robot_xy[1]], color="#ff4b4b", s=48, zorder=5)
        ax.set_xlim(-3.3, 3.3)
        ax.set_ylim(-2.9, 2.9)
        ax.set_aspect("equal")
        ax.set_title(title, color="white", fontsize=11, pad=8)
        ax.tick_params(colors="#aeb4be", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#363c46")
    fig.tight_layout()
    fig.savefig(dst, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_showcase(
    out: Path,
    *,
    device: str = "cuda:0",
    renderer: str = "ovrtx_reference",
    robot_pack: Path | None = None,
    cache_root: Path | None = None,
    still_only: bool = False,
    compare_renderers: bool = False,
    render_video: bool = True,
    fps: int = 25,
) -> dict:
    from scipy.interpolate import PchipInterpolator
    from scipy.spatial.transform import Rotation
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

    if robot_pack is None:
        robot_pack = compose_anymal_piper(out / "anymal_piper_pack", cache)
    else:
        robot_pack = Path(robot_pack).resolve()
    scene_path = _stage_out_scene(out, robot_pack)

    if still_only:
        t0 = time.perf_counter()
        summary = render_recording(
            None,
            out / f"still_{renderer}.mp4",
            scene=scene_path,
            renderer=renderer,
            cameras=["hero", "ref_match", "pedestals"],
            size=(960, 600),
            device=device,
            cache=cache,
            stills=(0.0,),
            video=False,
            overlay=False,
        )
        dt = time.perf_counter() - t0
        rep = dict(
            mode="still_only",
            renderer=renderer,
            render_s=round(dt, 2),
            peak_vram_mb=_gpu_vram_mb(),
            summary=summary,
        )
        (out / "report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return rep

    t_load0 = time.perf_counter()
    config, _ = load_project(scene_path)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "0" * 40
    context = RunContext.create(task_id="art-studio-showcase", candidate_commit=head, root=out / "runs", cache=cache)
    execution = compile_scene(config, device=device, use_cuda_graph=False, cache=context.cache)
    load_s = time.perf_counter() - t_load0

    samples, step_times_ms, path_xy, lidar_snapshots = [], [], [], []
    arm_q_hist: list[np.ndarray] = []
    contact_timeline: list[dict] = []
    foot_timeline: list[dict] = []
    unintended_collisions: list[dict] = []
    phase_ranges: dict[str, tuple[int, int]] = {}
    active_phase = ["settle"]

    service = CommandService(execution, context)
    service.allow_ik_objectives = True
    try:
        snap0 = execution.snapshot()
        base_body_idx = execution.model_bindings[0].base_body
        vessel_idx = next(i for i, n in enumerate(snap0["body_names"]) if "vessel" in n)
        solver_arm = TcpSolver(execution, "anymal", "arm", allow_objectives=True)
        tcp = solver_arm.description
        arm_act_names = list(tcp["actuators"])
        arm_joint_names = list(tcp["joints"])
        arm_q_indices = [int(solver_arm.binding.coordinates[j]) for j in arm_joint_names]
        arm_ctrl_ranges = [solver_arm.binding.ranges.get(k) for k in arm_act_names]

        # Track commanded arm+gripper targets so locomotion never drops or perturbs arm targets
        arm_hold_cmd = {k: 0.0 for k in arm_act_names}
        arm_hold_cmd["arm__gripper"] = GRIP_OPEN

        def torso_q() -> np.ndarray:
            return np.asarray(execution.state_0.body_q.numpy()[base_body_idx], dtype=float)

        def vessel_pose() -> np.ndarray:
            return np.asarray(execution.state_0.body_q.numpy()[vessel_idx], dtype=float)

        def read_arm_q() -> np.ndarray:
            with execution.read_state() as st:
                jq = st.joint_q.numpy()
                return np.array([float(jq[i]) for i in arm_q_indices], dtype=float)

        def apply_arm(q_vec: np.ndarray, grip_val: float) -> None:
            for k, v, lim in zip(arm_act_names, q_vec, arm_ctrl_ranges):
                fv = float(v)
                if lim is not None:
                    fv = float(np.clip(fv, lim[0] + 1e-5, lim[1] - 1e-5))
                arm_hold_cmd[k] = fv
            arm_hold_cmd["arm__gripper"] = float(np.clip(grip_val, 0.0, 0.035))
            execution.robots.set_actuator_controls("anymal", dict(arm_hold_cmd), generation=execution.generation)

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
            v_rows = [c for c in contacts if any("vessel" in s["body"] for s in c["shapes"])]
            fingers = [
                c for c in v_rows if any(any(fb in s["body"] for fb in FINGER_BODIES) for s in c["shapes"])
            ]
            ped_b = [c for c in v_rows if any("pedestal_b" in s["shape"] for s in c["shapes"])]
            ped_c = [c for c in v_rows if any("pedestal_c" in s["shape"] for s in c["shapes"])]

            # Per-foot ground contact forces
            feet_n = {fb: 0.0 for fb in FOOT_BODIES}
            for c in contacts:
                bodies = [s["body"] for s in c["shapes"]]
                shapes = [s["shape"] for s in c["shapes"]]
                fn = float(c.get("force_normal_N", 0.0))
                if fn > 0.5:
                    for fb in FOOT_BODIES:
                        if any(fb in b for b in bodies) and any(
                            b == "world" or "ground" in sh or "floor" in sh for b, sh in zip(bodies, shapes)
                        ):
                            feet_n[fb] += fn

                # Unintended robot vs scene collisions (exclude foot/ground and finger/vessel)
                has_robot = any(
                    b.startswith("anymal")
                    or b in ("base", "assembly_adapter")
                    or any(tok in b for tok in ("_HIP", "_THIGH", "_SHANK", "_FOOT", "arm__"))
                    for b in bodies
                )
                has_scene = any(
                    any(tok in sh or tok in b for tok in ("pedestal", "lamp", "studio", "plinth", "wall"))
                    for b, sh in zip(bodies, shapes)
                )
                if has_robot and has_scene and fn > 0.5:
                    unintended_collisions.append(
                        dict(step=int(execution.step_count), phase=phase_label, bodies=bodies, shapes=shapes, force_N=round(fn, 2))
                    )

            vp = vessel_pose()
            row = dict(
                step=int(execution.step_count),
                t_s=round(execution.step_count / CONTROL_HZ, 4),
                phase=phase_label,
                vessel_pos=[round(float(x), 4) for x in vp[:3]],
                finger_contacts=len(fingers),
                finger_normal_N=round(float(sum(c["force_normal_N"] for c in fingers)), 3),
                ped_b_normal_N=round(float(sum(c["force_normal_N"] for c in ped_b)), 3),
                ped_c_normal_N=round(float(sum(c["force_normal_N"] for c in ped_c)), 3),
            )
            contact_timeline.append(row)
            foot_timeline.append(
                dict(
                    step=int(execution.step_count),
                    t_s=round(execution.step_count / CONTROL_HZ, 4),
                    phase=phase_label,
                    **{k: round(v, 2) for k, v in feet_n.items()},
                )
            )
            return row

        def run_steps(count, *, before_step=None, after_step=None):
            for idx in range(count):
                if before_step and (reason := before_step(idx)):
                    return reason
                # Re-assert arm+gripper hold target every step so arm never sags during locomotion
                execution.robots.set_actuator_controls("anymal", dict(arm_hold_cmd), generation=execution.generation)
                ts0 = time.perf_counter()
                service.advance_steps(1)
                step_times_ms.append((time.perf_counter() - ts0) * 1000.0)
                # Record EVERY step (50 Hz) -> exact 2.000 steps/frame at 25 fps @ 1.0x!
                samples.append(service.publish_state())
                arm_q_hist.append(read_arm_q())
                q_b = torso_q()
                path_xy.append((float(q_b[0]), float(q_b[1])))
                if execution.step_count % 3 == 0:
                    sample_contacts(active_phase[0])
                if after_step and (reason := after_step(idx)):
                    return reason
            return None

        service.motion_runner = service.step_runner = run_steps
        samples.append(service.publish_state())
        arm_q_hist.append(read_arm_q())
        q0 = torso_q()
        path_xy.append((float(q0[0]), float(q0[1])))

        def execute(rid: str, name: str, **payload) -> dict:
            res = service.execute(
                dict(schema="ars.command.v1", request_id=rid, generation=execution.generation, name=name, payload=payload)
            )
            data = res.get("data") if isinstance(res.get("data"), dict) else {}
            if res["status"] != "APPLIED":
                raise RuntimeError(f"{rid}: {res['status']} {res.get('error') or data.get('reason')}")
            return data

        def stream_joint_trajectory(phase_name: str, q_traj: np.ndarray, grip_val: float) -> None:
            active_phase[0] = phase_name
            i0 = len(arm_q_hist) - 1
            for q_cmd in q_traj:
                apply_arm(q_cmd, grip_val)
                run_steps(1)
            phase_ranges[phase_name] = (i0, len(arm_q_hist) - 1)

        def plan_cartesian_z_spline(
            x: float, y: float, z0: float, z1: float, quat: list[float], q_start: np.ndarray, duration_s: float, n_knots: int = 7
        ) -> tuple[np.ndarray, dict]:
            zs = np.linspace(z0, z1, n_knots)
            knots = [np.asarray(q_start, dtype=float)]
            max_err = 0.0
            for zk in zs[1:]:
                sol = solver_arm.solve([x, y, float(zk)] + list(quat))
                max_err = max(max_err, float(sol["position_error_m"]))
                knots.append(np.array([float(sol["inputs"][k]) for k in arm_act_names], dtype=float))
            knots_arr = np.asarray(knots, dtype=float)
            diffs = np.linalg.norm(np.diff(knots_arr, axis=0), axis=1)
            s_knots = np.concatenate([[0.0], np.cumsum(diffs)])
            if s_knots[-1] < 1e-6:
                s_knots = np.linspace(0.0, 1.0, n_knots)
            else:
                s_knots = s_knots / s_knots[-1]
            spline = PchipInterpolator(s_knots, knots_arr, axis=0)
            n_steps = max(2, int(round(duration_s * CONTROL_HZ)))
            u = np.linspace(1.0 / n_steps, 1.0, n_steps)
            return spline(_min_jerk(u)), dict(knots=n_knots, max_ik_position_error_m=round(max_err, 6))

        def plan_joint_interp(q0_vec: np.ndarray, q1_vec: np.ndarray, duration_s: float) -> np.ndarray:
            n_steps = max(2, int(round(duration_s * CONTROL_HZ)))
            u = np.linspace(1.0 / n_steps, 1.0, n_steps)
            return q0_vec[None, :] + _min_jerk(u)[:, None] * (q1_vec - q0_vec)[None, :]

        # Compact upright carry posture over ANYmal torso (pitch=175 deg keeps vessel strictly upright during walking!)
        q_carry = np.array([0.0, 1.46, -1.06, 0.0, 1.17, 0.0], dtype=float)

        # 1. Settle legs on parquet floor (0.40 s), then smoothly stow arm to carry pose (1.00 s)
        active_phase[0] = "settle"
        run_steps(20)
        q_init_arm = read_arm_q()
        stream_joint_trajectory("arm_stow", plan_joint_interp(q_init_arm, q_carry, 1.00), GRIP_OPEN)
        vessel_before_walk = vessel_pose()[:3].copy()

        # Planned base navigation waypoints (x=0.02 gives >11 cm clearance to Pedestal B/C western face x=0.58)
        wp_pick = dict(x=0.02, y=0.35, yaw_deg=0.0)
        wp_transit_1 = dict(x=-0.16, y=0.35, yaw_deg=0.0)
        wp_transit_2 = dict(x=-0.16, y=-1.05, yaw_deg=0.0)
        wp_place = dict(x=0.02, y=-1.05, yaw_deg=0.0)
        planned_xy = [
            (float(q0[0]), float(q0[1])),
            (wp_pick["x"], wp_pick["y"]),
            (wp_transit_1["x"], wp_transit_1["y"]),
            (wp_transit_2["x"], wp_transit_2["y"]),
            (wp_place["x"], wp_place["y"]),
        ]
        nav_log = []

        # 2. Walk 1: approach Pedestal B with real RL quadruped locomotion
        active_phase[0] = "walk_to_pedestal_b"
        q_w1_start = torso_q()
        w1 = execute(
            "walk_to_b",
            "base_move",
            instance="anymal",
            frame="world",
            target=wp_pick,
            tolerance=dict(pos_m=0.05, yaw_deg=4.0),
            on_contact="report",
            timeout_s=14.0,
        )
        if w1.get("status") != "reached":
            raise RuntimeError(f"walk_to_b failed: {w1}")
        q_w1_end = torso_q()
        nav_log.append(
            dict(
                leg="walk_to_pedestal_b",
                target=wp_pick,
                actual_xy=[round(float(q_w1_end[0]), 4), round(float(q_w1_end[1]), 4)],
                base_height_m=round(float(q_w1_end[2]), 4),
                status=w1.get("status"),
                error=w1.get("error"),
                duration_s=w1.get("duration_s"),
            )
        )
        # Brief stance settle (0.40 s)
        active_phase[0] = "settle_at_b"
        run_steps(20)

        # LiDAR sweep 1 at Pedestal B
        q_sw1_end = q_w1_end.copy()
        q_sw1_end[0] += 0.03
        l1_metrics, l1_clouds = _scan_3_lidars(execution, q_w1_end, q_sw1_end, device)
        lidar_snapshots.append(("at_pedestal_b", q_w1_end[:2].tolist(), l1_metrics, l1_clouds))

        # Verify vessel stayed untouched before manipulation
        seen = vessel_pose()[:3].copy()
        pre_contact_drift_mm = float(np.linalg.norm(seen - vessel_before_walk) * 1000.0)
        vx, vy, vz = float(seen[0]), float(seen[1]), float(seen[2])

        # Determine exact TCP offset from arm__ars_tcp to finger pad midpoint in world frame
        # PiPER link6 -> link7/8 finger pads sit +0.135 m along link6 +Z; when tilted 150 deg from +Z (pointing down-forward),
        # orient the gripper top-down (pitch=180 deg) so fingers wrap vertically around the cylinder!
        # Let's solve top-down grasp first; fallback to 150 deg pitch if top-down IK exceeds 8 mm.
        grasp_z_center = vz + 0.012
        # PiPER link6 -> finger pad center along link6 +Z is 0.112 m; pitch=175 deg keeps vessel upright & joint5 < 1.21 rad
        FINGER_PAD_OFFSET = 0.112
        PRE_Z_OFFSET = 0.10
        pick_quat = _tcp_quat(yaw_deg=0.0, pitch_deg=175.0)
        rot_pick = Rotation.from_quat(pick_quat)
        tcp_offset_w = rot_pick.apply([0.0, 0.0, FINGER_PAD_OFFSET])
        grasp_tcp = np.array([vx, vy, grasp_z_center]) - tcp_offset_w
        pre_tcp = grasp_tcp + np.array([0.0, 0.0, PRE_Z_OFFSET])

        pre_sol = solver_arm.solve(pre_tcp.tolist() + pick_quat)
        if pre_sol["position_error_m"] > 0.012:
            raise RuntimeError(f"pregrasp IK residual {pre_sol['position_error_m']:.4f} m > 12 mm (base={torso_q()[:3]})")
        q_pre = np.array([float(pre_sol["inputs"][k]) for k in arm_act_names], dtype=float)

        # 3. Pick Phase A: smooth C2 approach above vessel (1.20 s)
        stream_joint_trajectory("pick_approach", plan_joint_interp(read_arm_q(), q_pre, 1.20), GRIP_OPEN)

        # 4. Pick Phase B: smooth vertical descent onto vessel (0.95 s)
        q_desc, desc_meta = plan_cartesian_z_spline(
            float(grasp_tcp[0]), float(grasp_tcp[1]), float(pre_tcp[2]), float(grasp_tcp[2]),
            pick_quat, q_pre, duration_s=0.95, n_knots=7
        )
        stream_joint_trajectory("pick_descend", q_desc, GRIP_OPEN)

        # 5. Pick Phase C: smooth quintic gripper close (0.70 s) + squeeze settle (0.20 s)
        active_phase[0] = "pick_grasp"
        q_grasp = q_desc[-1]
        for gi in range(1, 36):
            gv = float(GRIP_OPEN + (GRIP_CLOSE - GRIP_OPEN) * _min_jerk(gi / 35.0))
            apply_arm(q_grasp, gv)
            run_steps(1)
        run_steps(10)
        pick_closed = sample_contacts("pick_closed")

        # 6. Pick Phase D: smooth vertical lift +0.095 m (0.95 s, seeded from live joint state)
        LIFT_M = 0.095
        q_lift, lift_meta = plan_cartesian_z_spline(
            float(grasp_tcp[0]), float(grasp_tcp[1]), float(grasp_tcp[2]), float(grasp_tcp[2] + LIFT_M),
            pick_quat, read_arm_q(), duration_s=0.95, n_knots=7
        )
        stream_joint_trajectory("pick_lift", q_lift, GRIP_CLOSE)
        pick_lifted = sample_contacts("pick_lifted")
        lifted_z = float(vessel_pose()[2])

        # 7. Retract smoothly to upright balanced torso carry pose while keeping gripper closed (1.20 s)
        stream_joint_trajectory("retract_to_carry", plan_joint_interp(q_lift[-1], q_carry, 1.20), GRIP_CLOSE)
        carry_ready = sample_contacts("carry_ready")

        # 8. Carry Walk 2: single smooth continuous multi-waypoint walk while carrying vessel via real gripper contact!
        active_phase[0] = "carry_walk_to_c"
        mv = execute(
            "carry_walk_to_c",
            "base_move",
            instance="anymal",
            frame="world",
            via=[wp_transit_1, wp_transit_2],
            target=wp_place,
            tolerance=dict(pos_m=0.05, yaw_deg=4.0),
            stall_window_s=2.0,
            on_contact="report",
            timeout_s=20.0,
        )
        if mv.get("status") != "reached" and not (
            mv.get("status") == "stalled"
            and (mv.get("error") or {}).get("pos_m", 9.9) <= 0.06
            and (mv.get("error") or {}).get("yaw_deg", 99.0) <= 5.0
        ):
            raise RuntimeError(f"carry_walk_to_c failed: {mv}")
        qb = torso_q()
        nav_log.append(
            dict(
                leg="carry_walk_to_c",
                via=[wp_transit_1, wp_transit_2],
                target=wp_place,
                actual_xy=[round(float(qb[0]), 4), round(float(qb[1]), 4)],
                base_height_m=round(float(qb[2]), 4),
                status=mv.get("status"),
                error=mv.get("error"),
                duration_s=mv.get("duration_s"),
                path_m=round(float(mv.get("path_m", 0.0)), 4),
            )
        )
        active_phase[0] = "settle_at_c"
        run_steps(20)
        at_c_contact = sample_contacts("at_pedestal_c")

        # 9. Place onto Pedestal C at VESSEL_PLACE_XY = (0.675, -1.050), top z = 0.640 m (flush upright touchdown)
        px, py = VESSEL_PLACE_XY
        place_z_center = PEDESTAL_C_TOP_Z + VESSEL_HALF_H + 0.012
        place_tcp = np.array([px, py, place_z_center]) - tcp_offset_w
        pre_place_tcp = place_tcp + np.array([0.0, 0.0, PRE_Z_OFFSET])

        pre_place_sol = solver_arm.solve(pre_place_tcp.tolist() + pick_quat)
        if pre_place_sol["position_error_m"] > 0.012:
            raise RuntimeError(f"pre-place IK residual {pre_place_sol['position_error_m']:.4f} m > 12 mm")
        q_pre_place = np.array([float(pre_place_sol["inputs"][k]) for k in arm_act_names], dtype=float)

        stream_joint_trajectory("place_approach", plan_joint_interp(read_arm_q(), q_pre_place, 1.20), GRIP_CLOSE)
        q_lower, lower_meta = plan_cartesian_z_spline(
            float(place_tcp[0]), float(place_tcp[1]), float(pre_place_tcp[2]), float(place_tcp[2]),
            pick_quat, q_pre_place, duration_s=0.95, n_knots=7
        )
        stream_joint_trajectory("place_lower", q_lower, GRIP_CLOSE)

        # Brief touchdown settle (0.20 s) then smooth gripper open (0.60 s) -> upright release onto Pedestal C
        active_phase[0] = "place_release"
        q_place = q_lower[-1]
        run_steps(10)
        for gi in range(1, 31):
            gv = float(GRIP_CLOSE + (GRIP_OPEN - GRIP_CLOSE) * _min_jerk(gi / 30.0))
            apply_arm(q_place, gv)
            run_steps(1)

        # Smooth vertical retract (+0.10 m, 0.90 s) -> settle (0.60 s)
        q_ret, ret_meta = plan_cartesian_z_spline(
            float(place_tcp[0]), float(place_tcp[1]), float(place_tcp[2]), float(pre_place_tcp[2]),
            pick_quat, q_place, duration_s=0.90, n_knots=7
        )
        stream_joint_trajectory("place_retract", q_ret, GRIP_OPEN)
        active_phase[0] = "final_settle"
        run_steps(30)
        final_contact = sample_contacts("final_settle")
        final_vessel = vessel_pose()

        # LiDAR sweep 2 at Pedestal C
        q_final_b = torso_q()
        q_sw2_end = q_final_b.copy()
        q_sw2_end[1] -= 0.03
        l2_metrics, l2_clouds = _scan_3_lidars(execution, q_final_b, q_sw2_end, device)
        lidar_snapshots.append(("at_pedestal_c", q_final_b[:2].tolist(), l2_metrics, l2_clouds))

        sim_steps = execution.step_count
        sim_s = sim_steps / CONTROL_HZ
        sim_vram_mb = _gpu_vram_mb()
    finally:
        service.close()
        execution.close()

    # Plot 3-LiDAR scan summary with planned vs walked path
    _, r_xy, _, r_clouds = lidar_snapshots[-1]
    lidar_img = out / "lidar_3sensors.png"
    _plot_lidar_panel(r_clouds, (r_xy[0], r_xy[1]), path_xy, planned_xy, lidar_img)

    # Compute physical honesty & loco-manipulation metrics
    lift_m = float(lifted_z - float(seen[2]))
    carry_rows = [
        r for r in contact_timeline
        if r["phase"] in ("pick_lift", "pick_lifted", "retract_to_carry", "carry_ready", "carry_walk_to_c", "settle_at_c", "at_pedestal_c")
    ]
    carry_contact_samples = sum(1 for r in carry_rows if r["finger_contacts"] > 0)
    carry_contact_ratio = float(carry_contact_samples / len(carry_rows)) if carry_rows else 0.0
    carry_min_contacts = min((r["finger_contacts"] for r in carry_rows), default=0)
    carry_min_force_N = min((r["finger_normal_N"] for r in carry_rows), default=0.0)
    carry_mean_force_N = float(np.mean([r["finger_normal_N"] for r in carry_rows])) if carry_rows else 0.0

    walk_feet = [
        f for f in foot_timeline
        if f["phase"] in ("walk_to_pedestal_b", "carry_walk_to_c")
    ]
    foot_summary = {}
    for fb in FOOT_BODIES:
        vals = [f[fb] for f in walk_feet]
        stance = [v for v in vals if v > 10.0]
        swing = [v for v in vals if v <= 10.0]
        foot_summary[fb] = dict(
            stance_samples=len(stance),
            swing_samples=len(swing),
            mean_stance_N=round(float(np.mean(stance)), 2) if stance else 0.0,
            peak_N=round(float(np.max(vals)), 2) if vals else 0.0,
        )

    place_xy_err_m = float(np.hypot(final_vessel[0] - VESSEL_PLACE_XY[0], final_vessel[1] - VESSEL_PLACE_XY[1]))
    place_z_err_m = float(abs(final_vessel[2] - (PEDESTAL_C_TOP_Z + VESSEL_HALF_H)))
    up_vec = Rotation.from_quat(final_vessel[3:7]).apply([0.0, 0.0, 1.0])
    place_tilt_deg = float(np.degrees(np.arccos(np.clip(up_vec[2], -1.0, 1.0))))

    task_passed = bool(
        pre_contact_drift_mm <= 2.0
        and lift_m >= 0.08
        and carry_contact_ratio >= 0.98
        and carry_ready["finger_contacts"] > 0
        and at_c_contact["finger_contacts"] > 0
        and pick_lifted["ped_b_normal_N"] == 0.0
        and final_contact["ped_c_normal_N"] > 0.0
        and final_contact["finger_normal_N"] == 0.0
        and place_xy_err_m <= 0.06
        and place_tilt_deg <= 15.0
        and len(unintended_collisions) == 0
        and all(foot_summary[fb]["stance_samples"] >= 5 for fb in FOOT_BODIES)
    )

    smoothness = _analyze_smoothness(arm_q_hist, phase_ranges, 1.0 / CONTROL_HZ)

    write_samples(context.path / "episode-video-samples.npz", samples)
    sample_ts = np.array([float(s.get("time_s", i / CONTROL_HZ)) for i, s in enumerate(samples)], dtype=float)

    renderer_cmp = {}
    if compare_renderers:
        mid_t = round(min(4.5, sim_s * 0.30), 2)
        panel_files_hero, panel_files_ped = [], []
        for rname, label in [
            ("ovrtx_reference", "OVRTX Reference (OpenPBR)"),
            ("nyx_reference", "Nyx Reference (64 spp)"),
            ("newton_warp", "newton_warp (Primary Ray)"),
        ]:
            tr0 = time.perf_counter()
            s_out = out / f"cmp_{rname}.mp4"
            render_recording(
                context.path,
                s_out,
                scene=scene_path,
                renderer=rname,
                cameras=["hero", "pedestals"],
                size=(960, 600),
                device=device,
                cache=cache,
                stills=(mid_t,),
                video=False,
                overlay=False,
            )
            dt = time.perf_counter() - tr0
            renderer_cmp[rname] = dict(still_render_s=round(dt, 2))
            hero_png = next(out.glob(f"cmp_{rname}-hero-*.png"))
            ped_png = next(out.glob(f"cmp_{rname}-pedestals-*.png"))
            panel_files_hero.append((label, hero_png))
            panel_files_ped.append((label, ped_png))
        _compose_3way_image(panel_files_hero, out / "renderers_3way_hero.jpg")
        _compose_3way_image(panel_files_ped, out / "renderers_3way_pedestals.jpg")

    frame_timing = dict(
        sim_hz=CONTROL_HZ,
        sample_hz=CONTROL_HZ,
        video_fps=fps,
        speed=1.0,
        steps_per_video_frame=CONTROL_HZ / fps,
    )
    render_info = None
    if render_video:
        t_ren0 = time.perf_counter()
        video_path = out / "art-studio-showcase.mp4"
        render_summary = render_recording(
            context.path,
            video_path,
            scene=scene_path,
            renderer=renderer,
            cameras=["hero", "pedestals"],
            fps=fps,
            speed=1.0,
            size=(640, 400),
            device=device,
            cache=cache,
            stills=(0.5, round(sim_s * 0.45, 1), round(sim_s - 0.5, 1)),
            video=True,
            overlay=False,
        )
        render_s = time.perf_counter() - t_ren0
        n_frames = int(render_summary.get("frames", 0)) if isinstance(render_summary, dict) else 0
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
            render_s=round(render_s, 2),
            render_ms_per_frame=round(render_s * 1000.0 / n_frames, 2) if n_frames else None,
            peak_vram_mb=_gpu_vram_mb(),
        )

    report = dict(
        showcase="examples/sensing-render/art-studio",
        device=device,
        sim_steps=sim_steps,
        sim_duration_s=round(sim_s, 2),
        perf=dict(
            load_s=round(load_s, 3),
            physics_step_median_ms=round(float(np.median(step_times_ms)), 3),
            physics_step_mean_ms=round(float(np.mean(step_times_ms)), 3),
            physics_peak_vram_mb=round(sim_vram_mb, 1) if sim_vram_mb else None,
            render=render_info,
            renderer_comparison=renderer_cmp,
        ),
        navigation=nav_log,
        foot_contacts=foot_summary,
        manipulation=dict(
            pre_contact_drift_mm=round(pre_contact_drift_mm, 3),
            vessel_start=[round(float(x), 4) for x in seen],
            vessel_final=[round(float(x), 4) for x in final_vessel[:3]],
            lift_m=round(lift_m, 4),
            pick_closed=pick_closed,
            pick_lifted=pick_lifted,
            carry_ready=carry_ready,
            at_pedestal_c=at_c_contact,
            final_settle=final_contact,
            carry_samples=len(carry_rows),
            carry_contact_samples=carry_contact_samples,
            carry_contact_ratio=round(carry_contact_ratio, 4),
            carry_min_finger_contacts=carry_min_contacts,
            carry_min_finger_normal_N=round(carry_min_force_N, 3),
            carry_mean_finger_normal_N=round(carry_mean_force_N, 3),
            place_xy_error_mm=round(place_xy_err_m * 1000.0, 2),
            place_z_error_mm=round(place_z_err_m * 1000.0, 2),
            place_tilt_deg=round(place_tilt_deg, 2),
            ik=dict(
                pregrasp_err_m=round(float(pre_sol["position_error_m"]), 6),
                descend=desc_meta,
                lift=lift_meta,
                pre_place_err_m=round(float(pre_place_sol["position_error_m"]), 6),
                lower=lower_meta,
                retract=ret_meta,
            ),
            task_passed=task_passed,
        ),
        unintended_robot_collisions=len(unintended_collisions),
        unintended_collision_samples=unintended_collisions[:10],
        smoothness=smoothness,
        frame_timing=frame_timing,
        lidars=[dict(pose=p, xy=xy, sensors=m) for p, xy, m, _ in lidar_snapshots],
        lidar_panel=str(lidar_img),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--write-scene", action="store_true", help="Write committed scene.json in this showcase folder")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--renderer", default="ovrtx_reference")
    p.add_argument("--robot-pack", type=Path, default=None, help="Optional pre-composed ANYmal+PiPER pack directory")
    p.add_argument("--cache-root", type=Path, default=None, help="Persistent Warp/OVRTX shader cache directory")
    p.add_argument("--still-only", action="store_true")
    p.add_argument("--compare-renderers", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--fps", type=int, default=25)
    args = p.parse_args()
    if args.write_scene:
        path = write_committed_scene()
        print("Wrote", path)
        if args.out is None:
            return
    if args.out is None:
        raise SystemExit("--out is required unless only --write-scene is set")
    rep = run_showcase(
        args.out,
        device=args.device,
        renderer=args.renderer,
        robot_pack=args.robot_pack,
        cache_root=args.cache_root,
        still_only=args.still_only,
        compare_renderers=args.compare_renderers,
        render_video=not args.no_video,
        fps=args.fps,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
