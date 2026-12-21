"""Latte art pouring example: drives the 4-DOF barista pitcher via ARS actuators, scores pattern & volume goals,
and optionally renders smooth Nyx clips (3D milk stream isosurface + 2D crema/foam surface layer) from hero,
top-down (with live overlaid pattern metrics), and side (pitcher + stream) cameras."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import effect
from ars.base.tasks.definition import load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.physics.core.particles.vessel import SpoutExitTracker
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parent
TASK = ROOT / "task.json"
TEX = ROOT / "tex"
ENV_HDR = ROOT.parents[2] / "content" / "environments" / "blinds_2k.hdr"

# Pitcher spout tip in world frame at qpos=(0, 0, 0, 0):
# pitcher origin (-0.060, 0, 0.125) + pitch hinge pivot (0.047, 0, 0.099) = (-0.013, 0, 0.224).
SPOUT_ORIGIN = (-0.013, 0.0, 0.224)
CUP_FLOOR_Z = 0.0090  # cup body z=0.0045 + inner floor z=0.0045


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def controls_for_spout(spout_xyz: tuple[float, float, float], pitch_rad: float) -> dict[str, float]:
    """Since pitch_y pivots right at the spout lip, move_x/y/z map 1:1 to spout world offset."""
    return {
        "move_x": float(spout_xyz[0] - SPOUT_ORIGIN[0]),
        "move_y": float(spout_xyz[1] - SPOUT_ORIGIN[1]),
        "move_z": float(spout_xyz[2] - SPOUT_ORIGIN[2]),
        "tilt": float(pitch_rad),
    }


def trajectory_heart(t_s: float, z_surf_world: float):
    """3-phase barista heart pour: high-pour submerged base -> low-pour blooming microfoam disc ->
    lifted upright cutoff -> raised high-momentum pull-through carving two rounded lobes, crisp V-cleft,
    and tapered heart point -> retract."""
    z_low = max(0.071, z_surf_world + 0.020)
    z_cut = max(0.172, z_surf_world + 0.130)
    z_high = max(0.168, z_surf_world + 0.128)

    if t_s < 0.36:
        f = _smoothstep(t_s / 0.36)
        return (_lerp(-0.036, -0.044, f), 0.0, _lerp(0.175, z_high, f)), _lerp(0.0, 1.24, f)
    if t_s < 1.26:
        # Phase 1: High pour (~76 mL submerged under crema, 60 -> 136 mL)
        f = (t_s - 0.36) / 0.90
        return (-0.044, 0.0, z_high), _lerp(1.24, 1.56, _smoothstep(f))
    if t_s < 1.60:
        # Stationary upright cutoff before descending
        return (-0.044, 0.0, z_high), _lerp(1.56, 0.65, _smoothstep(min(1.0, (t_s - 1.26) / 0.14)))
    if t_s < 1.78:
        # Descend close to surface over cup center, pre-tilting so pitcher belly clears cup rim
        f = _smoothstep((t_s - 1.60) / 0.18)
        return (_lerp(-0.044, -0.032, f), 0.0, _lerp(z_high, z_low, f)), _lerp(0.65, 1.05, f)
    if t_s < 2.34:
        # Phase 2: Low pour blooming centered white microfoam disc (~34 mL) with balanced gentle wiggle
        f = (t_s - 1.78) / 0.56
        wiggle = 0.00035 * math.sin(2.0 * math.pi * 3.0 * f) * math.sin(math.pi * f)
        p = _lerp(1.05, 1.64, _smoothstep(f / 0.42)) if f < 0.42 else _lerp(1.64, 1.69, _smoothstep((f - 0.42) / 0.58))
        return (_lerp(-0.032, -0.030, f), wiggle, z_low), p
    if t_s < 2.92:
        # Cutoff while lifting clear of cup rim so pitcher belly never clips porcelain wall
        f_cut = _smoothstep(min(1.0, (t_s - 2.34) / 0.16))
        z_lift = _lerp(z_low, z_low + 0.052, f_cut)
        return (-0.030, 0.0, z_lift), _lerp(1.69, 0.55, f_cut)
    if t_s < 3.14:
        # Lift high behind the white disc while staying clear of the left cup rim
        f = _smoothstep((t_s - 2.92) / 0.22)
        return (_lerp(-0.030, -0.074, f), 0.0, _lerp(z_low + 0.052, z_cut, f)), 0.55
    if t_s < 3.68:
        # Establish coherent plunging stream in dark crema behind the top of the white disc
        f = (t_s - 3.14) / 0.54
        p = _lerp(0.55, 1.84, _smoothstep(f / 0.66)) if f < 0.66 else _lerp(1.84, 1.88, (f - 0.66) / 0.34)
        return (-0.074, 0.0, z_cut), p
    if t_s < 4.18:
        # Phase 3: Brisk pull-through across centerline carving V-cleft, twin lobes & tapered heart tip
        f = (t_s - 3.68) / 0.50
        return (_lerp(-0.074, -0.015, f), 0.0, z_cut), _lerp(1.88, 1.925, f)
    if t_s < 4.54:
        # Stationary cutoff at exit before retracting
        return (-0.015, 0.0, z_cut), _lerp(1.925, 0.40, _smoothstep(min(1.0, (t_s - 4.18) / 0.14)))
    # Phase 4: Retract pitcher aside so hero and top cameras reveal the finished cup unobstructed
    f = _smoothstep((t_s - 4.54) / 0.48)
    return (_lerp(-0.015, -0.130, f), 0.0, _lerp(z_cut, 0.215, f)), _lerp(0.40, 0.10, f)


def trajectory_tulip(t_s: float, z_surf_world: float):
    """3-tier stacked barista tulip pour: high-pour base -> 3 distinct low-pour floating crescents
    stepping back with dark crema separator arcs -> raised pull-through cut -> retract."""
    z_low = max(0.072, z_surf_world + 0.021)
    z_cut = max(0.178, z_surf_world + 0.134)
    z_high = max(0.168, z_surf_world + 0.128)

    if t_s < 0.36:
        f = _smoothstep(t_s / 0.36)
        return (_lerp(-0.036, -0.044, f), 0.0, _lerp(0.175, z_high, f)), _lerp(0.0, 1.22, f)
    if t_s < 1.20:
        f = (t_s - 0.36) / 0.84
        return (-0.044, 0.0, z_high), _lerp(1.22, 1.49, _smoothstep(f))
    if t_s < 1.54:
        return (-0.044, 0.0, z_high), _lerp(1.49, 0.65, _smoothstep(min(1.0, (t_s - 1.20) / 0.14)))
    if t_s < 1.72:
        f = _smoothstep((t_s - 1.54) / 0.18)
        return (_lerp(-0.044, -0.026, f), 0.0, _lerp(z_high, z_low, f)), _lerp(0.65, 1.08, f)
    # Tier 1 (front crescent, centered cleanly inside right half of cup)
    if t_s < 2.06:
        f = (t_s - 1.72) / 0.34
        p = _lerp(1.08, 1.57, _smoothstep(f / 0.55)) if f < 0.55 else _lerp(1.57, 1.60, (f - 0.55) / 0.45)
        return (_lerp(-0.026, -0.024, f), 0.0, z_low), p
    if t_s < 2.64:
        f_cut = _smoothstep(min(1.0, (t_s - 2.06) / 0.14))
        return (-0.024, 0.0, _lerp(z_low, z_low + 0.046, f_cut)), _lerp(1.60, 0.65, f_cut)
    if t_s < 2.84:
        f = _smoothstep((t_s - 2.64) / 0.20)
        return (_lerp(-0.024, -0.043, f), 0.0, _lerp(z_low + 0.046, z_low, f)), _lerp(0.65, 1.08, f)
    # Tier 2 (middle crescent wrapping Tier 1 with dark crema arc)
    if t_s < 3.18:
        f = (t_s - 2.84) / 0.34
        p = _lerp(1.08, 1.63, _smoothstep(f / 0.55)) if f < 0.55 else _lerp(1.63, 1.66, (f - 0.55) / 0.45)
        return (_lerp(-0.043, -0.041, f), 0.0, z_low), p
    if t_s < 3.76:
        f_cut = _smoothstep(min(1.0, (t_s - 3.18) / 0.14))
        return (-0.041, 0.0, _lerp(z_low, z_low + 0.046, f_cut)), _lerp(1.66, 0.65, f_cut)
    if t_s < 3.96:
        f = _smoothstep((t_s - 3.76) / 0.20)
        return (_lerp(-0.041, -0.058, f), 0.0, _lerp(z_low + 0.046, z_low, f)), _lerp(0.65, 1.08, f)
    # Tier 3 (rear bud wrapping Tier 2 with dark crema arc)
    if t_s < 4.28:
        f = (t_s - 3.96) / 0.32
        p = _lerp(1.08, 1.69, _smoothstep(f / 0.58)) if f < 0.58 else _lerp(1.69, 1.72, (f - 0.58) / 0.42)
        return (_lerp(-0.058, -0.056, f), 0.0, z_low), p
    if t_s < 4.86:
        f_cut = _smoothstep(min(1.0, (t_s - 4.28) / 0.16))
        return (-0.056, 0.0, _lerp(z_low, z_low + 0.052, f_cut)), _lerp(1.72, 0.55, f_cut)
    if t_s < 5.08:
        f = _smoothstep((t_s - 4.86) / 0.22)
        return (_lerp(-0.056, -0.075, f), 0.0, _lerp(z_low + 0.052, z_cut, f)), 0.55
    if t_s < 5.60:
        f = (t_s - 5.08) / 0.52
        p = _lerp(0.55, 1.81, _smoothstep(f / 0.68)) if f < 0.68 else _lerp(1.81, 1.84, (f - 0.68) / 0.32)
        return (-0.075, 0.0, z_cut), p
    if t_s < 6.06:
        f = (t_s - 5.60) / 0.46
        return (_lerp(-0.075, -0.018, f), 0.0, z_cut), _lerp(1.84, 1.875, f)
    if t_s < 6.42:
        return (-0.018, 0.0, z_cut), _lerp(1.875, 0.40, _smoothstep(min(1.0, (t_s - 6.06) / 0.14)))
    f = _smoothstep((t_s - 6.42) / 0.48)
    return (_lerp(-0.018, -0.130, f), 0.0, _lerp(z_cut, 0.215, f)), _lerp(0.40, 0.10, f)


def trajectory_high_only(t_s: float, z_surf_world: float):
    """Control pour: high pour only (submerges under crema, minimal surface foam)."""
    z_high = max(0.168, z_surf_world + 0.128)
    if t_s < 0.40:
        f = _smoothstep(t_s / 0.40)
        return (_lerp(-0.032, -0.038, f), 0.0, _lerp(0.175, z_high, f)), _lerp(0.0, 1.24, f)
    if t_s < 3.00:
        f = (t_s - 0.40) / 2.60
        return (-0.038, 0.0, z_high), _lerp(1.24, 1.92, _smoothstep(f))
    if t_s < 3.40:
        return (-0.038, 0.0, z_high), _lerp(1.92, 0.45, _smoothstep(min(1.0, (t_s - 3.00) / 0.16)))
    f = _smoothstep((t_s - 3.40) / 0.45)
    return (_lerp(-0.038, -0.130, f), 0.0, _lerp(z_high, 0.215, f)), _lerp(0.45, 0.10, f)


TRAJECTORIES = {"heart": trajectory_heart, "tulip": trajectory_tulip, "high_only": trajectory_high_only}
PATTERN_STEPS = {"heart": 312, "tulip": 422, "high_only": 240}


def cafe_appearance():
    """CC0 PBR appearance matching café counter, brushed steel pitcher, porcelain cup and warm studio HDR."""
    materials = [
        {"shapes": "*counter_vis*", "base_color": [0.88, 0.82, 0.76], "roughness": 0.45, "metallic": 0.0,
         "base_color_texture": {"path": str(TEX / "counter_wood_diff.jpg"), "projection": "mesh"},
         "normal_texture": {"path": str(TEX / "counter_wood_nrm.jpg"), "projection": "mesh"},
         "orm_texture": {"path": str(TEX / "counter_wood_orm.jpg"), "projection": "mesh"}},
        {"shapes": "*backdrop_vis*", "base_color": [0.95, 0.93, 0.89], "roughness": 0.38, "metallic": 0.0,
         "base_color_texture": {"path": str(TEX / "wall_tile_diff.jpg"), "projection": "mesh"},
         "normal_texture": {"path": str(TEX / "wall_tile_nrm.jpg"), "projection": "mesh"},
         "orm_texture": {"path": str(TEX / "wall_tile_orm.jpg"), "projection": "mesh"}},
        {"shapes": "*pitcher_vis*", "base_color": [0.84, 0.86, 0.89], "roughness": 0.20, "metallic": 0.92,
         "base_color_texture": {"path": str(TEX / "steel_diff.jpg"), "projection": "mesh"},
         "orm_texture": {"path": str(TEX / "steel_orm.jpg"), "projection": "mesh"}},
        {"shapes": "*cup_vis*", "base_color": [0.95, 0.93, 0.89], "roughness": 0.09, "metallic": 0.0},
        {"shapes": "*saucer_vis*", "base_color": [0.95, 0.93, 0.89], "roughness": 0.11, "metallic": 0.0},
    ]
    env = {"hdr": str(ENV_HDR), "multiplier": 1.25, "rotation_deg": 40.0} if ENV_HDR.is_file() else None
    lights = [
        {"type": "directional", "direction": [0.22, 0.48, -0.85], "color": [1.0, 0.96, 0.90], "intensity_lux": 2.2},
        {"type": "point", "position": [0.28, -0.35, 0.48], "color": [1.0, 0.94, 0.86], "intensity_cd": 11.0, "range": 2.5},
    ]
    return {"materials": materials, "key_light": False, "lights": lights, "environment": env,
            "view": {"tone_mapper": "Neutral", "exposure_ev": -0.05}}


def _load_font(size: int):
    from PIL import ImageFont
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _annotate_top_frame(img: np.ndarray, sf: dict, spilled_ml: float, t_s: float, pattern: str,
                        goal_ok: bool) -> np.ndarray:
    """Attach a crisp espresso-toned live metrics HUD banner above the top-down Nyx frame."""
    from PIL import Image, ImageDraw
    h, w = img.shape[:2]
    bar_h = 68
    canvas = Image.new("RGB", (w, h + bar_h), (24, 16, 12))
    canvas.paste(Image.fromarray(img), (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([(0, bar_h - 2), (w, bar_h)], fill=(120, 76, 44))
    font_lg = _load_font(16)
    font_sm = _load_font(13)

    if pattern == "tulip":
        primary_lbl = f"tulip_iou {sf['tulip_iou']:.3f}  sym {sf['symmetry']:.3f}"
    else:
        primary_lbl = f"heart_iou {sf['heart_iou']:.3f}  sym {sf['symmetry']:.3f}"
    vol_lbl = f"vol {sf['volume_ml']:.1f} mL"
    spill_lbl = f"spill {spilled_ml:.2f} mL"
    cov_lbl = f"cov {sf['coverage']:.2f}"
    ew = sf["edge_width_mm"]
    edge_lbl = f"edge {ew:.2f}mm" if ew < 50.0 else "edge --"
    time_lbl = f"t={t_s:4.2f}s"

    draw.text((12, 9), primary_lbl, fill=(248, 238, 224), font=font_lg)
    if pattern == "heart":
        badge = "PASS" if goal_ok else "POURING"
        bcol = (94, 214, 124) if goal_ok else (228, 178, 96)
        draw.text((w - 92, 9), badge, fill=bcol, font=font_lg)
    else:
        draw.text((w - 78, 9), pattern.upper(), fill=(232, 194, 140), font=font_lg)
    draw.text((12, 39), f"{vol_lbl} | {spill_lbl} | {cov_lbl} | {edge_lbl} | {time_lbl}",
              fill=(214, 196, 176), font=font_sm)
    return np.asarray(canvas, dtype=np.uint8)


def _encode_mp4(pngs: list[Path], mp4: Path, fps: int = 30) -> None:
    if not pngs:
        return
    import av
    from PIL import Image
    first = np.asarray(Image.open(pngs[0]).convert("RGB"))
    h, w = first.shape[:2]
    with av.open(str(mp4), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "18"}
        for fp in pngs:
            vf = av.VideoFrame.from_ndarray(np.asarray(Image.open(fp).convert("RGB")), format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def run_pour(pattern: str = "heart", device: str = "cuda:0", cache: Path | None = None,
             render: bool = False, out_dir: Path | None = None, spp: int = 32, steps: int | None = None,
             views: tuple[str, ...] = ("hero",)):
    task = load_task(TASK)
    traj = TRAJECTORIES[pattern]
    if steps is None:
        steps = PATTERN_STEPS[pattern]
    e = compile_scene(task.scene, device=device, use_cuda_graph=device.startswith("cuda"),
                      cache=cache or (out_dir / "cache" if out_dir else Path.cwd() / ".cache"), checkpoints=False)
    renderer = None
    view_cfg: dict[str, dict] = {}
    view_dirs: dict[str, Path] = {}
    try:
        if render and out_dir is not None:
            from PIL import Image
            from ars.world.render.contract import pinhole_view
            from ars.world.render.nyx.renderer import NyxStreamRenderer
            from scipy.spatial.transform import Rotation

            def _cam_view(cam):
                m = np.eye(4, dtype=np.float64)
                m[:3, :3] = Rotation.from_quat(cam.mount.quaternion).as_matrix()
                m[:3, 3] = cam.mount.position
                fx, fy, cx, cy = cam.intrinsics
                return dict(width=cam.width, height=cam.height,
                            intrinsics=dict(fx=float(fx), fy=float(fy), cx=float(cx), cy=float(cy)),
                            world_from_optical=m, options={"spp": spp, "denoise": True})

            out_dir.mkdir(parents=True, exist_ok=True)
            renderer = NyxStreamRenderer(e, out_dir / "nyx_work", id="nyx_fast", mode="FastPathTracer",
                                         anti_aliasing="MSAA_2X", appearance=cafe_appearance())
            cams_by_id = {c.id: _cam_view(c) for c in task.scene.camera_rig.cameras}
            view_cfg = cams_by_id
            for v in views:
                if v in cams_by_id:
                    d = out_dir / f"frames_{pattern}_{v}"
                    d.mkdir(parents=True, exist_ok=True)
                    view_dirs[v] = d

        ev = GoalEvaluator(task.goal)
        ms, render_ms, first_s, verdict = [], [], None, None
        sf_sys = effect(e, "surface_fluid").render()
        layer = sf_sys.layers[0]
        spout_tracker = SpoutExitTracker.from_mesh(e.model, "pitcher", ROOT / "rig" / "meshes" / "pitcher_visual.obj")

        for i in range(steps):
            t_s = i / float(task.scene.control_hz)
            z_surf_w = CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
            spout_xyz, pitch = traj(t_s, z_surf_w)
            e.robots.set_actuator_controls("rig", controls_for_spout(spout_xyz, pitch))
            t0 = perf_counter()
            e.step()
            wp.synchronize_device(e.model.device)
            ms.append(1000.0 * (perf_counter() - t0))
            spout_tracker.update_with_flags(e.state_0, e.model.particle_flags, i)

            need_snap = (
                i % 5 == 0
                or i == steps - 1
                or (first_s is None and i >= 220)
                or (renderer is not None and "top" in view_dirs and i % 2 == 0)
            )
            snap = None
            if need_snap:
                snap = e.snapshot()
                verdict = ev(snap)
                if verdict.success and first_s is None:
                    first_s = snap["time_s"]

            if renderer is not None and i % 2 == 0 and view_dirs:
                from PIL import Image
                vnames = list(view_dirs.keys())
                tr0 = perf_counter()
                batch = renderer.render(e.state_0, [pinhole_view(view_cfg[v]) for v in vnames], frozenset({"color"}))
                render_ms.append(1000.0 * (perf_counter() - tr0))
                for v, out in zip(vnames, batch):
                    img = out["color"]
                    if v == "top":
                        img = _annotate_top_frame(
                            img, snap["surface_fluids"]["latte"],
                            snap["particle_regions"]["milk"]["volumes_ml"]["spilled"],
                            snap["time_s"], pattern, bool(verdict and verdict.success),
                        )
                    Image.fromarray(img).save(view_dirs[v] / f"frame_{i//2:04d}.png", compress_level=1)

        snap = e.snapshot()
        verdict = ev(snap)
        if out_dir is not None:
            from PIL import Image
            out_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(layer.render_rgb()).save(out_dir / f"surface_{pattern}.png")
            if renderer is not None:
                still_names = [v for v in ("hero", "top", "side") if v in view_cfg]
                if still_names:
                    batch = renderer.render(e.state_0, [pinhole_view(view_cfg[v]) for v in still_names], frozenset({"color"}))
                    for still_v, out in zip(still_names, batch):
                        Image.fromarray(out["color"]).save(out_dir / f"{still_v}_{pattern}.png")
                mp4_names = {
                    "hero": f"latteart_{pattern}_framework.mp4",
                    "top": f"latteart_{pattern}_top_metrics.mp4",
                    "side": f"latteart_{pattern}_side.mp4",
                }
                for v, fdir in view_dirs.items():
                    _encode_mp4(sorted(fdir.glob("frame_*.png")), out_dir / mp4_names[v], fps=30)

        return {
            "pattern": pattern,
            "captured": e.captured,
            "particle_report": e.particle_report,
            "surface_fluid": snap["surface_fluids"]["latte"],
            "milk_volumes_ml": snap["particle_regions"]["milk"]["volumes_ml"],
            "spout": spout_tracker.summary(),
            "particle_loads": snap["particle_loads"],
            "health": {k: snap["run_health"][k] for k in ("nonfinite", "particle_pass_through")},
            "goal_success": verdict.success,
            "goal_first_s": first_s,
            "mean_ms_per_frame": round(mean(ms[10:]), 2),
            "mean_render_ms_per_frame": round(mean(render_ms), 2) if render_ms else None,
        }
    finally:
        if renderer is not None:
            renderer.close()
        e.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pattern", choices=tuple(TRAJECTORIES), default="heart")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--render", action="store_true")
    p.add_argument("--views", default="hero", help="Comma-separated cameras to record as mp4 (hero,top,side)")
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--steps", type=int, default=None)
    args = p.parse_args()
    views = tuple(v.strip() for v in args.views.split(",") if v.strip())
    res = run_pour(args.pattern, args.device, args.cache, args.render, args.out, args.spp, args.steps, views)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
