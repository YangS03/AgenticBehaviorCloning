"""Deterministic runner and performance baseline for fluids-granular/kitchen-pour.

Builds the 1:1 Poly Haven 'blinds' kitchen scene with composed KUKA iiwa 14 + Wonik
Allegro Right, runs deterministic PBF water pour (~120 mL) and/or MPM rice pour +
dough press, records load/step/render/VRAM metrics, and optionally renders Nyx stills
and highlight videos.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import warp as wp

from ars.base.contracts.scene.config import load_config
from ars.base.records.samples import SampleColumns, write_columns
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_scene import build_all  # noqa: E402


def _gpu_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()
        import os
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        idx = int(vis) if vis.isdigit() else 0
        return float(out[idx])
    except Exception:
        return 0.0


def _arm_ctrl(progress: float) -> dict[str, float]:
    """Smooth deterministic KUKA iiwa 14 + Allegro Right trajectory tracking the pour."""
    u = min(1.0, max(0.0, progress))
    s = u * u * (3.0 - 2.0 * u)  # smoothstep
    return {
        "actuator1": 0.36 - 0.08 * s,
        "actuator2": 0.46 + 0.06 * s,
        "actuator3": 0.08 - 0.04 * s,
        "actuator4": -1.55 + 0.12 * s,
        "actuator5": -0.10 + 0.10 * s,
        "actuator6": 0.88 - 0.14 * s,
        "actuator7": 0.25 + 0.45 * s,
        "hand__ffa1": 0.45 + 0.30 * s, "hand__ffa2": 0.55 + 0.25 * s, "hand__ffa3": 0.35 + 0.20 * s,
        "hand__mfa1": 0.45 + 0.30 * s, "hand__mfa2": 0.55 + 0.25 * s, "hand__mfa3": 0.35 + 0.20 * s,
        "hand__rfa1": 0.45 + 0.30 * s, "hand__rfa2": 0.55 + 0.25 * s, "hand__rfa3": 0.35 + 0.20 * s,
        "hand__tha0": 0.70 + 0.15 * s, "hand__tha1": 0.30 + 0.25 * s, "hand__tha2": 0.35 + 0.20 * s,
    }


def run_water(scene_path: Path, out_dir: Path, device: str, cache: Path) -> dict:
    t0 = perf_counter()
    cfg, _ = load_config(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    load_s = perf_counter() - t0
    samples = SampleColumns()
    samples.append(ex.snapshot())
    ms: list[float] = []
    peak_vram = _gpu_vram_mb()
    try:
        for i in range(240):  # 4.0 s at 60 Hz
            t = i / 60.0
            pour_u = min(1.0, max(0.0, (t - 0.4) / 2.2))
            ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
            ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
            t_step = perf_counter()
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            ms.append(1000.0 * (perf_counter() - t_step))
            if i % 2 == 1:
                samples.append(ex.snapshot())
            if i in (60, 120, 180, 239):
                peak_vram = max(peak_vram, _gpu_vram_mb())
        samples_path = out_dir / "water_samples.npz"
        write_columns(samples_path, samples)
        snap = ex.snapshot()
        reg = snap["particle_regions"]["water"]
        vols = reg["volumes_ml"]
        return {
            "mode": "water",
            "scene": str(scene_path),
            "samples": str(samples_path),
            "load_s": round(load_s, 3),
            "step_ms_mean": round(mean(ms[10:]), 3),
            "step_ms_p95": round(float(np.percentile(ms[10:], 95)), 3),
            "peak_vram_mb": round(peak_vram, 1),
            "particles": reg["active"],
            "transferred_ml": round(float(vols["pour_rig/receiver"]), 2),
            "transferred_fraction": round(float(vols["pour_rig/receiver"]) / 120.0, 3),
            "receiver_level_m": round(float(reg["levels"]["pour_rig/receiver"]), 5),
            "pass_through": int(snap["run_health"]["particle_pass_through"]),
            "nonfinite": int(snap["run_health"]["nonfinite"]),
        }
    finally:
        ex.close()


def run_mpm(scene_path: Path, out_dir: Path, device: str, cache: Path) -> dict:
    t0 = perf_counter()
    cfg, _ = load_config(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=False, cache=cache)
    load_s = perf_counter() - t0
    samples = SampleColumns()
    samples.append(ex.snapshot())
    ms: list[float] = []
    peak_vram = _gpu_vram_mb()
    try:
        # Measure initial dough height
        dough_span = next(s for s in ex.particle_spans if s[0] == "dough")
        q0 = ex.state_0.particle_q.numpy()[dough_span[1]:dough_span[2]].copy()
        top0 = float(np.percentile(q0[:, 2], 95))

        for i in range(210):  # 3.5 s at 60 Hz
            t = i / 60.0
            pour_u = min(1.0, max(0.0, (t - 0.3) / 1.9))
            # Press dough deeper (2.6 cm stroke -> crisp ~10 mm permanent plastic dent)
            if t < 0.7:
                press_z = 0.015
            elif t < 1.5:
                press_z = 0.015 - 0.043 * ((t - 0.7) / 0.8)
            elif t < 2.0:
                press_z = -0.028
            elif t < 2.7:
                press_z = -0.028 + 0.048 * ((t - 2.0) / 0.7)
            else:
                press_z = 0.020
            ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
            ex.robots.set_actuator_controls("dough_rig", {"press": press_z})
            ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
            t_step = perf_counter()
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            ms.append(1000.0 * (perf_counter() - t_step))
            if i % 2 == 1:
                samples.append(ex.snapshot())
            if i in (60, 120, 209):
                peak_vram = max(peak_vram, _gpu_vram_mb())
        samples_path = out_dir / "mpm_samples.npz"
        write_columns(samples_path, samples)
        snap = ex.snapshot()
        q1 = ex.state_0.particle_q.numpy()[dough_span[1]:dough_span[2]].copy()
        under = (np.abs(q0[:, 0] - 0.30) < 0.012) & (np.abs(q0[:, 1] - 0.25) < 0.012)
        dent_mm = (float(np.percentile(q0[under, 2], 95)) - float(np.percentile(q1[under, 2], 95))) * 1000.0
        reg_rice = snap["particle_regions"]["rice"]
        return {
            "mode": "mpm",
            "scene": str(scene_path),
            "samples": str(samples_path),
            "load_s": round(load_s, 3),
            "step_ms_mean": round(mean(ms[10:]), 3),
            "step_ms_p95": round(float(np.percentile(ms[10:], 95)), 3),
            "peak_vram_mb": round(peak_vram, 1),
            "rice_particles": reg_rice["active"],
            "rice_transferred_ml": round(float(reg_rice["volumes_ml"]["pour_rig/receiver"]), 2),
            "dough_dent_mm": round(dent_mm, 2),
            "dough_top0_m": round(top0, 4),
            "pass_through": int(snap["run_health"]["particle_pass_through"]),
            "nonfinite": int(snap["run_health"]["nonfinite"]),
        }
    finally:
        ex.close()


def render_media(samples: Path, scene: Path, appearance: Path, out_mp4: Path, *,
                 renderer: str = "nyx_reference", camera: str = "hero",
                 stills: list[float] | None = None, no_video: bool = False,
                 spp: int = 32, device: str = "cuda:0", cache_root: Path | None = None) -> dict:
    cmd = [
        sys.executable, "-m", "ars", "video",
        str(samples),
        "--scene", str(scene),
        "--appearance", str(appearance),
        "--out", str(out_mp4),
        "--renderer", renderer,
        "--option", f"spp={spp}",
        "--camera", camera,
        "--width", "1280",
        "--height", "720",
        "--fps", "30",
        "--device", device,
    ]
    if cache_root:
        cmd += ["--cache-root", str(cache_root)]
    for s in (stills or []):
        cmd += ["--still", str(s)]
    if no_video:
        cmd.append("--no-video")
    t0 = perf_counter()
    subprocess.run(cmd, check=True)
    wall_s = perf_counter() - t0
    meta_path = Path(str(out_mp4) + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    return {"out": str(out_mp4), "wall_s": round(wall_s, 2), "meta": meta}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--robot-cache", type=Path, default=None)
    p.add_argument("--cc0-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--mode", choices=("water", "mpm", "both"), default="both")
    p.add_argument("--render", action="store_true")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--spp", type=int, default=32)
    args = p.parse_args()

    out_dir = args.out.resolve()
    cache = (args.cache or (out_dir / "sim_cache")).resolve()
    built = build_all(out_dir, robot_cache=args.robot_cache, cc0_dir=args.cc0_dir)
    results: dict[str, object] = {}

    if args.mode in ("water", "both"):
        w = run_water(built["scene_water"], out_dir, args.device, cache)
        results["water"] = w
        if args.render:
            results["water_render_hero"] = render_media(
                Path(w["samples"]), built["scene_water"], built["appearance"],
                out_dir / "water_hero.mp4", camera="hero", stills=[0.0, 2.2, 3.8],
                no_video=args.no_video, spp=args.spp, device=args.device, cache_root=cache,
            )
            results["water_render_closeup"] = render_media(
                Path(w["samples"]), built["scene_water"], built["appearance"],
                out_dir / "water_closeup.mp4", camera="closeup", stills=[2.0, 3.6],
                no_video=args.no_video, spp=args.spp, device=args.device, cache_root=cache,
            )
    if args.mode in ("mpm", "both"):
        m = run_mpm(built["scene_mpm"], out_dir, args.device, cache)
        results["mpm"] = m
        if args.render:
            results["mpm_render_closeup"] = render_media(
                Path(m["samples"]), built["scene_mpm"], built["appearance"],
                out_dir / "mpm_closeup.mp4", camera="closeup", stills=[1.5, 3.2],
                no_video=args.no_video, spp=args.spp, device=args.device, cache_root=cache,
            )

    summary = out_dir / "results.json"
    summary.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
