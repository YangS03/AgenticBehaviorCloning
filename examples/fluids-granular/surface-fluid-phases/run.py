"""Two-phase SurfaceFluid demo: empty cup (initial_ml=0) -> emitter base fill -> steamed milk heart pour.

Demonstrates:
1. Empty-cup initial_ml=0 (hidden disk while volume == 0, collider-clamped floor absorption band).
2. Per-material phase roles (base_materials=['espresso'] accumulates volume & crema with zero foam;
   surface_materials=['milk'] uses v_crit_mps float-vs-submerge gating to draw the heart).
3. 3D -> surface hand-off with exact volume conservation and cursor-based emitter readout.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.tasks.definition import load_task
from ars.base.tasks.goals import GoalEvaluator
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parent
LATTE_DIR = ROOT.parent / "latte-art"
TASK = ROOT / "task.json"
BREW_STEPS = 126  # 2.10 s: 60 mL @ 36 mL/s finishes at 1.67 s + 0.43 s settle into 2D base


def _latte_pour():
    p = str(LATTE_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)
    import pour
    return pour


def demo_appearance():
    pour = _latte_pour()
    app = pour.cafe_appearance()
    app["materials"] = list(app["materials"]) + [
        {"shapes": "*brew_arm*", "base_color": [0.76, 0.78, 0.81], "roughness": 0.22, "metallic": 0.92},
        {"shapes": "*brew_nozzle*", "base_color": [0.72, 0.74, 0.78], "roughness": 0.18, "metallic": 0.94},
    ]
    return app


def run_demo(device: str = "cuda:0", cache: Path | None = None, render: bool = False,
             out_dir: Path | None = None, spp: int = 24, render_every: int = 2,
             width: int = 960, height: int = 540):
    pour = _latte_pour()
    task = load_task(TASK)
    ev = GoalEvaluator(task.goal)
    t0 = perf_counter()
    e = compile_scene(task.scene, device=device, use_cuda_graph=device.startswith("cuda"),
                      cache=cache, checkpoints=False)
    compile_s = perf_counter() - t0
    renderer = None
    hero_pngs = []
    try:
        layer = effect(e, "surface_fluid").render().layers[0]
        if render:
            from PIL import Image
            from scipy.spatial.transform import Rotation
            from ars.world.render.nyx.renderer import NyxStreamRenderer
            out_dir = Path(out_dir or (ROOT / "out"))
            out_dir.mkdir(parents=True, exist_ok=True)
            frames_dir = out_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            renderer = NyxStreamRenderer(e, out_dir / "nyx_work", id="nyx_fast", mode="FastPathTracer",
                                         anti_aliasing="MSAA_2X", appearance=demo_appearance())
            cam = task.scene.camera_rig.cameras[0]
            m = np.eye(4, dtype=np.float64)
            m[:3, :3] = Rotation.from_quat(cam.mount.quaternion).as_matrix()
            m[:3, 3] = cam.mount.position
            sx, sy = width / float(cam.width), height / float(cam.height)
            fx, fy, cx, cy = cam.intrinsics
            view = dict(
                width=width, height=height,
                intrinsics=dict(fx=float(fx) * sx, fy=float(fy) * sy, cx=float(cx) * sx, cy=float(cy) * sy),
                world_from_optical=m,
                options={"spp": spp, "denoise": True},
            )

        snap0 = e.snapshot()
        phase1_snap = None
        goal_ok = False
        goal_first_s = None
        total_steps = task.max_steps
        step_times = []

        for i in range(total_steps):
            if i < BREW_STEPS:
                e.robots.set_actuator_controls("rig", {"move_x": 0.0, "move_y": 0.0, "move_z": 0.0, "tilt": 0.0})
            else:
                z_surf_w = pour.CUP_FLOOR_Z + (layer._host_scalars[layer.S_Z_SURF] - layer.profile.floor)
                spout_xyz, pitch = pour.trajectory_heart((i - BREW_STEPS) / 60.0, z_surf_w)
                e.robots.set_actuator_controls("rig", pour.controls_for_spout(spout_xyz, pitch))
            ts = perf_counter()
            e.step()
            step_times.append((perf_counter() - ts) * 1000.0)

            if i == BREW_STEPS - 1:
                phase1_snap = e.snapshot()
            if i % 5 == 0 or i == total_steps - 1:
                snap = e.snapshot()
                verdict = ev(snap)
                if verdict.success:
                    goal_ok = True
                    if goal_first_s is None:
                        goal_first_s = round(snap["time_s"], 3)
            if renderer is not None and (i % render_every == 0 or i == total_steps - 1):
                img = renderer.capture(e.state_0, view)[0]["color"]
                fp = frames_dir / f"hero_{i:04d}.png"
                Image.fromarray(img).save(fp, compress_level=1)
                hero_pngs.append(fp)

        final_snap = e.snapshot()
        verdict = ev(final_snap)
        if verdict.success:
            goal_ok = True
            if goal_first_s is None:
                goal_first_s = round(final_snap["time_s"], 3)

        clip_path = None
        if renderer is not None and hero_pngs:
            clip_path = str(out_dir / "surface_fluid_phases.mp4")
            pour._encode_mp4(hero_pngs, Path(clip_path), fps=max(1, 60 // render_every))

        return {
            "compile_s": round(compile_s, 3),
            "step_ms_mean": round(float(np.mean(step_times)), 2),
            "captured": bool(e.captured),
            "health": {k: final_snap['run_health'][k] for k in ('nonfinite', 'particle_pass_through')},
            "initial_surface_fluid": snap0["surface_fluids"]["latte"],
            "phase1_surface_fluid": phase1_snap["surface_fluids"]["latte"],
            "phase1_espresso": phase1_snap["particle_regions"]["espresso"],
            "final_surface_fluid": final_snap["surface_fluids"]["latte"],
            "final_espresso": final_snap["particle_regions"]["espresso"],
            "final_milk": final_snap["particle_regions"]["milk"],
            "goal_success": goal_ok,
            "goal_first_s": goal_first_s,
            "clip": clip_path,
        }
    finally:
        if renderer is not None:
            renderer.close()
        e.close()


def main():
    ap = argparse.ArgumentParser(description="Two-phase SurfaceFluid demo (empty cup -> brew -> latte heart)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--render-every", type=int, default=2)
    args = ap.parse_args()
    res = run_demo(device=args.device, cache=args.cache, render=args.render,
                   out_dir=args.out, spp=args.spp, render_every=args.render_every)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
