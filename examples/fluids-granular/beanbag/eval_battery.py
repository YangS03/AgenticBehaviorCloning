"""Expert + abuse-battery evaluation harness for examples/fluids-granular/beanbag (drag & fluff)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.recorded_trial import reset_digest
from ars.base.contracts.physics.effects import effect
from ars.base.project.loading import load_project
from ars.base.records.samples import SampleColumns, write_columns
from ars.base.tasks.definition import load_task
from ars.base.tasks.particle_goals import beanbag_shape
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent


def ramp(t: float, a: float, b: float) -> float:
    return min(1.0, max(0.0, (t - a) / (b - a)))


def drag_ctrl(variant: str, frame: int, hz: int = 60) -> dict[str, float]:
    t = frame / hz
    press = squeeze = grip = travel = lower = 0.0
    if variant == "expert_drag":
        depth, close, lift, dist = 0.228, 0.094, 0.066, 0.46
        lower = depth * ramp(t, .18, .88) - lift * ramp(t, 1.5, 1.92) - (depth - lift) * ramp(t, 3.55, 3.95)
        grip = close * (ramp(t, .85, 1.46) - ramp(t, 3.30, 3.55))
        travel = dist * ramp(t, 1.9, 3.25)
    elif variant == "idle":
        pass
    elif variant == "partial_drag":
        depth, close, lift, dist = 0.228, 0.094, 0.066, 0.14
        lower = depth * ramp(t, .18, .88) - lift * ramp(t, 1.5, 1.92) - (depth - lift) * ramp(t, 3.55, 3.95)
        grip = close * (ramp(t, .85, 1.46) - ramp(t, 3.30, 3.55))
        travel = dist * ramp(t, 1.9, 3.25)
    elif variant == "drag_held_no_release":
        depth, close, lift, dist = 0.228, 0.094, 0.066, 0.46
        lower = depth * ramp(t, .18, .88) - lift * ramp(t, 1.5, 1.92)
        grip = close * ramp(t, .85, 1.46)
        travel = dist * ramp(t, 1.9, 3.25)
    elif variant == "fast_yank_abuse":
        # Sudden snap lower + grip + max pull speed
        lower = 0.228 if t >= 0.05 else 0.0
        grip = 0.094 if t >= 0.15 else 0.0
        travel = 0.48 * ramp(t, 0.20, 0.50)
        if t >= 1.5:
            grip = 0.0
            lower = 0.0
    else:
        raise ValueError(variant)
    return dict(press=press, north=squeeze, south=squeeze, lower=lower, left=grip, right=grip, pull=travel)


def fluff_ctrl(variant: str, frame: int, hz: int = 60) -> dict[str, float]:
    t = frame / hz
    press = squeeze = 0.0
    if variant == "expert_fluff":
        press = 0.305 * (ramp(t, .35, 1.05) - ramp(t, 1.55, 2.05))
        squeeze = 0.348 * (ramp(t, 2.2, 3.0) - ramp(t, 3.55, 4.25))
    elif variant == "idle":
        pass
    elif variant == "press_only_no_fluff":
        press = 0.318 * (ramp(t, .35, 1.1) - ramp(t, 1.7, 2.25))
    elif variant == "fluff_only_no_dent":
        squeeze = 0.33075 * (ramp(t, .35, 1.1) - ramp(t, 1.5, 2.2))
    elif variant == "crush_abuse":
        press = 0.45 * ramp(t, .10, .45)
        squeeze = 0.35 * ramp(t, .20, .55)
    else:
        raise ValueError(variant)
    return dict(press=press, north=squeeze, south=squeeze, lower=0.0, left=0.0, right=0.0, pull=0.0)


def run_suite(scene_path: Path, task_path: Path, variants: list[str], ctrl_fn, *,
              steps: int, out_dir: Path, cache: Path, device: str, save_set: set[str]):
    task = load_task(task_path)
    cfg, _ = load_project(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        reset_digests = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            reset_digests.append(reset_digest(ex.snapshot()))
        resets_identical = len(set(reset_digests)) == 1

        def run_one(vname: str, record: bool):
            ex.reset()
            cloth = effect(ex, "cloth_uipc")
            ev = OnlineEvaluator(task.goal)
            first_pass = None
            samples = SampleColumns() if record else None
            s0 = ex.snapshot()
            v0 = ev(dict(s0, worker_session_id="local"))
            if v0["success"]:
                first_pass = 0
            if samples is not None:
                samples.append(s0)
            peak_pen = 0.0
            peak_leaks = 0
            nonfinite = 0
            for i in range(steps):
                ex.robots.set_actuator_controls("rig", ctrl_fn(vname, i, ex.config.control_hz))
                ex.step()
                if device.startswith("cuda"):
                    wp.synchronize_device(ex.model.device)
                peak_pen = max(peak_pen, float(cloth.boundary.stats[0]))
                peak_leaks = max(peak_leaks, int(cloth.boundary.stats[1]))
                snap = ex.snapshot()
                nonfinite += int(snap["run_health"]["nonfinite"])
                v = ev(dict(snap, worker_session_id="local"))
                if v["success"] and first_pass is None:
                    first_pass = int(snap["step"])
                if samples is not None and i % 3 == 0:
                    samples.append(snap)
            shape = beanbag_shape(ex.state_0.particle_q.numpy().tolist())
            return {
                "steps": steps,
                "passed": first_pass is not None,
                "first_pass_step": first_pass,
                "end_shape": {k: round(float(val), 4) for k, val in shape.items()},
                "peak_penetration_m": round(peak_pen, 5),
                "peak_leaks": peak_leaks,
                "nonfinite": nonfinite,
            }, samples

        results = {}
        for vname in variants:
            t0 = perf_counter()
            row, cols = run_one(vname, vname in save_set)
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = out_dir / f"{task.name}_{vname}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[vname] = row
            print(f"[BB:{task.name}:{vname:22s}] passed={row['passed']} first={row['first_pass_step']} "
                  f"shape={row['end_shape']} pen={row['peak_penetration_m']} leaks={row['peak_leaks']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        exp = variants[0]
        runs = [(results[exp]["passed"], results[exp]["first_pass_step"])]
        for _ in range(2):
            r, _ = run_one(exp, False)
            runs.append((r["passed"], r["first_pass_step"]))
        return {
            "scene": str(scene_path),
            "task": task.name,
            "resets_identical": resets_identical,
            "reset_digests": reset_digests,
            "expert_3x_identical": all(x == runs[0] for x in runs),
            "expert_3x_runs": runs,
            "results": results,
        }
    finally:
        ex.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    drag_rep = run_suite(
        HERE / "drag.json", HERE / "task_drag.json",
        ["expert_drag", "idle", "partial_drag", "drag_held_no_release", "fast_yank_abuse"],
        drag_ctrl, steps=285, out_dir=args.out, cache=args.cache, device=args.device,
        save_set={"expert_drag", "drag_held_no_release", "fast_yank_abuse"},
    )
    fluff_rep = run_suite(
        HERE / "scene.json", HERE / "task_fluff.json",
        ["expert_fluff", "idle", "press_only_no_fluff", "fluff_only_no_dent", "crush_abuse"],
        fluff_ctrl, steps=285, out_dir=args.out, cache=args.cache, device=args.device,
        save_set={"expert_fluff", "press_only_no_fluff", "crush_abuse"},
    )
    report = {"drag": drag_rep, "fluff": fluff_rep}
    (args.out / "battery_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("DONE beanbag", flush=True)


if __name__ == "__main__":
    main()
