"""Expert + abuse-battery evaluation harness for examples/fluids-granular/liquid-pour."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.recorded_trial import reset_digest
from ars.base.project.loading import load_project
from ars.base.records.samples import SampleColumns, write_columns
from ars.base.tasks.definition import Goal, load_task
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.json"
TASKS = {
    "full_pour": HERE / "task.json",
    "dose_pour": HERE / "task_dose.json",
}
# Legacy (pre-hardening) Goal without `always(spilled <= 6)` to prove why spill guard matters
LEGACY_GOAL = Goal.parse({
    "kind": "hold_for",
    "seconds": 0.5,
    "of": [{
        "kind": "all",
        "of": [
            {"kind": "liquid_volume", "subject": "water", "container": "rig/receiver", "lower": 96, "upper": 1000},
            {"kind": "liquid_volume", "subject": "water", "container": "rig/cup", "lower": 0, "upper": 6},
        ]
    }]
})


def tilt_schedule(variant: str, step_i: int, hz: int = 60) -> float:
    t = step_i / hz
    if variant == "expert_full":
        return 1.95 * min(1.0, max(0.0, (t - 0.5) / 2.0))
    if variant == "expert_dose":
        # Smooth tilt to 1.34 rad (~58 mL poured), return to 0.0 rad, hold upright
        if t < 0.3:
            return 0.0
        if t < 1.3:
            return 1.34 * (t - 0.3) / 1.0
        if t < 1.8:
            return 1.34
        if t < 2.6:
            return 1.34 * (1.0 - (t - 1.8) / 0.8)
        return 0.0
    if variant == "idle":
        return 0.0
    if variant == "partial_pour":
        return 1.02 * min(1.0, max(0.0, (t - 0.4) / 1.4))
    if variant == "dose_not_upright":
        # Pour ~58 mL then hold tilted instead of returning upright
        if t < 0.3:
            return 0.0
        if t < 1.3:
            return 1.34 * (t - 0.3) / 1.0
        return 1.34
    if variant == "brief_dose_flythrough":
        # Pour ~58 mL, return upright briefly (0.2 s < 0.5 s hold), then tip again to dump
        if t < 0.3:
            return 0.0
        if t < 1.3:
            return 1.34 * (t - 0.3) / 1.0
        if t < 1.8:
            return 1.34
        if t < 2.4:
            return 1.34 * (1.0 - (t - 1.8) / 0.6)
        if t < 2.6:
            return 0.0
        return 1.95 * min(1.0, (t - 2.6) / 0.5)
    if variant == "boundary_under":
        # Pour ~86 mL (< 96 mL lower bound of full_pour, > 70 mL upper bound of dose_pour)
        if t < 0.3:
            return 0.0
        if t < 1.8:
            return 1.38 * (t - 0.3) / 1.5
        return 1.38
    if variant == "fast_slam_pour":
        return 1.95 if t >= 0.05 else 0.0
    if variant == "violent_slosh_oscillate":
        if t < 0.1:
            return 0.0
        return 1.95 if (int((t - 0.1) / 0.15) % 2 == 0) else 0.0
    raise ValueError(variant)


def run_variant(ex, tasks: dict, variant: str, *, steps: int = 300, record_samples: bool = False):
    ex.reset()
    evals = {k: OnlineEvaluator(t.goal) for k, t in tasks.items()}
    evals["legacy_unhardened"] = OnlineEvaluator(LEGACY_GOAL)
    first_pass = {k: None for k in evals}
    samples = SampleColumns() if record_samples else None

    s0 = ex.snapshot()
    s0_e = dict(s0, worker_session_id="local")
    for k, ev in evals.items():
        v = ev(s0_e)
        if v["success"] and first_pass[k] is None:
            first_pass[k] = 0
    if samples is not None:
        samples.append(s0)

    max_spilled = 0.0
    max_pass_through = 0
    nonfinite = 0
    init_mass = float(ex.model.particle_mass.numpy().sum())

    for i in range(steps):
        ex.robots.set_actuator_controls("rig", {"tilt": tilt_schedule(variant, i)})
        ex.step()
        if str(ex.model.device).startswith("cuda"):
            wp.synchronize_device(ex.model.device)
        snap = ex.snapshot()
        snap_e = dict(snap, worker_session_id="local")
        reg = snap["particle_regions"]["water"]
        max_spilled = max(max_spilled, float(reg["volumes_ml"]["spilled"]))
        max_pass_through = max(max_pass_through, int(snap["run_health"]["particle_pass_through"]))
        nonfinite += int(snap["run_health"]["nonfinite"])
        for k, ev in evals.items():
            v = ev(snap_e)
            if v["success"] and first_pass[k] is None:
                first_pass[k] = int(snap["step"])
        if samples is not None and i % 2 == 1:
            samples.append(snap)

    end_snap = ex.snapshot()
    vols = end_snap["particle_regions"]["water"]["volumes_ml"]
    end_mass = float(ex.model.particle_mass.numpy().sum())
    row = {
        "steps": steps,
        "end_receiver_ml": round(float(vols["rig/receiver"]), 2),
        "end_cup_ml": round(float(vols["rig/cup"]), 2),
        "end_spilled_ml": round(float(vols["spilled"]), 2),
        "max_spilled_ml": round(max_spilled, 2),
        "pass_through": max_pass_through,
        "nonfinite": nonfinite,
        "mass_ratio": round(end_mass / init_mass, 6),
        "verdicts": {k: (first_pass[k] is not None) for k in evals},
        "first_pass_step": first_pass,
    }
    return row, samples


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    tasks = {k: load_task(v) for k, v in TASKS.items()}
    cfg, _ = load_project(SCENE)
    ex = compile_scene(cfg, device=args.device, use_cuda_graph=args.device.startswith("cuda"), cache=args.cache)
    try:
        reset_digests = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            reset_digests.append(reset_digest(ex.snapshot()))
        resets_identical = len(set(reset_digests)) == 1

        ex.reset()
        s0 = ex.snapshot()
        b0 = np.asarray(s0["body_q"])[:, :3]
        max_bdrift = 0.0
        for _ in range(60):
            ex.step()
            b1 = np.asarray(ex.snapshot()["body_q"])[:, :3]
            max_bdrift = max(max_bdrift, float(np.linalg.norm(b1 - b0, axis=1).max()))

        variants = [
            "expert_full",
            "expert_dose",
            "idle",
            "partial_pour",
            "dose_not_upright",
            "brief_dose_flythrough",
            "boundary_under",
            "fast_slam_pour",
            "violent_slosh_oscillate",
        ]
        save_set = {"expert_full", "expert_dose", "fast_slam_pour", "violent_slosh_oscillate"}
        results = {}
        for v in variants:
            t0 = perf_counter()
            row, cols = run_variant(ex, tasks, v, steps=300 if "dose" in v else 240, record_samples=(v in save_set))
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = args.out / f"{v}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[v] = row
            print(f"[LP:{v:24s}] verdicts={row['verdicts']} first={row['first_pass_step']} "
                  f"rcv={row['end_receiver_ml']} cup={row['end_cup_ml']} max_spill={row['max_spilled_ml']} "
                  f"pt={row['pass_through']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        # 3x determinism for both experts
        det = {}
        for exp_name, stp in (("expert_full", 240), ("expert_dose", 300)):
            runs = [(results[exp_name]["verdicts"], results[exp_name]["first_pass_step"])]
            for _ in range(2):
                r, _ = run_variant(ex, tasks, exp_name, steps=stp, record_samples=False)
                runs.append((r["verdicts"], r["first_pass_step"]))
            det[exp_name] = {"identical": all(x == runs[0] for x in runs), "runs": runs}

        report = {
            "scene": str(SCENE),
            "device": args.device,
            "resets_identical": resets_identical,
            "reset_digests": reset_digests,
            "rest_max_body_drift_1s_m": round(max_bdrift, 6),
            "expert_3x": det,
            "results": results,
        }
        (args.out / "battery_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"DONE liquid-pour: resets={resets_identical} det={ {k:v['identical'] for k,v in det.items()} }", flush=True)
    finally:
        ex.close()


if __name__ == "__main__":
    main()
