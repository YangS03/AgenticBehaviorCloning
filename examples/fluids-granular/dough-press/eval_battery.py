"""Expert + abuse-battery evaluation harness for examples/fluids-granular/dough-press."""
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
from ars.base.tasks.definition import load_task
from ars.world.scene.compiler import compile_scene

HERE = Path(__file__).resolve().parent
SCENE = HERE / "scene.json"
TASKS = {
    "controlled_indent": HERE / "task.json",
    "deep_press": HERE / "task_deep_press.json",
}
HZ = 60


def _interp_phases(phases, step_i: int) -> float:
    acc = 0
    for seconds, start, end in phases:
        n = round(seconds * HZ)
        if step_i < acc + n:
            return start + (end - start) * (step_i - acc + 1) / n
        acc += n
    return phases[-1][2]


def press_target(variant: str, step_i: int) -> float:
    if variant == "expert_controlled":
        return _interp_phases(((.25, 0., 0.), (.5, 0., -.015), (.25, -.015, -.015), (.4, -.015, .02), (.6, .02, .02)), step_i)
    if variant == "expert_deep":
        return _interp_phases(((.20, 0., 0.), (.5, 0., -.024), (.25, -.024, -.024), (.4, -.024, .02), (.65, .02, .02)), step_i)
    if variant == "idle":
        return 0.0
    if variant == "shallow_tap":
        return _interp_phases(((.25, 0., 0.), (.4, 0., -.006), (.25, -.006, -.006), (.4, -.006, .02), (.7, .02, .02)), step_i)
    if variant == "hold_down_no_retract":
        return _interp_phases(((.25, 0., 0.), (.5, 0., -.015), (1.25, -.015, -.015)), step_i)
    if variant == "brief_retract_slam":
        # Retracts clear for only 0.15 s (< 0.4 s hold), then slams back down
        return _interp_phases(((.20, 0., 0.), (.45, 0., -.015), (.20, -.015, -.015), (.25, -.015, .02),
                               (.15, .02, .02), (.25, .02, -.018), (.50, -.018, -.018)), step_i)
    if variant == "over_crush":
        return _interp_phases(((.15, 0., 0.), (.45, 0., -.030), (.30, -.030, -.030), (.40, -.030, .02), (.70, .02, .02)), step_i)
    if variant == "rapid_hammer_abuse":
        t = step_i / HZ
        return -0.028 if (int(t / 0.10) % 2 == 0) else 0.02
    raise ValueError(variant)


def run_variant(ex, tasks: dict, variant: str, *, steps: int = 120, record_samples: bool = False):
    ex.reset()
    evals = {k: OnlineEvaluator(t.goal) for k, t in tasks.items()}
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

    nonfinite = 0
    max_pt = 0
    for i in range(steps):
        ex.robots.set_actuator_controls("rig", {"press": press_target(variant, i)})
        ex.step()
        if str(ex.model.device).startswith("cuda"):
            wp.synchronize_device(ex.model.device)
        snap = ex.snapshot()
        snap_e = dict(snap, worker_session_id="local")
        nonfinite += int(snap["run_health"]["nonfinite"])
        max_pt = max(max_pt, int(snap["run_health"]["particle_pass_through"]))
        for k, ev in evals.items():
            v = ev(snap_e)
            if v["success"] and first_pass[k] is None:
                first_pass[k] = int(snap["step"])
        if samples is not None and i % 2 == 1:
            samples.append(snap)

    q = ex.state_0.particle_q.numpy()
    v_arr = ex.state_0.particle_qd.numpy()
    vol_ratio = float(ex.solver.pbf.volume_ratios()["dough"])
    row = {
        "steps": steps,
        "volume_ratio": round(vol_ratio, 5),
        "lowest_z_m": round(float(q[:, 2].min()), 5),
        "speed_max_mps": round(float(np.linalg.norm(v_arr, axis=1).max()), 4),
        "pass_through": max_pt,
        "nonfinite": nonfinite,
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
    ex = compile_scene(cfg, device=args.device, use_cuda_graph=False, cache=args.cache)
    try:
        reset_digests = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            reset_digests.append(reset_digest(ex.snapshot()))
        resets_identical = len(set(reset_digests)) == 1

        ex.reset()
        q0 = ex.state_0.particle_q.numpy().copy()
        for _ in range(30):
            ex.step()
        rest_drift = float(np.linalg.norm(ex.state_0.particle_q.numpy() - q0, axis=1).max())

        variants = [
            "expert_controlled",
            "expert_deep",
            "idle",
            "shallow_tap",
            "hold_down_no_retract",
            "brief_retract_slam",
            "over_crush",
            "rapid_hammer_abuse",
        ]
        save_set = {"expert_controlled", "expert_deep", "hold_down_no_retract", "rapid_hammer_abuse"}
        results = {}
        for v in variants:
            t0 = perf_counter()
            row, cols = run_variant(ex, tasks, v, steps=120, record_samples=(v in save_set))
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = args.out / f"{v}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[v] = row
            print(f"[DP:{v:22s}] verdicts={row['verdicts']} first={row['first_pass_step']} "
                  f"vol={row['volume_ratio']} zmin={row['lowest_z_m']} pt={row['pass_through']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        det = {}
        for exp_name in ("expert_controlled", "expert_deep"):
            runs = [(results[exp_name]["verdicts"], results[exp_name]["first_pass_step"])]
            for _ in range(2):
                r, _ = run_variant(ex, tasks, exp_name, steps=120, record_samples=False)
                runs.append((r["verdicts"], r["first_pass_step"]))
            det[exp_name] = {"identical": all(x == runs[0] for x in runs), "runs": runs}

        report = {
            "scene": str(SCENE),
            "device": args.device,
            "resets_identical": resets_identical,
            "reset_digests": reset_digests,
            "rest_max_particle_drift_0.5s_m": round(rest_drift, 6),
            "expert_3x": det,
            "results": results,
        }
        (args.out / "battery_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"DONE dough-press: resets={resets_identical} det={ {k:v['identical'] for k,v in det.items()} }", flush=True)
    finally:
        ex.close()


if __name__ == "__main__":
    main()
