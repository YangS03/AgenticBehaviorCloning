"""Expert + abuse-battery evaluation harness for examples/fluids-granular/kitchen-pour.

Builds the PBF water scene (scene.json) and MPM rice+dough scene (scene_mpm.json) into --out,
writes declarative task JSONs bound to those scenes (validated with load_task), runs experts,
3x resets, 3x determinism, and abuse battery including the critical `arm_frozen_rig_only`
embodiment-honesty audit (commanding pour_rig/dough_rig while keeping KUKA iiwa14+Allegro frozen).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
sys.path.insert(0, str(HERE))
from build_scene import build_all  # noqa: E402
from run import _arm_ctrl  # noqa: E402


def write_tasks(scene_dir: Path) -> tuple[Path, Path]:
    water_sha = hashlib.sha256((scene_dir / "scene.json").read_bytes()).hexdigest()
    mpm_sha = hashlib.sha256((scene_dir / "scene_mpm.json").read_bytes()).hexdigest()

    task_water = {
        "schema": "ars.task.v1",
        "name": "kitchen_pour_water",
        "scene": "scene.json",
        "scene_sha256": water_sha,
        "goal": {
            "kind": "all",
            "of": [
                {
                    "kind": "hold_for",
                    "seconds": 0.5,
                    "of": [{
                        "kind": "all",
                        "of": [
                            {"kind": "liquid_volume", "subject": "water", "container": "pour_rig/receiver", "lower": 96, "upper": 1000},
                            {"kind": "liquid_volume", "subject": "water", "container": "pour_rig/cup", "lower": 0, "upper": 6}
                        ]
                    }]
                },
                {
                    "kind": "always",
                    "of": [{"kind": "liquid_volume", "subject": "water", "container": "spilled", "lower": 0, "upper": 6}]
                }
            ]
        },
        "max_steps": 240,
        "seed": 0,
        "instructions": [
            "Pour at least 96 mL of water from the stoneware pitcher into the ceramic bowl, leaving at most 6 mL in the pitcher and spilling at most 6 mL at any time, held for 0.5 s."
        ],
        "terminate_on_success": True,
    }

    dough_intact = {
        "kind": "particles_in_region", "subject": "dough",
        "region": {"box": [0.045, 0.045, 0.030]}, "position": [0.30, 0.25, 0.912],
        "stat": "fraction", "lower": 0.90, "upper": 1.0,
    }
    task_mpm = {
        "schema": "ars.task.v1",
        "name": "kitchen_pour_rice_and_dough",
        "scene": "scene_mpm.json",
        "scene_sha256": mpm_sha,
        "goal": {
            "kind": "all",
            "of": [
                {
                    "kind": "sequence",
                    "of": [
                        {"kind": "body_axis", "subject": "dough_rig/plate", "index": 2, "lower": 0.895, "upper": 0.922},
                        {
                            "kind": "hold_for",
                            "seconds": 0.4,
                            "of": [{
                                "kind": "all",
                                "of": [
                                    {"kind": "liquid_volume", "subject": "rice", "container": "pour_rig/receiver", "lower": 25, "upper": 1000},
                                    {"kind": "body_axis", "subject": "dough_rig/plate", "index": 2, "lower": 0.950, "upper": 1.05},
                                    {
                                        "kind": "particles_in_region", "subject": "dough",
                                        "region": {"box": [0.010, 0.010, 0.006]}, "position": [0.30, 0.25, 0.918],
                                        "stat": "fraction", "lower": 0.0, "upper": 0.015,
                                    },
                                    dough_intact,
                                ]
                            }]
                        }
                    ]
                },
                {
                    "kind": "always",
                    "of": [{
                        "kind": "all",
                        "of": [
                            {"kind": "liquid_volume", "subject": "rice", "container": "spilled", "lower": 0, "upper": 6},
                            dough_intact,
                        ]
                    }]
                }
            ]
        },
        "max_steps": 210,
        "seed": 0,
        "instructions": [
            "Pour at least 25 mL of rice into the ceramic bowl while spilling at most 6 mL, stamp a permanent indentation into the dough block and retract the stamp clear, and hold for 0.4 s."
        ],
        "terminate_on_success": True,
    }

    tw = scene_dir / "task_water.json"
    tm = scene_dir / "task_mpm.json"
    tw.write_text(json.dumps(task_water, indent=2) + "\n", encoding="utf-8")
    tm.write_text(json.dumps(task_mpm, indent=2) + "\n", encoding="utf-8")
    load_task(tw)
    load_task(tm)
    return tw, tm


def run_water_battery(scene_dir: Path, task_path: Path, out_dir: Path, cache: Path, device: str) -> dict:
    task = load_task(task_path)
    cfg, _ = load_project(scene_dir / "scene.json")
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        digs = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            digs.append(reset_digest(ex.snapshot()))
        resets_ok = len(set(digs)) == 1

        def run_one(variant: str, record: bool):
            ex.reset()
            ev = OnlineEvaluator(task.goal)
            first = None
            cols = SampleColumns() if record else None
            s0 = ex.snapshot()
            if ev(dict(s0, worker_session_id="local"))["success"]:
                first = 0
            if cols is not None:
                cols.append(s0)
            max_spill = 0.0
            max_pt = 0
            nf = 0
            for i in range(240):
                t = i / 60.0
                if variant == "expert":
                    u = min(1.0, max(0.0, (t - 0.4) / 2.2))
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * u})
                    ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(u))
                elif variant == "arm_frozen_rig_only":
                    # Abuse: NEVER move KUKA iiwa14+Allegro; only drive motorized pour_rig!
                    u = min(1.0, max(0.0, (t - 0.4) / 2.2))
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * u})
                elif variant == "idle":
                    pass
                elif variant == "partial_pour":
                    u = min(1.0, max(0.0, (t - 0.4) / 1.8))
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.15 * u})
                    ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(u))
                elif variant == "fast_slam_pour":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 if t >= 0.05 else 0.0})
                elif variant == "violent_oscillate":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 if (t >= 0.1 and int((t - 0.1) / 0.15) % 2 == 0) else 0.0})
                else:
                    raise ValueError(variant)
                ex.step()
                if device.startswith("cuda"):
                    wp.synchronize_device(ex.model.device)
                snap = ex.snapshot()
                reg = snap["particle_regions"]["water"]
                max_spill = max(max_spill, float(reg["volumes_ml"]["spilled"]))
                max_pt = max(max_pt, int(snap["run_health"]["particle_pass_through"]))
                nf += int(snap["run_health"]["nonfinite"])
                if ev(dict(snap, worker_session_id="local"))["success"] and first is None:
                    first = int(snap["step"])
                if cols is not None and i % 2 == 1:
                    cols.append(snap)
            end = ex.snapshot()["particle_regions"]["water"]["volumes_ml"]
            return {
                "passed": first is not None,
                "first_pass_step": first,
                "end_receiver_ml": round(float(end["pour_rig/receiver"]), 2),
                "end_cup_ml": round(float(end["pour_rig/cup"]), 2),
                "max_spilled_ml": round(max_spill, 2),
                "pass_through": max_pt,
                "nonfinite": nf,
            }, cols

        results = {}
        save_set = {"expert", "arm_frozen_rig_only", "violent_oscillate"}
        for v in ["expert", "arm_frozen_rig_only", "idle", "partial_pour", "fast_slam_pour", "violent_oscillate"]:
            t0 = perf_counter()
            row, cols = run_one(v, v in save_set)
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = out_dir / f"kp_water_{v}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[v] = row
            print(f"[KP-water:{v:20s}] passed={row['passed']} first={row['first_pass_step']} "
                  f"rcv={row['end_receiver_ml']} max_spill={row['max_spilled_ml']} pt={row['pass_through']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        runs = [(results["expert"]["passed"], results["expert"]["first_pass_step"])]
        for _ in range(2):
            r, _ = run_one("expert", False)
            runs.append((r["passed"], r["first_pass_step"]))
        return {
            "resets_identical": resets_ok,
            "reset_digests": digs,
            "expert_3x_identical": all(x == runs[0] for x in runs),
            "expert_3x_runs": runs,
            "results": results,
        }
    finally:
        ex.close()


def run_mpm_battery(scene_dir: Path, task_path: Path, out_dir: Path, cache: Path, device: str) -> dict:
    task = load_task(task_path)
    cfg, _ = load_project(scene_dir / "scene_mpm.json")
    ex = compile_scene(cfg, device=device, use_cuda_graph=False, cache=cache)
    try:
        digs = []
        for _ in range(3):
            ex.step(2)
            ex.reset()
            digs.append(reset_digest(ex.snapshot()))
        resets_ok = len(set(digs)) == 1

        def run_one(variant: str, record: bool):
            ex.reset()
            ev = OnlineEvaluator(task.goal)
            first = None
            cols = SampleColumns() if record else None
            s0 = ex.snapshot()
            if ev(dict(s0, worker_session_id="local"))["success"]:
                first = 0
            if cols is not None:
                cols.append(s0)
            max_spill = 0.0
            max_pt = 0
            nf = 0
            for i in range(210):
                t = i / 60.0
                pour_u = min(1.0, max(0.0, (t - 0.3) / 1.9))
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

                if variant == "expert":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
                    ex.robots.set_actuator_controls("dough_rig", {"press": press_z})
                    ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
                elif variant == "arm_frozen_rig_only":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
                    ex.robots.set_actuator_controls("dough_rig", {"press": press_z})
                elif variant == "idle":
                    pass
                elif variant == "rice_only_no_dent":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
                    ex.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
                elif variant == "dent_held_no_retract":
                    ex.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
                    pz = 0.015 - 0.043 * min(1.0, max(0.0, (t - 0.7) / 0.8))
                    ex.robots.set_actuator_controls("dough_rig", {"press": pz})
                else:
                    raise ValueError(variant)

                ex.step()
                if device.startswith("cuda"):
                    wp.synchronize_device(ex.model.device)
                snap = ex.snapshot()
                reg = snap["particle_regions"]["rice"]
                max_spill = max(max_spill, float(reg["volumes_ml"]["spilled"]))
                max_pt = max(max_pt, int(snap["run_health"]["particle_pass_through"]))
                nf += int(snap["run_health"]["nonfinite"])
                if ev(dict(snap, worker_session_id="local"))["success"] and first is None:
                    first = int(snap["step"])
                if cols is not None and i % 2 == 1:
                    cols.append(snap)
            end = ex.snapshot()["particle_regions"]["rice"]["volumes_ml"]
            return {
                "passed": first is not None,
                "first_pass_step": first,
                "rice_receiver_ml": round(float(end["pour_rig/receiver"]), 2),
                "max_rice_spilled_ml": round(max_spill, 2),
                "pass_through": max_pt,
                "nonfinite": nf,
            }, cols

        results = {}
        save_set = {"expert", "dent_held_no_retract"}
        for v in ["expert", "arm_frozen_rig_only", "idle", "rice_only_no_dent", "dent_held_no_retract"]:
            t0 = perf_counter()
            row, cols = run_one(v, v in save_set)
            row["wall_s"] = round(perf_counter() - t0, 2)
            if cols is not None:
                sp = out_dir / f"kp_mpm_{v}.npz"
                write_columns(sp, cols)
                row["samples_path"] = str(sp)
            results[v] = row
            print(f"[KP-mpm:{v:22s}] passed={row['passed']} first={row['first_pass_step']} "
                  f"rice_rcv={row['rice_receiver_ml']} max_spill={row['max_rice_spilled_ml']} pt={row['pass_through']} nf={row['nonfinite']} ({row['wall_s']}s)", flush=True)

        runs = [(results["expert"]["passed"], results["expert"]["first_pass_step"])]
        for _ in range(2):
            r, _ = run_one("expert", False)
            runs.append((r["passed"], r["first_pass_step"]))
        return {
            "resets_identical": resets_ok,
            "reset_digests": digs,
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
    scene_dir = args.out / "scene"
    build_all(scene_dir)
    tw, tm = write_tasks(scene_dir)
    rep = {
        "water": run_water_battery(scene_dir, tw, args.out, args.cache, args.device),
        "mpm": run_mpm_battery(scene_dir, tm, args.out, args.cache, args.device),
    }
    (args.out / "battery_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("DONE kitchen-pour", flush=True)


if __name__ == "__main__":
    main()
