"""Stability, determinism, Goal-expressibility, and effect-abuse audit for passive & emitter fixtures:
mpm-emitter, jet-on-dough, free-heap, thermal-material, thermal-pan, boiling, gas-lid.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from ars.app.evaluation.online import OnlineEvaluator
from ars.app.evaluation.recorded_trial import reset_digest
from ars.base.contracts.scene.config import SceneConfig
from ars.base.project.loading import load_project
from ars.base.records.samples import SampleColumns, write_columns
from ars.base.tasks.definition import Goal
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parent


def check_resets(ex, n=3):
    digests = []
    for _ in range(n):
        ex.step(2)
        ex.reset()
        digests.append(reset_digest(ex.snapshot()))
    return len(set(digests)) == 1, digests


def audit_mpm_emitter(device: str, cache: Path, out: Path) -> dict:
    cfg, _ = load_project(ROOT / "mpm-emitter/scene.json")
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        same, digs = check_resets(ex)
        # Idle test: do NOT touch rig/handle valve; verify whether passive emitter auto-passes dose goal
        g_dose = Goal.parse({"kind": "liquid_volume", "subject": "rice", "container": "@target", "lower": 12.0, "upper": 20.0})
        g_dose.bind(cfg)
        ev = OnlineEvaluator(g_dose)
        ex.reset()
        s0 = ex.snapshot()
        ev(dict(s0, worker_session_id="local"))
        first_idle = None
        nonfinite = 0
        samples = SampleColumns()
        samples.append(s0)
        for i in range(60):  # 1.0 s doing NOTHING
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            sn = ex.snapshot()
            nonfinite += int(sn["run_health"]["nonfinite"])
            v = ev(dict(sn, worker_session_id="local"))
            if v["success"] and first_idle is None:
                first_idle = int(sn["step"])
            if i % 2 == 1:
                samples.append(sn)
        write_columns(out / "mpm_emitter_idle.npz", samples)
        em = ex.snapshot()["particle_regions"]["rice"]["emitter"]
        return {
            "resets_identical": same,
            "idle_auto_pass": first_idle is not None,
            "idle_first_pass_step": first_idle,
            "idle_1s_emitted_ml": round(float(em["emitted_ml"]), 3),
            "idle_1s_target_ml": round(float(em["target_ml"]), 3),
            "nonfinite": nonfinite,
            "finding": "Scene rig has a valve hinge/handle actuator, but emitter omits joints:['rig/valve'], so doing nothing passively emits all 16 mL and passes dose goals.",
        }
    finally:
        ex.close()


def audit_jet_on_dough(device: str, cache: Path, out: Path) -> dict:
    cfg, _ = load_project(ROOT / "jet-on-dough/scene.json")
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        same, digs = check_resets(ex)
        g_div = Goal.parse({"kind": "liquid_volume", "subject": "water", "container": "@target", "lower": 0.2, "upper": 10.0})
        g_div.bind(cfg)
        ev = OnlineEvaluator(g_div)
        ex.reset()
        s0 = ex.snapshot()
        ev(dict(s0, worker_session_id="local"))
        first_idle = None
        nonfinite = 0
        samples = SampleColumns()
        samples.append(s0)
        for i in range(30):
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            sn = ex.snapshot()
            nonfinite += int(sn["run_health"]["nonfinite"])
            v = ev(dict(sn, worker_session_id="local"))
            if v["success"] and first_idle is None:
                first_idle = int(sn["step"])
            samples.append(sn)
        write_columns(out / "jet_on_dough_idle.npz", samples)
        div_ml = float(ex.snapshot()["particle_regions"]["water"]["emitter"]["target_ml"])
        q = ex.state_0.particle_q.numpy()
        return {
            "resets_identical": same,
            "robots": [],
            "idle_auto_pass": first_idle is not None,
            "idle_first_pass_step": first_idle,
            "diverted_target_ml": round(div_ml, 3),
            "all_finite": bool(np.isfinite(q).all()),
            "nonfinite": nonfinite,
            "finding": "Passive PBF-MPM jet fixture (robots=[]): stable and deterministic, but doing nothing auto-passes @target Goal; needs actuated nozzle/target for agent evaluation.",
        }
    finally:
        ex.close()


def audit_free_heap(device: str, cache: Path) -> dict:
    cfg, _ = load_project(ROOT / "free-heap/scene.json")
    # Check particle_set_axis binding bug on MPM particles
    psa_err = None
    try:
        Goal.parse({"kind": "particle_set_axis", "subject": "sample", "index": 2, "stat": "max", "lower": 0.01, "upper": 0.10}).bind(cfg)
    except Exception as e:
        psa_err = f"{type(e).__name__}: {e}"
    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        same, digs = check_resets(ex)
        ex.reset()
        nonfinite = 0
        for _ in range(90):
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            nonfinite += int(ex.snapshot()["run_health"]["nonfinite"])
        q = ex.state_0.particle_q.numpy()
        active = (ex.model.particle_flags.numpy() & 1) != 0
        apex = float(q[active, 2].max()) if active.any() else 0.0
        below = int((q[active, 2] < -0.0025).sum()) if active.any() else 0
        return {
            "resets_identical": same,
            "robots": [],
            "active_after_1.5s": int(active.sum()),
            "heap_apex_m": round(apex, 4),
            "below_floor": below,
            "nonfinite": nonfinite,
            "particle_set_axis_bind_error": psa_err,
        }
    finally:
        ex.close()


def audit_thermal_material(device: str, cache: Path, out: Path) -> dict:
    cfg, _ = load_project(ROOT / "thermal-material/scene.json")
    psa_err = None
    try:
        Goal.parse({"kind": "particle_set_axis", "subject": "cube", "index": 2, "stat": "max", "lower": 0.01, "upper": 0.05}).bind(cfg)
    except Exception as e:
        psa_err = f"{type(e).__name__}: {e}"
    g_melt = Goal.parse({"kind": "particles_in_region", "subject": "cube", "stat": "fraction",
                         "region": {"box": [0.04, 0.04, 0.10]}, "lower": 0.0, "upper": 0.6})
    g_melt.bind(cfg)

    ex = compile_scene(cfg, device=device, use_cuda_graph=device.startswith("cuda"), cache=cache)
    try:
        same, digs = check_resets(ex)
        # 1. Idle (default 293.15 K)
        ex.reset()
        ev_idle = OnlineEvaluator(g_melt)
        ev_idle(dict(ex.snapshot(), worker_session_id="local"))
        idle_pass = False
        for _ in range(40):
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            if ev_idle(dict(ex.snapshot(), worker_session_id="local"))["success"]:
                idle_pass = True
        h_idle = float(ex.state_0.particle_q.numpy()[:, 2].max())

        # 2. Extreme temperature stress (500 K) -> verify no NaN / explosion / floor penetration
        ex.reset()
        ex.state_0.particle_temperature.fill_(500.0)
        samples = SampleColumns()
        samples.append(ex.snapshot())
        nonfinite = 0
        max_spd = 0.0
        min_z = 1.0
        for i in range(45):
            ex.step()
            if device.startswith("cuda"):
                wp.synchronize_device(ex.model.device)
            sn = ex.snapshot()
            nonfinite += int(sn["run_health"]["nonfinite"])
            q = ex.state_0.particle_q.numpy()
            v = ex.state_0.particle_qd.numpy()
            max_spd = max(max_spd, float(np.linalg.norm(v, axis=1).max()))
            min_z = min(min_z, float(q[:, 2].min()))
            if i % 2 == 1:
                samples.append(sn)
        write_columns(out / "thermal_material_500k.npz", samples)
        h_hot = float(ex.state_0.particle_q.numpy()[:, 2].max())
        return {
            "resets_identical": same,
            "robots": [],
            "idle_293K_pass_melt": idle_pass,
            "idle_293K_max_z_m": round(h_idle, 4),
            "stress_500K_max_z_m": round(h_hot, 4),
            "stress_500K_min_z_m": round(min_z, 5),
            "stress_500K_max_speed_mps": round(max_spd, 4),
            "stress_500K_nonfinite": nonfinite,
            "particle_set_axis_bind_error": psa_err,
            "finding": "No robot or thermal field in scene; temperature only changes via Python state mutation. Also particle_set_axis fails Goal.bind on MPM particles.",
        }
    finally:
        ex.close()


def audit_thermal_pan(cache: Path) -> dict:
    cfg, _ = load_project(ROOT / "thermal-pan/scene.json")
    ex = compile_scene(cfg, device="cpu", use_cuda_graph=False, cache=cache)
    try:
        same, digs = check_resets(ex)
        g_blk = Goal.parse({"kind": "temperature", "subject": "block", "lower": 320.0, "upper": 360.0})
        g_smp = Goal.parse({"kind": "temperature", "subject": "sample", "lower": 320.0, "upper": 360.0})
        g_blk.bind(cfg); g_smp.bind(cfg)
        ex.reset()
        ev_b, ev_s = OnlineEvaluator(g_blk), OnlineEvaluator(g_smp)
        s0 = dict(ex.snapshot(), worker_session_id="local")
        ev_b(s0); ev_s(s0)
        fb = fs = None
        nf = 0
        for _ in range(90):
            ex.step()
            sn = ex.snapshot()
            nf += int(sn["run_health"]["nonfinite"])
            sne = dict(sn, worker_session_id="local")
            if ev_b(sne)["success"] and fb is None: fb = int(sn["step"])
            if ev_s(sne)["success"] and fs is None: fs = int(sn["step"])
        end = ex.snapshot()
        e = end["thermal_energy_j"]
        return {
            "resets_identical": same,
            "robots": [],
            "idle_block_pass_step": fb,
            "idle_sample_pass_step": fs,
            "end_temp_block_k": round(float(end["temperature_k"]["block"]), 2),
            "end_temp_sample_k": round(float(end["temperature_k"]["sample"]), 2),
            "energy_balance_err_j": float(abs((e["heater"] - e["ambient_loss"]) - e["stored_change"])),
            "nonfinite": nf,
            "finding": "Thermostat pan fixed at 350 K touching block/sample from reset (robots=[]), so doing nothing passes temperature Goals at step 21.",
        }
    finally:
        ex.close()


def audit_boiling(cache: Path, out: Path) -> dict:
    raw = json.loads((ROOT / "boiling/scene.json").read_text())
    cfg = SceneConfig.from_dict(raw)
    g_evap = Goal.parse({"kind": "liquid_volume", "subject": "water", "container": "@evaporated", "lower": 0.5, "upper": 6.0})
    g_evap.bind(cfg)
    ex = compile_scene(cfg, device="cpu", use_cuda_graph=False, cache=cache)
    try:
        same, digs = check_resets(ex)
        # 1. Idle at 20 C
        ex.reset()
        ev = OnlineEvaluator(g_evap)
        ev(dict(ex.snapshot(), worker_session_id="local"))
        idle_pass = False
        for _ in range(120):
            ex.step()
            if ev(dict(ex.snapshot(), worker_session_id="local"))["success"]:
                idle_pass = True
        idle_evap = float(ex.snapshot()["particle_regions"]["water"]["volumes_ml"]["@evaporated"])

        # 2. Dry-out stress abuse: force 100 C and run 2.5 s (> 2.0 s needed to boil all 6 mL dry!)
        ex.reset()
        ex.solver.lifecycle.extensions["water"].temperature_c.fill_(100.0)
        nf = 0
        for _ in range(150):
            ex.step()
            nf += int(ex.snapshot()["run_health"]["nonfinite"])
        sn = ex.snapshot()
        ledger = ex.solver.lifecycle
        rem_sum = int(ledger.rem_q.numpy().sum())
        evap_sum = int(ledger.evaporated_q.numpy()[0])
        init_sum = int(ledger.init_vol_q_host.sum())
        active_end = int(sn["particle_regions"]["water"]["active"])
        return {
            "resets_identical": same,
            "robots": [],
            "evaporated_goal_binds": True,
            "idle_2s_evap_ml": round(idle_evap, 6),
            "idle_pass": idle_pass,
            "dryout_2.5s_evap_ml": round(evap_sum * 1e-6, 4),
            "dryout_active_left": active_end,
            "dryout_ledger_err_nl": rem_sum + evap_sum - init_sum,
            "dryout_nonfinite": nf,
            "finding": "No robot or thermal burner in scene; water stays at 20 C forever unless temperature_c is mutated in Python. Full dry-out (6 mL -> 0 active) conserves ledger to 0 nL with 0 NaN.",
        }
    finally:
        ex.close()


def audit_gas_lid(cache: Path) -> dict:
    cfg, _ = load_project(ROOT / "gas-lid/scene.json")
    ex = compile_scene(cfg, device="cpu", use_cuda_graph=False, cache=cache)
    try:
        same, digs = check_resets(ex)
        ex.reset()
        s0 = ex.snapshot()
        nf = 0
        for _ in range(100):  # 2.5 s (> lifetime 2.0 s -> exercises expiration too)
            ex.step()
            nf += int(ex.snapshot()["run_health"]["nonfinite"])
        sn = ex.snapshot()
        drift = float(np.linalg.norm(np.asarray(sn["body_q"][0][:3]) - np.asarray(s0["body_q"][0][:3])))
        return {
            "resets_identical": same,
            "robots": [],
            "gas_snapshot_2.5s": sn.get("gas"),
            "lid_reaction_drift_m": drift,
            "nonfinite": nf,
            "declarative_goal_kind_exists": False,
            "finding": "No declarative Goal kind exists for gas plume metrics (max_z_m, emitted, live, expired); requires python sidecar. Also robots=[] passive fixture.",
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

    rep = {}
    for name, fn in [
        ("thermal_pan", lambda: audit_thermal_pan(args.cache)),
        ("boiling", lambda: audit_boiling(args.cache, args.out)),
        ("gas_lid", lambda: audit_gas_lid(args.cache)),
        ("mpm_emitter", lambda: audit_mpm_emitter(args.device, args.cache, args.out)),
        ("jet_on_dough", lambda: audit_jet_on_dough(args.device, args.cache, args.out)),
        ("free_heap", lambda: audit_free_heap(args.device, args.cache)),
        ("thermal_material", lambda: audit_thermal_material(args.device, args.cache, args.out)),
    ]:
        t0 = perf_counter()
        print(f"=== Auditing {name} ===", flush=True)
        rep[name] = fn()
        rep[name]["wall_s"] = round(perf_counter() - t0, 2)
        print(json.dumps(rep[name]), flush=True)

    (args.out / "fixtures_audit.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("DONE passive fixtures audit", flush=True)


if __name__ == "__main__":
    main()
