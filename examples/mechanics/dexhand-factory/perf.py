"""WP5 showcase performance-guard hook for examples/mechanics/dexhand-factory."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ars.world.robots.ik.multi_tip import solve_multi_tip

HERE = Path(__file__).resolve().parent

PERF_SPEC = {
    "renderer": "nyx_fast",
    "fallback_renderer": "nyx_fast",
    "sim_seconds": 5.5,
    "warmup_steps": 20,
    "render_frames": 12,
    "width": 960,
    "height": 540,
    "use_cuda_graph": True,
    "options": {"spp": 1, "denoise": True},
    "camera_id": "main",
}

_STATE: dict = {}


def _load_local(mod_name: str, filename: str):
    """Load a sibling module under a unique name so ``sys.modules['run']`` is never polluted."""
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    here_s = str(HERE)
    added = here_s not in sys.path
    if added:
        sys.path.insert(0, here_s)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, HERE / filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if added and here_s in sys.path:
            sys.path.remove(here_s)


def prepare(work_dir: Path, repo_root: Path) -> Path:
    """Materialize the dexhand-factory scene into ``work_dir`` and return ``scene.json``."""
    build_assets = _load_local("_dexhand_factory_build_assets", "build_assets.py")
    scene_dir = Path(work_dir) / "scene"
    built = build_assets.build_scene(
        scene_dir, repo_root=Path(repo_root), width=PERF_SPEC["width"], height=PERF_SPEC["height"],
    )
    _STATE["repo_root"] = Path(repo_root)
    _STATE["scene_dir"] = scene_dir
    _STATE.pop("schedule", None)
    return Path(built["scene"])


def setup_actions(execution) -> None:
    """Precompute deterministic Station 1 & Station 2 schedules once before stepping."""
    build_assets = _load_local("_dexhand_factory_build_assets", "build_assets.py")
    factory_run = _load_local("_dexhand_factory_run", "run.py")
    repo_root = _STATE.get("repo_root", Path(__file__).resolve().parents[3])
    s1_plans, _ = factory_run.plan_station1(execution, repo_root=repo_root)
    s1_durations = [25, 45, 50, 65, 40, 65, 70, 55, 35, 50]
    sched: dict[str, list[dict[str, float]]] = {k: [] for k in s1_plans}
    for inst, sols in s1_plans.items():
        execution.robots.set_joint_positions(inst, sols[0][2])
        cur_c = dict(sols[0][1])
        for _ in range(30):
            sched[inst].append(dict(cur_c))
        for ph_i, n_st in enumerate(s1_durations):
            tgt_c = sols[ph_i][1]
            for k in range(1, n_st + 1):
                s = factory_run._smoothstep(k / n_st)
                sched[inst].append({nm: cur_c[nm] + (tgt_c[nm] - cur_c[nm]) * s for nm in tgt_c})
            cur_c = dict(tgt_c)

    # Open-loop Station 2 schedule on nominal poses: hold and lift the bottle, one gait cycle, cap off
    station2 = _load_local("_dexhand_factory_station2", "station2.py")
    sched.update(station2.plan_perf_schedule(execution, repo_root=repo_root))
    _STATE["schedule"] = sched


def step_action(execution, step_idx: int, dt: float) -> None:
    """Apply deterministic control targets for Stations 1 & 2."""
    if "schedule" not in _STATE:
        setup_actions(execution)
    for inst, seq in _STATE["schedule"].items():
        ctrl = seq[min(step_idx, len(seq) - 1)]
        execution.robots.set_actuator_controls(inst, ctrl)
