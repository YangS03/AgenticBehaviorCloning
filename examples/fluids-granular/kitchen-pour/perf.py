"""WP5 showcase performance-guard hook for examples/fluids-granular/kitchen-pour (water PBF + rice/dough MPM)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent

PERF_CASES = ("water", "mpm")

PERF_SPECS = {
    "water": {
        "renderer": "nyx_reference",
        "fallback_renderer": "nyx_fast",
        "sim_seconds": 4.0,
        "warmup_steps": 10,
        "render_frames": 6,
        "width": 640,
        "height": 400,
        "use_cuda_graph": True,
        "camera_id": "hero",
        "options": {"spp": 32, "denoise": True},
        "per_step_timing": True,
    },
    "mpm": {
        "renderer": "nyx_reference",
        "fallback_renderer": "nyx_fast",
        "sim_seconds": 3.5,
        "warmup_steps": 10,
        "render_frames": 6,
        "width": 640,
        "height": 400,
        "use_cuda_graph": False,
        "camera_id": "closeup",
        "options": {"spp": 32, "denoise": True},
        "per_step_timing": True,
    },
}

PERF_SPEC = PERF_SPECS["water"]


def _load_local(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _arm_ctrl(progress: float) -> dict[str, float]:
    """Smooth deterministic KUKA iiwa 14 + Allegro Right trajectory matching run.py."""
    u = min(1.0, max(0.0, progress))
    s = u * u * (3.0 - 2.0 * u)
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


def prepare(work_dir: Path, repo_root: Path, case: str = "water") -> Path:
    """Build the kitchen-pour scenes into work_dir using committed CC0 textures and return the requested scene."""
    mod = _load_local("kitchen_pour_build_scene", "build_scene.py")
    work_dir = Path(work_dir).resolve()
    built = mod.build_all(work_dir, robot_cache=work_dir / "robot_cache")
    if case == "mpm":
        return Path(built["scene_mpm"])
    return Path(built["scene_water"])


def setup_actions(execution, case: str = "water"):
    """Return deterministic pour / press action callback for the requested kitchen-pour case."""
    if case == "mpm":
        def step_mpm(step_idx: int, dt: float) -> None:
            t = step_idx * dt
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
            execution.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
            execution.robots.set_actuator_controls("dough_rig", {"press": press_z})
            execution.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
        return step_mpm

    def step_water(step_idx: int, dt: float) -> None:
        t = step_idx * dt
        pour_u = min(1.0, max(0.0, (t - 0.4) / 2.2))
        execution.robots.set_actuator_controls("pour_rig", {"tilt": 1.88 * pour_u})
        execution.robots.set_actuator_controls("arm_hand", _arm_ctrl(pour_u))
    return step_water
