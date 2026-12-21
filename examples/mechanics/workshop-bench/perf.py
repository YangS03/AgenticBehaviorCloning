"""WP5 showcase performance-guard hook for examples/mechanics/workshop-bench."""
from __future__ import annotations

from pathlib import Path

from build_assets import build_scene
from run import _dyno_targets, _interp_waypoints, _plan_xarm_waypoints, _press_target, _winch_target

PERF_SPEC = {
    "renderer": "ovrtx_fast",
    "fallback_renderer": "nyx_fast",
    "sim_seconds": 11.5,
    "warmup_steps": 20,
    "render_frames": 12,
    "width": 960,
    "height": 540,
    "use_cuda_graph": True,
    "options": {"spp": 1, "denoise": True},
    "camera_id": "main",
}

_STATE: dict = {}


def prepare(work_dir: Path, repo_root: Path) -> Path:
    """Materialize the procedural workshop-bench scene into ``work_dir`` and return ``scene.json``."""
    scene_dir = Path(work_dir) / "scene"
    built = build_scene(scene_dir, repo_root=Path(repo_root), width=PERF_SPEC["width"], height=PERF_SPEC["height"])
    _STATE["repo_root"] = Path(repo_root)
    _STATE["scene_dir"] = scene_dir
    return Path(built["scene"])


def setup_actions(execution) -> None:
    """Precompute deterministic xArm7 waypoints and DC motor gear ratio once before stepping."""
    import mujoco
    from ars.world.robots.actuators.dc_motor import rating as dc_rating

    repo_root = _STATE.get("repo_root", Path(__file__).resolve().parents[3])
    scene_dir = _STATE["scene_dir"]
    rig_mj = mujoco.MjModel.from_xml_path(str(scene_dir / "packs" / "bench_rigs" / "rig" / "model.xml"))
    _STATE["gear"] = float(dc_rating(rig_mj, rig_mj.actuator("dc").id)["gear"])
    _STATE["waypoints"] = _plan_xarm_waypoints(repo_root)


def step_action(execution, step_idx: int, dt: float) -> None:
    """Apply deterministic control targets for xArm7 and all mechanics bench rigs."""
    if "waypoints" not in _STATE:
        setup_actions(execution)
    t = step_idx * dt
    q_des, g_des = _interp_waypoints(_STATE["waypoints"], t)
    arm_ctrl = {f"act{i + 1}": float(q_des[i]) for i in range(7)}
    arm_ctrl["gripper"] = float(g_des)
    dc_cmd, pid_cmd = _dyno_targets(t, _STATE["gear"])
    execution.robots.set_actuator_controls("arm", arm_ctrl)
    execution.robots.set_actuator_controls(
        "rigs",
        {
            "press": _press_target(t),
            "dc": dc_cmd,
            "pid": pid_cmd,
            "winch": _winch_target(t),
        },
    )
