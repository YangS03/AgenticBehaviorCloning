"""WP5 showcase performance-guard hook for examples/cleaning/cafe-bar."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.740
GRIP_OPEN = 0.0
GRIP_SPONGE = 185.0

PERF_SPEC = {
    "renderer": "ovrtx_reference",
    "fallback_renderer": None,
    "sim_seconds": 4.0,
    "warmup_steps": 10,
    "render_frames": 6,
    "width": 640,
    "height": 400,
    "use_cuda_graph": False,
    "camera_id": "hero_view",
    "appearance": str(HERE / "appearance.json"),
    "options": {"spp": 64, "denoise": True},
    "per_step_timing": True,
}


def prepare(work_dir: Path, repo_root: Path) -> Path:
    """Return the committed self-contained cafe-bar scene.json."""
    return HERE / "scene.json"


def _body_index(execution, suffix: str) -> int:
    for i, label in enumerate(execution.model.body_label):
        if label.endswith(suffix):
            return i
    raise KeyError(suffix)


def setup_actions(execution):
    """Build deterministic Flexiv Rizon 4 + Robotiq 2F-85 sponge-grasp & force-regulated wiping rollout."""
    from ars.world.physics.probes.contact_forces import read_contact_forces
    from ars.world.robots.tcp import TcpSolver, pose

    ik = TcpSolver(execution, "arm", "default")
    home = pose(execution, ik.description)
    down = Rotation.from_quat(home[3:])
    down_q = down.as_quat()
    grip_act = ik.description["channels"]["gripper"]["actuators"][0]
    sponge_idx = _body_index(execution, "/pad")

    state = {
        "segments": None,
        "press_offset": -0.003,
    }

    def _build_segments(sp_pos: np.ndarray):
        # Deterministic grasp + force-regulated espresso-stain wiping matching run.py
        p_home = np.array(home[:3], dtype=float)
        p_above = np.array([sp_pos[0], sp_pos[1], TABLE_TOP + 0.14], dtype=float)
        p_grasp = np.array([sp_pos[0], sp_pos[1], TABLE_TOP + 0.032], dtype=float)
        p_lift = np.array([sp_pos[0], sp_pos[1], TABLE_TOP + 0.10], dtype=float)
        p_stain_hi = np.array([-0.085, -0.108, TABLE_TOP + 0.070], dtype=float)
        p_stain_lo = np.array([-0.085, -0.108, TABLE_TOP + 0.025], dtype=float)
        p_lane0_end = np.array([-0.085, +0.088, TABLE_TOP + 0.024], dtype=float)
        p_lane1_start = np.array([-0.071, +0.088, TABLE_TOP + 0.024], dtype=float)
        p_lane1_end = np.array([-0.071, -0.108, TABLE_TOP + 0.024], dtype=float)
        raw = [
            ("move", 28, p_home, p_above, GRIP_OPEN, False),
            ("move", 22, p_above, p_grasp, GRIP_OPEN, False),
            ("hold", 30, p_grasp, p_grasp, GRIP_SPONGE, False),
            ("move", 14, p_grasp, p_lift, GRIP_SPONGE, False),
            ("move", 20, p_lift, p_stain_hi, GRIP_SPONGE, False),
            ("move", 16, p_stain_hi, p_stain_lo, GRIP_SPONGE, False),
            ("move", 46, p_stain_lo, p_lane0_end, GRIP_SPONGE, True),
            ("move", 12, p_lane0_end, p_lane1_start, GRIP_SPONGE, True),
            ("move", 46, p_lane1_start, p_lane1_end, GRIP_SPONGE, True),
        ]
        built = []
        cursor = 20
        for kind, steps, p0, p1, grip, wipe in raw:
            built.append((cursor, cursor + steps, kind, p0, p1, grip, wipe))
            cursor += steps
        return built

    def step_action(step_idx: int, dt: float) -> None:
        if step_idx < 20:
            if step_idx == 0:
                execution.robots.set_actuator_controls("arm", {grip_act: GRIP_OPEN})
            return
        if state["segments"] is None:
            with execution.read_state() as st:
                sp_pos = st.body_q.numpy()[sponge_idx, :3].copy()
            state["segments"] = _build_segments(sp_pos)
        for start, end, kind, p0, p1, grip, wipe in state["segments"]:
            if start <= step_idx < end:
                if kind == "hold":
                    if step_idx == start:
                        execution.robots.set_actuator_controls("arm", {grip_act: grip})
                    return
                if (step_idx - start) % 2 == 0:
                    n_ticks = max(1, (end - start) // 2)
                    k = min(n_ticks, (step_idx - start) // 2 + 1)
                    u = (k / n_ticks) if wipe else (0.5 * (1.0 - math.cos(math.pi * k / n_ticks)))
                    p = p0 + (p1 - p0) * u
                    if wipe:
                        with execution.read_state() as st:
                            contacts = read_contact_forces(execution, st)["contacts"]
                        load = sum(
                            c["force_normal_N"]
                            for c in contacts
                            if any("cafe_table" in s["shape"] for s in c["shapes"])
                            and any("sponge" in s["shape"] or "pad" in s["shape"] for s in c["shapes"])
                        )
                        state["press_offset"] = float(
                            np.clip(state["press_offset"] + np.clip((load - 2.8) * 0.0005, -0.0012, 0.0012), -0.040, 0.018)
                        )
                        p = p.copy()
                        p[2] += state["press_offset"]
                    inputs = ik.solve([*p, *down_q])["inputs"]
                    execution.robots.set_actuator_controls("arm", {**inputs, grip_act: grip})
                return

    return step_action
