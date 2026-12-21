"""WP5 showcase performance-guard hook for examples/soft-goods/bedroom (towel, pillows, duvet)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
TABLE_TOP = 0.720
MATTRESS_TOP = 0.480
OPEN_GRIP = 0.037
CLOSE_GRIP = 0.002

PERF_CASES = ("towel", "pillows", "duvet")

PERF_SPECS = {
    "towel": {
        "renderer": "nyx_reference",
        "fallback_renderer": "nyx_fast",
        "sim_seconds": 3.0,
        "warmup_steps": 10,
        "render_frames": 6,
        "width": 640,
        "height": 400,
        "use_cuda_graph": False,
        "camera_id": "hero_view",
        "appearance": str(HERE / "appearance.json"),
        "options": {"spp": 64, "denoise": True},
        "per_step_timing": True,
    },
    "pillows": {
        "renderer": "nyx_reference",
        "fallback_renderer": "nyx_fast",
        "sim_seconds": 3.0,
        "warmup_steps": 10,
        "render_frames": 6,
        "width": 640,
        "height": 360,
        "use_cuda_graph": False,
        "camera_id": "wide_view",
        "appearance": str(HERE / "appearance.json"),
        "options": {"spp": 64, "denoise": True},
        "per_step_timing": True,
    },
    "duvet": {
        "renderer": "nyx_reference",
        "fallback_renderer": "nyx_fast",
        "sim_seconds": 3.0,
        "warmup_steps": 10,
        "render_frames": 6,
        "width": 640,
        "height": 360,
        "use_cuda_graph": False,
        "camera_id": "wide_view",
        "appearance": str(HERE / "appearance.json"),
        "options": {"spp": 64, "denoise": True},
        "per_step_timing": True,
    },
}

PERF_SPEC = PERF_SPECS["towel"]


def prepare(work_dir: Path, repo_root: Path, case: str = "towel") -> Path:
    """Return the committed self-contained hotel bedroom scene JSON for the requested case."""
    if case == "pillows":
        return HERE / "scene_pillows.json"
    if case == "duvet":
        return HERE / "scene_duvet.json"
    return HERE / "scene.json"


def _towel_grasp_z(execution) -> float:
    for name, start, end in execution.particle_spans:
        if name == "towel":
            with execution.read_state() as st:
                pts = st.particle_q.numpy()[int(start):int(end)]
            front = np.abs(pts[:, 1] - (-0.605)) < 0.025
            crest_z = float(np.percentile(pts[front, 2], 90)) if front.any() else TABLE_TOP + 0.015
            return max(TABLE_TOP + 0.012, crest_z - 0.002)
    return TABLE_TOP + 0.014


def _setup_towel(execution):
    """Build deterministic bimanual ALOHA towel-grasp & lift rollout matching run.py."""
    from ars.world.robots.tcp import TcpSolver, pose

    ik_l = TcpSolver(execution, "aloha", "left")
    ik_r = TcpSolver(execution, "aloha", "right")
    home_l = pose(execution, ik_l.description)
    home_r = pose(execution, ik_r.description)
    grip_l = ik_l.description["channels"]["gripper"]["actuators"][0]
    grip_r = ik_r.description["channels"]["gripper"]["actuators"][0]

    rot_l_home = Rotation.from_quat(home_l[3:])
    rot_r_home = Rotation.from_quat(home_r[3:])
    rot_l_grasp = Rotation.from_euler("y", 24.0, degrees=True) * rot_l_home
    rot_r_grasp = Rotation.from_euler("y", -24.0, degrees=True) * rot_r_home

    state = {"grasp_z": None, "segments": None}

    def _build_segments(grasp_z: float):
        p_home_l = np.array(home_l[:3], dtype=float)
        p_home_r = np.array(home_r[:3], dtype=float)
        p_pre_l = np.array([-0.045, -0.605, grasp_z + 0.085], dtype=float)
        p_pre_r = np.array([+0.145, -0.605, grasp_z + 0.085], dtype=float)
        p_grp_l = np.array([-0.045, -0.605, grasp_z], dtype=float)
        p_grp_r = np.array([+0.145, -0.605, grasp_z], dtype=float)
        p_lft_l = np.array([-0.045, -0.595, TABLE_TOP + 0.145], dtype=float)
        p_lft_r = np.array([+0.145, -0.595, TABLE_TOP + 0.145], dtype=float)
        p_arc_l = np.array([-0.045, -0.525, TABLE_TOP + 0.160], dtype=float)
        p_arc_r = np.array([+0.145, -0.525, TABLE_TOP + 0.160], dtype=float)
        raw = [
            ("move", 44, p_home_l, rot_l_home, p_pre_l, rot_l_grasp, p_home_r, rot_r_home, p_pre_r, rot_r_grasp, OPEN_GRIP),
            ("move", 32, p_pre_l, rot_l_grasp, p_grp_l, rot_l_grasp, p_pre_r, rot_r_grasp, p_grp_r, rot_r_grasp, OPEN_GRIP),
            ("hold", 24, p_grp_l, rot_l_grasp, p_grp_l, rot_l_grasp, p_grp_r, rot_r_grasp, p_grp_r, rot_r_grasp, CLOSE_GRIP),
            ("move", 48, p_grp_l, rot_l_grasp, p_lft_l, rot_l_grasp, p_grp_r, rot_r_grasp, p_lft_r, rot_r_grasp, CLOSE_GRIP),
            ("move", 42, p_lft_l, rot_l_grasp, p_arc_l, rot_l_grasp, p_lft_r, rot_r_grasp, p_arc_r, rot_r_grasp, CLOSE_GRIP),
        ]
        built = []
        cursor = 24
        for kind, steps, pl0, rl0, pl1, rl1, pr0, rr0, pr1, rr1, grip in raw:
            sl_l = Slerp([0.0, 1.0], Rotation.concatenate([rl0, rl1]))
            sl_r = Slerp([0.0, 1.0], Rotation.concatenate([rr0, rr1]))
            built.append((cursor, cursor + steps, kind, pl0, pl1, sl_l, pr0, pr1, sl_r, grip))
            cursor += steps
        return built

    def step_action(step_idx: int, dt: float) -> None:
        if step_idx < 24:
            if step_idx == 0:
                execution.robots.set_actuator_controls("aloha", {grip_l: OPEN_GRIP, grip_r: OPEN_GRIP})
            return
        if state["segments"] is None:
            state["grasp_z"] = _towel_grasp_z(execution)
            state["segments"] = _build_segments(state["grasp_z"])
        for start, end, kind, pl0, pl1, sl_l, pr0, pr1, sl_r, grip in state["segments"]:
            if start <= step_idx < end:
                if kind == "hold":
                    if step_idx == start:
                        execution.robots.set_actuator_controls("aloha", {grip_l: grip, grip_r: grip})
                    return
                if (step_idx - start) % 2 == 0:
                    n_ticks = max(1, (end - start) // 2)
                    t = min(1.0, ((step_idx - start) // 2 + 1) / n_ticks)
                    s = 0.5 - 0.5 * math.cos(math.pi * t)
                    pl = (pl0 + (pl1 - pl0) * s).tolist() + sl_l(s).as_quat().tolist()
                    pr = (pr0 + (pr1 - pr0) * s).tolist() + sl_r(s).as_quat().tolist()
                    controls = {}
                    controls.update(ik_l.solve(pl)["inputs"])
                    controls.update(ik_r.solve(pr)["inputs"])
                    controls[grip_l] = grip
                    controls[grip_r] = grip
                    execution.robots.set_actuator_controls("aloha", controls)
                return

    return step_action


def _setup_franka_waypoints(execution, waypoints: list[tuple[int, tuple[float, float, float], Rotation, float]]):
    """Generic deterministic Franka Panda smooth waypoint callback for pillows & duvet perf benchmarks."""
    from ars.world.robots.tcp import TcpSolver, descriptors, pose

    d = {x["instance"]: x for x in descriptors(execution)}["arm"]
    ik = TcpSolver(execution, "arm")
    grip = d["channels"]["gripper"]["actuators"][0]
    p0 = np.asarray(pose(execution, d)[:3], dtype=float)
    r0 = Rotation.from_quat(pose(execution, d)[3:])

    segs = []
    cur_step = 0
    cur_p = p0
    cur_r = r0
    for steps, tgt, rot, opening in waypoints:
        p1 = np.asarray(tgt, dtype=float)
        sl = Slerp([0.0, 1.0], Rotation.concatenate([cur_r, rot]))
        segs.append((cur_step, cur_step + steps, cur_p.copy(), p1, sl, float(opening)))
        cur_step += steps
        cur_p, cur_r = p1, rot

    def step_action(step_idx: int, dt: float) -> None:
        for s0, s1, pa, pb, sl, opening in segs:
            if s0 <= step_idx < s1:
                if (step_idx - s0) % 2 == 0:
                    s = 0.5 - 0.5 * math.cos(math.pi * (step_idx - s0 + 1) / max(1, s1 - s0))
                    p = (pa + (pb - pa) * s).tolist() + sl(s).as_quat().tolist()
                    ctrl = dict(ik.solve(p)["inputs"])
                    ctrl[grip] = opening
                    execution.robots.set_actuator_controls("arm", ctrl)
                return

    return step_action


def setup_actions(execution, case: str = "towel"):
    """Build deterministic rollout matching run.py / run_pillows.py / run_duvet.py."""
    if case == "towel":
        return _setup_towel(execution)

    from ars.world.robots.tcp import descriptors, pose
    d = {x["instance"]: x for x in descriptors(execution)}["arm"]
    r_home = Rotation.from_quat(pose(execution, d)[3:])

    if case == "pillows":
        # Dent-and-pat cotton re-fluff cycle on pillow_main
        return _setup_franka_waypoints(execution, [
            (24, (0.85, 1.72, MATTRESS_TOP + 0.24), r_home, 22.0),
            (32, (0.74, 1.72, MATTRESS_TOP + 0.032), r_home, 22.0),
            (28, (0.74, 1.72, MATTRESS_TOP + 0.20), r_home, 22.0),
            (26, (0.74, 1.72, MATTRESS_TOP + 0.050), r_home, 22.0),
            (26, (0.74, 1.72, MATTRESS_TOP + 0.20), r_home, 22.0),
            (44, (0.90, 1.70, MATTRESS_TOP + 0.24), r_home, 255.0),
        ])

    if case == "duvet":
        # Approach, pinch & lift folded duvet corner
        r_pinch = Rotation.from_euler("z", -49.0, degrees=True) * Rotation.from_euler("y", -12.0, degrees=True) * r_home
        return _setup_franka_waypoints(execution, [
            (40, (-0.56, 1.69, MATTRESS_TOP + 0.22), r_pinch, 255.0),
            (32, (-0.56, 1.69, MATTRESS_TOP + 0.032), r_pinch, 255.0),
            (68, (-0.56, 1.69, MATTRESS_TOP + 0.032), r_pinch, 0.0),
            (40, (-0.64, 1.76, MATTRESS_TOP + 0.16), r_pinch, 0.0),
        ])

    raise ValueError(f"Unknown bedroom perf case: {case!r}")
