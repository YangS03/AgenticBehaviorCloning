"""Run and render the three adhered-film example scenes with real Franka Panda robot peeling and Nyx rendering."""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
from scipy.spatial.transform import Rotation

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.render.appearance import compose_appearance, validate_appearance
from ars.base.project.loading import load_project
from ars.base.records.artifacts import RunContext
from ars.base.tasks.definition import Goal
from ars.base.tasks.goals import GoalEvaluator
from ars.world.render.cameras import look_at_matrix
from ars.world.render.contract import pinhole_view
from ars.world.render.nyx.renderer import NyxStreamRenderer
from ars.world.render.registry import appearance as default_appearance
from ars.world.robots.tcp import TcpSolver
from ars.world.scene.compiler import compile_scene

sys.path.insert(0, str(Path(__file__).resolve().parent))
from props import YOGURT_OPEN_CONV, build_mushroom_tub_pack, pack_library_asset, squircle_outline

REPO_ROOT = Path(__file__).resolve().parents[3]
MENAGERIE = REPO_ROOT / "third_party/mujoco_menagerie"
FRANKA_MANIFEST = REPO_ROOT / "content/robots/arms/franka-panda/manifest.json"


def _save_mp4(frames: list[np.ndarray], out_path: Path, fps: int = 30):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames[0].shape
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}
        for img in frames:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _to_rgb_u8(img) -> np.ndarray:
    arr = np.asarray(img.cpu() if hasattr(img, "cpu") else img)[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _capture_views(exe, renderer, views: list[dict]) -> list[np.ndarray]:
    pviews = [pinhole_view(v) for v in views]
    with exe.read_state() as state:
        outs = renderer.render(state, pviews, frozenset({"color"}))
    return [_to_rgb_u8(o["color"]) for o in outs]


def _tilted_hand_quat(pitch_deg: float = 32.0) -> list[float]:
    """Panda hand frame approaching from +X toward -X, pitched downward by `pitch_deg` so the palm clears the table
    while the fingers close across the lifted tab (closing axis y_hand tilted from vertical by pitch_deg)."""
    th = math.radians(pitch_deg)
    z_ax = np.array([-math.cos(th), 0.0, -math.sin(th)])
    x_ax = np.array([0.0, 1.0, 0.0])
    y_ax = np.cross(z_ax, x_ax)
    rot = np.stack([x_ax, y_ax, z_ax], axis=1)
    return Rotation.from_matrix(rot).as_quat().tolist()


def _solve_franka_waypoints(work: Path, robot_base, waypoints: dict[str, tuple[np.ndarray, list[float]]], cache,
                            robot_quat=(0.0, 0.0, 1.0, 0.0)):
    robot = dict(name="arm", pack=str(FRANKA_MANIFEST),
                 source_root=str(MENAGERIE), position=list(robot_base), quaternion=list(robot_quat),
                 speed_fraction=1.0)
    seed_dir = work / "ik_seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "scene.json").write_text(json.dumps(dict(
        schema_version=1, bodies=[], solver="mujoco", robots=[robot], control_hz=120, substeps=4, ground_height=0.0)))
    seed = compile_scene(load_project(seed_dir / "scene.json")[0], device="cpu", use_cuda_graph=False, cache=cache)
    try:
        ik = TcpSolver(seed, "arm")
        q = {}
        prev_q = {"actuator1": 0.0, "actuator2": -0.35, "actuator3": 0.0, "actuator4": -2.2,
                  "actuator5": 0.0, "actuator6": 2.4, "actuator7": 0.785}
        prev_t = None
        for k, (pos, quat) in waypoints.items():
            target = [*np.asarray(pos, dtype=float), *quat]
            res = ik.solve(target, previous=prev_q, previous_target=prev_t)
            err = float(res.get("position_error", 0.0))
            if err > 0.01:
                print(f"  [IK warning] {k}: pos_err={err*1000:.1f}mm", flush=True)
            q[k] = res["inputs"]
            prev_q, prev_t = res["inputs"], target
        joints = dict(zip(ik.local.problem.joints, ik.local.problem.actuators))
    finally:
        seed.close()
    robot["initial_joints"] = {j: float(q["pre"][a]) for j, a in joints.items()}
    robot["initial_joints"].update(finger_joint1=0.04, finger_joint2=0.04)
    return robot, q, list(joints.values())


def _drive_franka(exe, q_map, arm_acts, a_key, b_key, grip_fn, steps, on_step=None):
    for k in range(steps):
        t = (k + 1) / max(steps, 1)
        s = t * t * (3.0 - 2.0 * t)
        cmd = {n: float(q_map[a_key][n] + (q_map[b_key][n] - q_map[a_key][n]) * s) for n in arm_acts}
        exe.robots.set_actuator_controls("arm", {**cmd, "actuator8": float(grip_fn(t))})
        exe.step(1)
        if on_step is not None:
            on_step(k)


def _make_view(cam_eye, cam_target, width=640, height=480, fx_scale=0.95):
    return dict(
        width=width, height=height,
        intrinsics=dict(fx=fx_scale * height, fy=fx_scale * height, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0),
        world_from_optical=look_at_matrix(cam_eye, cam_target).tolist(),
        options=dict(spp=16, denoise=True),
    )


def run_case(case_name: str, out_dir: Path, device: str = "cuda:0", render: bool = True, width: int = 640, height: int = 480):
    tmp = Path(tempfile.mkdtemp(prefix=f"film-{case_name}-", dir=os.environ.get("TMPDIR")))
    ctx = RunContext.create(task_id=f"film-{case_name}", candidate_commit="0" * 40)

    table_obj, _, t_hi = pack_library_asset("table", tmp / "table", "table", position=(-0.25, 0.0, 0.0), fixed=True)
    table_top = float(t_hi[2])

    objects = [table_obj]
    extra_materials = []
    extra_base = str(REPO_ROOT)
    closeup_view = None

    if case_name == "pi1_mushroom_tub":
        tub_x, tub_y = 0.17, 0.0
        tub_obj, tub_h, (lx, ly) = build_mushroom_tub_pack(tmp / "tub", "mushroom_tub",
                                                           position=(tub_x, tub_y, table_top), fixed=True)
        objects.append(tub_obj)
        m_keys = ["mushroom_a", "mushroom_d", "mushroom_f", "mushroom_a", "mushroom_f", "mushroom_d"]
        m_offsets = [(-0.024, -0.036), (0.023, -0.030), (-0.020, 0.004), (0.023, 0.006), (-0.018, 0.038), (0.020, 0.036)]
        for idx, (mk, (mx, my)) in enumerate(zip(m_keys, m_offsets)):
            m_obj, m_lo, _ = pack_library_asset(
                mk, tmp / f"mush_{idx}", f"mushroom_{idx}",
                position=(tub_x + mx, tub_y + my, table_top + 0.005),
                quaternion=(0.0, 0.0, math.sin(0.5 * idx), math.cos(0.5 * idx)),
                fixed=True, scale=0.68,
            )
            m_obj["position"][2] = table_top + 0.005 - float(m_lo[2])
            objects.append(m_obj)
        film_z = table_top + tub_h
        film_spec = dict(
            name="tub_film", host_body="mushroom_tub/mushroom_tub",
            position=[tub_x, tub_y, film_z],
            shape="rectangle", size=[lx - 0.004, ly - 0.004], cells=[16, 18],
            material="pe_cling", adhesion_zone="rim", rim_width=0.014,
            anchor_edge="-x", bending=1.2e-3,
            adhesion_gc=2.0, adhesion_sigma_max=1800.0, mode_mix_ratio=1.6,
            tab=dict(side="+x", length=0.038, width=0.044, lift_angle_deg=22.0, position_frac=0.5),
            color=[0.92, 0.90, 0.80],
            back_color=[0.86, 0.85, 0.78],
            double_sided=True,
        )
        extra_materials = [
            {"shapes": "tub_film", "base_color": [0.92, 0.90, 0.80], "metallic": 0.02, "roughness": 0.14},
            {"shapes": "tub_film:back", "base_color": [0.85, 0.84, 0.76], "metallic": 0.02, "roughness": 0.18},
        ]
        tab_mid = np.array([tub_x + 0.5 * (lx - 0.004) + 0.020, tub_y, film_z + 0.007])
        hq = _tilted_hand_quat(28.0)
        hq_back = _tilted_hand_quat(44.0)
        robot_base = [0.68, 0.0, table_top - 0.04]
        waypoints = dict(
            pre=(tab_mid + [0.055, 0.0, 0.028], hq),
            grasp=(tab_mid, hq),
            lift=(tab_mid + [-0.035, 0.0, 0.078], hq),
            peel_mid=(tab_mid + [-0.115, 0.0, 0.145], hq_back),
            peel_end=(tab_mid + [-0.185, 0.0, 0.115], hq_back),
        )
        colliders = [
            dict(body="mushroom_tub/mushroom_tub", friction=0.45),
            dict(body="arm/left_finger", friction=1.5),
            dict(body="arm/right_finger", friction=1.5),
        ]
        cam_eye, cam_target = (tub_x + 0.14, -0.40, table_top + 0.34), (tub_x - 0.02, 0.0, film_z + 0.03)
        goal_dict = dict(kind="film_state", subject="tub_film", metric="peeled_fraction", lower=0.65, upper=1.0)

    elif case_name == "yogurt_foil_seal":
        cup_x = 0.06
        cup_obj, c_lo, c_hi = pack_library_asset("yogurt", tmp / "yogurt", "yogurt_cup",
                                                 position=(cup_x, 0.0, table_top), fixed=True, scale=1.40)
        cup_obj["position"][2] = table_top - float(c_lo[2])
        objects.append(cup_obj)
        film_z = table_top + float(c_hi[2] - c_lo[2])
        half = 0.5 * float(c_hi[0] - c_lo[0]) * 1.005
        outline = squircle_outline(half, corner_r=0.0105, n_arc=6)
        film_spec = dict(
            name="yogurt_seal", host_body="yogurt_cup/part0",
            position=[cup_x, 0.0, film_z],
            shape="polygon", outline=outline, cells=[16, 16],
            material="foil", adhesion_zone="rim", rim_width=0.010,
            adhesion_gc=9.0, adhesion_sigma_max=7500.0, mode_mix_ratio=1.5,
            bending=0.008, plastic_bending=True, plastic_yield=0.03, plastic_hardening=0.0,
            tab=dict(side="+x", length=0.028, width=0.032, lift_angle_deg=20.0, position_frac=0.5),
            color=[1.0, 1.0, 1.0],
            back_color=[0.90, 0.92, 0.95],
            double_sided=True,
        )
        extra_base = str(YOGURT_OPEN_CONV)
        extra_materials = [
            {
                "shapes": "yogurt_seal",
                "base_color": [1.0, 1.0, 1.0], "metallic": 0.18, "roughness": 0.28,
                "base_color_texture": {"path": str(YOGURT_OPEN_CONV / "foil_seal/yogurt_foil_top.png"), "projection": "mesh"},
            },
            {
                "shapes": "yogurt_seal:back",
                "base_color": [0.95, 0.96, 0.98], "metallic": 0.62, "roughness": 0.26,
                "base_color_texture": {"path": str(YOGURT_OPEN_CONV / "foil_seal/yogurt_foil_back.png"), "projection": "mesh"},
            },
            {
                "shapes": "*part0_1_cup_interior*",
                "base_color": [0.94, 0.94, 0.92], "metallic": 0.0, "roughness": 0.28,
            },
            {
                "shapes": "*part0_2_yogurt_contents*",
                "base_color": [1.0, 1.0, 1.0], "metallic": 0.0, "roughness": 0.34,
                "base_color_texture": {"path": str(YOGURT_OPEN_CONV / "asset/part0/textures/yogurt_contents_base_color.png"), "projection": "mesh"},
                "normal_texture": {"path": str(YOGURT_OPEN_CONV / "asset/part0/textures/yogurt_contents_normal.png"), "projection": "mesh"},
            },
        ]
        tab_mid = np.array([cup_x + half + 0.016, 0.0, film_z + 0.007])
        hq = _tilted_hand_quat(24.0)
        hq_mid = _tilted_hand_quat(42.0)
        hq_back = _tilted_hand_quat(55.0)
        robot_base = [0.58, 0.0, table_top - 0.02]
        waypoints = dict(
            pre=(tab_mid + [0.055, 0.0, 0.024], hq),
            grasp=(tab_mid, hq),
            lift=(tab_mid + [-0.035, 0.0, 0.036], hq),
            peel_mid=(tab_mid + [-0.095, 0.0, 0.056], hq_mid),
            peel_end=(tab_mid + [-0.155, 0.0, 0.072], hq_back),
            retreat=(tab_mid + [-0.125, 0.0, 0.135], hq_back),
        )
        colliders = [
            dict(body="yogurt_cup/part0", friction=0.45),
            dict(body="table/part0", friction=0.5),
            dict(body="arm/left_finger", friction=1.5),
            dict(body="arm/right_finger", friction=1.5),
        ]
        cam_eye, cam_target = (0.14, -0.37, table_top + 0.28), (cup_x - 0.02, 0.0, film_z + 0.04)
        closeup_view = _make_view(
            (cup_x + 0.090, -0.175, film_z + 0.110),
            (cup_x - 0.005, 0.0, film_z + 0.012),
            width=width, height=height, fx_scale=1.05,
        )
        goal_dict = dict(kind="film_state", subject="yogurt_seal", metric="film_detached", lower=1.0, upper=1.0)

    elif case_name == "phone_screen_protector":
        ph_x = 0.255
        ph_obj, p_lo, p_hi = pack_library_asset("phone", tmp / "phone", "smartphone",
                                                position=(ph_x, 0.0, table_top), fixed=True)
        ph_obj["position"][2] = table_top - float(p_lo[2])
        objects.append(ph_obj)
        film_z = table_top + float(p_hi[2] - p_lo[2])
        px = float(p_hi[0] - p_lo[0]) * 0.90
        py = float(p_hi[1] - p_lo[1]) * 0.90
        film_spec = dict(
            name="screen_protector", host_body="smartphone/part0",
            position=[ph_x, 0.0, film_z],
            shape="rectangle", size=[px, py], cells=[10, 16],
            material="pet_protector", adhesion_zone="full",
            adhesion_gc=3.0, adhesion_sigma_max=2600.0, mode_mix_ratio=1.7,
            readhesion_ratio=0.65, readhesion_gap_m=0.0035,
            tab=dict(side="+x", length=0.032, width=0.034, lift_angle_deg=24.0, position_frac=0.75),
            color=[0.66, 0.84, 0.97],
            back_color=[0.78, 0.90, 0.98],
            double_sided=True,
        )
        extra_materials = [
            {"shapes": "screen_protector", "base_color": [0.66, 0.84, 0.97], "metallic": 0.06, "roughness": 0.10},
            {"shapes": "screen_protector:back", "base_color": [0.78, 0.90, 0.98], "metallic": 0.04, "roughness": 0.16},
        ]
        tab_y = 0.5 * py * (2.0 * 0.75 - 1.0)
        tab_mid = np.array([ph_x + 0.5 * px + 0.022, tab_y, film_z + 0.009])
        hq = _tilted_hand_quat(22.0)
        robot_base = [0.78, 0.0, table_top - 0.12]
        waypoints = dict(
            pre=(tab_mid + [0.055, 0.0, 0.022], hq),
            grasp=(tab_mid, hq),
            lift=(tab_mid + [-0.042, -0.010, 0.075], hq),
            press_back=(tab_mid + [0.0, 0.0, 0.004], hq),
            retreat=(tab_mid + [0.060, 0.0, 0.055], hq),
        )
        colliders = [
            dict(body="smartphone/part0", friction=0.35),
            dict(body="arm/left_finger", friction=1.2),
            dict(body="arm/right_finger", friction=1.2),
        ]
        cam_eye, cam_target = (ph_x + 0.14, -0.34, table_top + 0.24), (ph_x, 0.01, film_z + 0.02)
        goal_dict = dict(kind="film_state", subject="screen_protector", metric="readhered_area", lower=1e-5, upper=1.0)
    else:
        raise ValueError(f"unknown case: {case_name}")

    robot, q_map, arm_acts = _solve_franka_waypoints(tmp, robot_base, waypoints, ctx.cache)
    raw = dict(
        schema_version=1, bodies=[], objects=objects, robots=[robot], solver="mujoco",
        control_hz=120, substeps=4, solver_iterations=100, ground_height=0.0,
        cloth_uipc=dict(films=[film_spec], colliders=colliders, cloth_friction=0.35, tolerance="tight"),
    )
    scene_dir = tmp / "scene"
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "scene.json").write_text(json.dumps(raw), encoding="utf-8")
    exe = compile_scene(load_project(scene_dir / "scene.json")[0], device=device, use_cuda_graph=False, cache=ctx.cache)
    u = effect(exe, "cloth_uipc")
    goal = Goal.parse(goal_dict)
    ev = GoalEvaluator(goal)

    renderer = None
    frames: list[np.ndarray] = []
    closeup_frames: list[np.ndarray] = []
    main_view = _make_view(cam_eye, cam_target, width=width, height=height)
    views = [main_view, closeup_view] if closeup_view is not None else [main_view]

    if render:
        full_app = default_appearance(exe)
        if extra_materials:
            prof = validate_appearance({"schema": "ars.render-appearance.v2", "materials": extra_materials}, base=extra_base)
            full_app = compose_appearance(full_app, profile=prof)
        renderer = NyxStreamRenderer(exe, tmp / "nyx", id="nyx_fast", mode="FastPathTracer",
                                     anti_aliasing="MSAA_2X", appearance=full_app)

    step_counter = [0]
    step_ms = []

    def on_step(_k):
        step_counter[0] += 1
        step_ms.append(u.step_seconds * 1000.0)
        if renderer is not None and (step_counter[0] % 4 == 0 or step_counter[0] == 1):
            imgs = _capture_views(exe, renderer, views)
            frames.append(imgs[0])
            if len(imgs) > 1:
                closeup_frames.append(imgs[1])

    try:
        grasp_steps = 180 if case_name == "pi1_mushroom_tub" else 140
        _drive_franka(exe, q_map, arm_acts, "pre", "grasp", lambda t: 255.0, 60, on_step)
        _drive_franka(exe, q_map, arm_acts, "grasp", "grasp", lambda t: 255.0 * (1.0 - min(1.0, t * 4.0)), grasp_steps, on_step)
        if case_name == "phone_screen_protector":
            _drive_franka(exe, q_map, arm_acts, "grasp", "lift", lambda t: 0.0, 96, on_step)
            m_lifted = u.extension('films').metrics(film_spec["name"])
            _drive_franka(exe, q_map, arm_acts, "lift", "press_back",
                          lambda t: 0.0 if t < 0.78 else 255.0 * (t - 0.78) / 0.22, 108, on_step)
            _drive_franka(exe, q_map, arm_acts, "press_back", "retreat", lambda t: 255.0, 68, on_step)
            print(f"[{case_name}] lifted_peel={m_lifted['peeled_fraction']*100:.1f}%", flush=True)
        elif case_name == "yogurt_foil_seal":
            _drive_franka(exe, q_map, arm_acts, "grasp", "lift", lambda t: 0.0, 84, on_step)
            _drive_franka(exe, q_map, arm_acts, "lift", "peel_mid", lambda t: 0.0, 96, on_step)
            # Brief hold at ~75% partial-peel hinged state so rim separation & curl are unmistakable
            _drive_franka(exe, q_map, arm_acts, "peel_mid", "peel_mid", lambda t: 0.0, 24, on_step)
            _drive_franka(exe, q_map, arm_acts, "peel_mid", "peel_end", lambda t: 0.0, 96, on_step)
            # Open fingers completely while paused so curled foil drops cleanly onto table, then retreat!
            _drive_franka(exe, q_map, arm_acts, "peel_end", "peel_end", lambda t: 255.0, 48, on_step)
            _drive_franka(exe, q_map, arm_acts, "peel_end", "retreat", lambda t: 255.0, 56, on_step)
        else:
            _drive_franka(exe, q_map, arm_acts, "grasp", "lift", lambda t: 0.0, 84, on_step)
            _drive_franka(exe, q_map, arm_acts, "lift", "peel_mid", lambda t: 0.0, 108, on_step)
            _drive_franka(exe, q_map, arm_acts, "peel_mid", "peel_end", lambda t: 0.0, 108, on_step)
            _drive_franka(exe, q_map, arm_acts, "peel_end", "peel_end", lambda t: 255.0, 72, on_step)

        snap = exe.snapshot()
        verdict = ev(snap)
        metrics = u.extension('films').metrics(film_spec["name"])
        pts = u.cloth_positions(film_spec["name"])
        c = pts - pts.mean(0)
        _, sv, _ = np.linalg.svd(c, full_matrices=False)
        rms_mm = (sv[2] / math.sqrt(len(pts))) * 1000.0
        print(f"[{case_name}] metrics={metrics} | non_planar_rms={rms_mm:.2f}mm | goal={verdict.success} | avg_step={np.mean(step_ms):.1f}ms p95={np.percentile(step_ms, 95):.1f}ms | frames={len(frames)}", flush=True)
        if renderer is not None and frames:
            out_path = out_dir / f"{case_name}_nyx.mp4"
            _save_mp4(frames, out_path, fps=30)
            print(f"[{case_name}] saved {out_path}", flush=True)
            if closeup_frames:
                cu_path = out_dir / f"{case_name}_closeup_nyx.mp4"
                _save_mp4(closeup_frames, cu_path, fps=30)
                print(f"[{case_name}] saved {cu_path}", flush=True)
        return metrics, verdict.success, float(np.mean(step_ms))
    finally:
        if renderer is not None:
            renderer.close()
        exe.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", default="all", choices=["all", "pi1_mushroom_tub", "yogurt_foil_seal", "phone_screen_protector"])
    p.add_argument("--out", default="videos")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--no-render", action="store_true")
    args = p.parse_args()
    out_dir = Path(args.out)
    cases = ["pi1_mushroom_tub", "yogurt_foil_seal", "phone_screen_protector"] if args.case == "all" else [args.case]
    for c in cases:
        run_case(c, out_dir, device=args.device, render=not args.no_render)


if __name__ == "__main__":
    main()
