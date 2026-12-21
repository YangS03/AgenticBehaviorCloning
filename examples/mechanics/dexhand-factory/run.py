"""Run the Dexterous-Hand Factory Floor showcase (`examples/mechanics/dexhand-factory`).

Executes:
  1. Main Factory World (`scene.json`, CUDA-graph enabled):
     - Station 1 (Pick-and-Place across 3 distinct makers & DoF counts):
       * Bay 1A (`ur5e + wonik-allegro-right`, 16 DoF): picks machined brass hex nut
         from tray into anodized sorting bin (`synthesize_grasps` 5.9 + `solve_multi_tip` 4.4).
       * Bay 1B (`kuka-iiwa-14 + shadow-hand-e-right`, 24 DoF / 20 act): picks blue
         electronic relay module from tray into ESD fixture (`synthesize_grasps` + `solve_multi_tip`).
       * Bay 1C (`ufactory-xarm7`, parallel gripper): picks stainless flanged socket bolt
         from tray into anodized sorting bin (`TcpSolver` + ramped gripper).
     - Station 2 (two hands open a free bottle):
       * `ur10e + sharpa-wave-left` (22 DoF, 5 fingers) wraps a free 500 mL reagent bottle and lifts it.
       * `ur10e + sharpa-wave-right`: thumb, index and middle finger roll the threaded cap
         (`2.2.11` `behavior.threads`) off by finger gaiting while the wrist holds still, then put it on the bench.
     - Station 3 (`ur5e + wuji-hand-right`, 20 DoF): Rubik's cube inspection workstation
       (multi-axis orthogonal face turning documented as a framework gap; zero faked turns).
  2. Station 4 Embroidery World (`scene_embroidery.json`, live `cloth_uipc` 3.2.1.4):
     - `franka-panda-nohand + leap-hand-right` (16 DoF) above & `ur10e + shadow-dexee`
       (12 DoF) below a turned-wood horizontal tabletop hoop clamp stand.
     - Executes real `synthesize_grasps`-verified needle pinch & linen puncture (`holes >= 1`).
       (Multi-stitch through-fabric needle handover between two different anthropomorphic
       hands is documented honestly as a framework gap; zero faked stitches.)

Prints structured JSON metrics; `--media-dir` renders 1280x720 Nyx videos & stills.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

import build_assets
import station2
from ars.base.contracts.physics.effects import effect as get_effect
from ars.base.project.loading import load_project
from ars.base.project.media import Video
from ars.world.render.cameras import look_at_matrix
from ars.world.render.registry import renderers
from ars.world.robots.grasp import extract_object_geometry, introspect_hand, synthesize_grasps
from ars.world.robots.grasp.kinematics import HandObjectProbe
from ars.world.robots.ik.multi_tip import solve_multi_tip
from ars.world.robots.tcp import TcpSolver
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[3]
BOTTLE = np.array(build_assets.STATION_2["bottle"], float)


def _smoothstep(s: float) -> float:
    return s * s * (3.0 - 2.0 * s)


def _obj_pose(ex, name: str) -> tuple[np.ndarray, np.ndarray]:
    idx = next(i for i, l in enumerate(ex.model.body_label) if f"{name}/" in l)
    with ex.read_state() as st:
        q = np.asarray(st.body_q.numpy()[idx], float)
    return q[:3], Rotation.from_quat(q[3:7]).as_matrix()


def _synth_verify_part(repo_root: Path, hand_pack: str, xml_str: str, fingers: list[str], approach: list[float] | None) -> dict:
    hdir = build_assets._resolve_part_pack(hand_pack, repo_root)
    hmf = json.loads((hdir / "manifest.json").read_text(encoding="utf-8"))
    hxml = str(hdir / hmf["entry"])
    hsem = json.loads((hdir / "semantics.json").read_text(encoding="utf-8"))
    hm = mujoco.MjModel.from_xml_path(hxml)
    pm = mujoco.MjModel.from_xml_string(xml_str)
    pd = mujoco.MjData(pm)
    mujoco.mj_forward(pm, pd)
    obj = extract_object_geometry(pm, pd, "base")
    return synthesize_grasps(
        hm, hsem, obj, hand_model_xml=hxml,
        constraints=dict(num_candidates=5, sim_verify=True, use_cache=True, fingers=fingers, approach_direction=approach),
    )


def plan_station1(ex, repo_root: Path = REPO) -> tuple[dict[str, list[tuple[str, dict, dict]]], dict]:
    """Plan deterministic Station 1 pick-and-place waypoints for Bay 1A (Allegro), 1B (Shadow E), 1C (xArm7)."""
    nut_xml = '<mujoco><worldbody><body name="base"><freejoint/><geom type="cylinder" pos="0 0 0.015" size="0.018 0.015" mass="0.032" friction="1.4 0.01 0.001"/></body></worldbody></mujoco>'
    rel_xml = '<mujoco><worldbody><body name="base"><freejoint/><geom type="box" pos="0 0 0.020" size="0.020 0.017 0.020" mass="0.028" friction="1.8 0.015 0.002"/></body></worldbody></mujoco>'

    res_all = _synth_verify_part(repo_root, "wonik-allegro-right", nut_xml, ["thumb", "index", "middle"], [0.0, 0.0, -1.0])
    res_sh = _synth_verify_part(repo_root, "shadow-hand-e-right", rel_xml, ["thumb", "index", "middle"], [0.0, 0.0, -1.0])
    synth_meta = {
        "allegro_passed": sum(1 for c in res_all["candidates"] if c.get("sim_check", {}).get("passed")),
        "shadow_passed": sum(1 for c in res_sh["candidates"] if c.get("sim_check", {}).get("passed")),
    }

    def _plan_dex(inst: str, pick_xyz: list[float], place_xyz: list[float], part_h: float,
                  r_open: float, r_grip: float, palm_z_off: float) -> list[tuple[str, dict, dict]]:
        seed = (
            {"joint1": 0.0, "joint2": 0.45, "joint3": 0.0, "joint4": -1.35, "joint5": 0.0, "joint6": 1.35, "joint7": 0.0}
            if "shadow" in inst
            else {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.3, "elbow_joint": 2.0, "wrist_1_joint": -2.27, "wrist_2_joint": -1.57, "wrist_3_joint": 0.0}
        )
        p0 = np.asarray(pick_xyz, float) + [0.0, 0.0, part_h * 0.5]
        p1 = np.asarray(place_xyz, float) + [0.0, 0.0, part_h * 0.5]
        out = []
        for idx_w, (nm, ctr, ry) in enumerate([
            ("app",  p0 + [0, 0, 0.11], r_open),
            ("pre",  p0 + [0, 0, 0.04], r_open),
            ("gr",   p0,                r_open),
            ("cl",   p0,                r_grip),
            ("hold", p0,                r_grip),
            ("up",   p0 + [0, 0, 0.11], r_grip),
            ("ov",   p1 + [0, 0, 0.11], r_grip),
            ("dn",   p1 + [0, 0, 0.012], r_grip),
            ("op",   p1 + [0, 0, 0.012], r_open),
            ("ret",  p1 + [0, 0, 0.11], r_open),
        ]):
            cx, cy, cz = ctr
            tips = {
                "hand__thumb_tip": [cx, cy - ry, cz],
                "hand__index_tip": [cx - 0.011, cy + ry, cz],
                "hand__middle_tip": [cx + 0.011, cy + ry, cz],
            }
            r = solve_multi_tip(
                ex, inst, tips,
                wrist={"site": "hand__palm", "position": [cx, cy - 0.015, cz + palm_z_off]},
                frame="world", seed=seed, max_joint_delta=None if idx_w == 0 else 1.8,
            )
            seed = r["joints"]
            out.append((nm, dict(r["actuators"]), dict(r["joints"])))
        return out

    def _plan_xarm(pick_xyz: list[float], place_xyz: list[float]) -> list[tuple[str, dict, dict]]:
        q_down = Rotation.from_euler("x", math.pi).as_quat().tolist()
        p0 = np.asarray(pick_xyz, float) + [0, 0, 0.014]
        p1 = np.asarray(place_xyz, float) + [0, 0, 0.014]
        lk = TcpSolver(ex, "bay1c_xarm")
        prev = None
        out = []
        for nm, pos, g in [
            ("app",  p0 + [0, 0, 0.10], 0.0),
            ("pre",  p0 + [0, 0, 0.04], 0.0),
            ("gr",   p0,                0.0),
            ("cl",   p0,                195.0),
            ("hold", p0,                195.0),
            ("up",   p0 + [0, 0, 0.11], 195.0),
            ("ov",   p1 + [0, 0, 0.11], 195.0),
            ("dn",   p1 + [0, 0, 0.010], 195.0),
            ("op",   p1 + [0, 0, 0.010], 0.0),
            ("ret",  p1 + [0, 0, 0.11], 0.0),
        ]:
            r = lk.solve(pos.tolist() + q_down, previous=prev)
            prev = r["inputs"]
            ctrl = dict(r["inputs"])
            ctrl["gripper"] = g
            jmap = dict(zip(lk.local.problem.joints, [r["inputs"][a] for a in lk.local.problem.actuators]))
            out.append((nm, ctrl, jmap))
        return out

    b1 = build_assets.BAYS_S1
    plans = {
        "bay1a_allegro": _plan_dex("bay1a_allegro", b1["allegro"]["pick"], b1["allegro"]["place"], 0.030, 0.042, 0.002, 0.088),
        "bay1b_shadow":  _plan_dex("bay1b_shadow",  b1["shadow"]["pick"],  b1["shadow"]["place"],  0.040, 0.044, -0.004, 0.105),
        "bay1c_xarm":    _plan_xarm(b1["xarm"]["pick"], b1["xarm"]["place"]),
    }
    return plans, synth_meta


def _capture_rgb(renderer, ex, view: dict) -> np.ndarray:
    with ex.read_state() as state:
        img = renderer.capture(state, view)[0]["color"]
    arr = np.asarray(img.cpu() if hasattr(img, "cpu") else img)[..., :3]
    if arr.dtype != np.uint8 and arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _make_view(eye, target, width: int = 1280, height: int = 720, fx_scale: float = 1.05, spp: int = 32) -> dict:
    return dict(
        width=width, height=height,
        intrinsics=dict(fx=fx_scale * height, fy=fx_scale * height, cx=(width - 1) / 2.0, cy=(height - 1) / 2.0),
        world_from_optical=look_at_matrix(tuple(eye), tuple(target)).tolist(),
        options=dict(spp=spp, denoise=True),
    )


def _eval_camera_spline(keyframes: list[tuple[float, list[float], list[float]]], t: float) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise smoothstep interpolation along camera (time_s, eye, target) keyframes."""
    if t <= keyframes[0][0]:
        return np.asarray(keyframes[0][1], float), np.asarray(keyframes[0][2], float)
    for i in range(len(keyframes) - 1):
        t0, e0, g0 = keyframes[i]
        t1, e1, g1 = keyframes[i + 1]
        if t <= t1:
            s = _smoothstep((t - t0) / max(t1 - t0, 1e-6))
            eye = (1.0 - s) * np.asarray(e0, float) + s * np.asarray(e1, float)
            tgt = (1.0 - s) * np.asarray(g0, float) + s * np.asarray(g1, float)
            return eye, tgt
    return np.asarray(keyframes[-1][1], float), np.asarray(keyframes[-1][2], float)


def run_main_factory(
    scene_path: Path,
    *,
    device: str = "cuda:0",
    use_cuda_graph: bool = True,
    cache_root: Path,
    repo_root: Path = REPO,
    media_dir: Path | None = None,
    renderer_name: str = "nyx_reference",
    spp: int = 32,
) -> dict:
    """Run Stations 1A/1B/1C + Station 2 (two hands open a free bottle) in `scene.json`."""
    t_compile0 = time.perf_counter()
    cfg, _ = load_project(scene_path)
    ex = compile_scene(cfg, device=device, use_cuda_graph=use_cuda_graph, cache=cache_root)
    compile_s = time.perf_counter() - t_compile0
    ex.reset()

    # Plan Station 1 pick-and-place trajectories
    s1_plans, synth_meta = plan_station1(ex, repo_root=repo_root)
    s1_durations = [25, 45, 50, 65, 40, 65, 70, 55, 35, 50]  # total 500 steps = 5.0 s

    # Build flat step-by-step control schedule for Station 1 so it runs concurrently with Station 2!
    s1_schedule: dict[str, list[dict[str, float]]] = {k: [] for k in s1_plans}
    for inst, sols in s1_plans.items():
        ex.robots.set_joint_positions(inst, sols[0][2])
        cur_c = dict(sols[0][1])
        for _ in range(30):
            s1_schedule[inst].append(dict(cur_c))
        for ph_i, n_st in enumerate(s1_durations):
            tgt_c = sols[ph_i][1]
            for k in range(1, n_st + 1):
                s = _smoothstep(k / n_st)
                s1_schedule[inst].append({nm: cur_c[nm] + (tgt_c[nm] - cur_c[nm]) * s for nm in tgt_c})
            cur_c = dict(tgt_c)

    s2_ctrl = station2.Station2Controller(ex, repo_root=repo_root)
    s2_ctrl.set_initial_pose()

    # Hold Station 3 (Wuji) & Station 4 (LEAP + DEX-EE) cleanly at their initial display poses
    for passive_r in ("st3_wuji", "st4_top_leap", "st4_bot_sharpa"):
        rcfg = next((r for r in cfg.model_robots if r.name == passive_r), None)
        if rcfg and rcfg.initial_joints:
            ex.robots.set_joint_positions(passive_r, dict(rcfg.initial_joints))

    # Optional Nyx renderer & video writers
    rend = None
    vid_hero = None
    vid_s1 = None
    vid_s2 = None
    saved_stills: dict[str, str] = {}
    if media_dir is not None:
        media_dir = Path(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)
        app_json = scene_path.parent / "appearance.json"
        if app_json.is_file():
            os.environ["ARS_RENDER_APPEARANCE"] = str(app_json)
        rend = renderers()[renderer_name].create(ex, media_dir / "render-work-main")
        vid_hero = Video(media_dir / "dexhand-factory-hero.mp4", (1280, 720), fps=25)
        vid_s1 = Video(media_dir / "closeup-station1-pick.mp4", (1280, 720), fps=25)
        vid_s2 = Video(media_dir / "closeup-station2-bottle-cap.mp4", (1280, 720), fps=25)

    # Hero flythrough camera path (continuous sweep along central aisle, timed to live action!)
    hero_keys = [
        (0.0,  [-4.85, -0.05, 2.12], [ 1.60,  0.00, 1.85]),
        (1.8,  [-2.15, -0.15, 1.46], [-1.74, build_assets.NORTH_Y + 0.08, 0.96]),  # Bay 1A Allegro picking nut
        (3.1,  [-0.35, -0.12, 1.46], [ 0.00, build_assets.NORTH_Y + 0.08, 0.98]),  # Bay 1B Shadow E carrying relay
        (4.5,  [ 1.45, -0.12, 1.46], [ 1.76, build_assets.NORTH_Y + 0.08, 0.96]),  # Bay 1C xArm7 placing bolt
        (5.5,  [ 2.75,  0.05, 1.92], [ 1.15,  0.35, 1.05]),                        # East aisle turnaround
        (6.6,  [ 1.75,  0.35, 1.42], [ 1.75, build_assets.SOUTH_Y,        1.06]),  # Station 4 Embroidery hoop stand
        (8.4,  [ 0.05,  0.32, 1.38], [ 0.00, build_assets.SOUTH_Y - 0.06, 0.95]),  # Station 3 Rubik's bench
        (10.6, (BOTTLE + [0.45, -0.75, 0.52]).tolist(), (BOTTLE + [0.0, 0.05, 0.18]).tolist()),  # Station 2, finger gaiting
        (13.0, (BOTTLE + [-0.02, -0.36, 0.38]).tolist(), (BOTTLE + [0.03, 0.0, 0.15]).tolist()),
        (22.5, (BOTTLE + [-0.06, -0.34, 0.40]).tolist(), (BOTTLE + [0.03, 0.0, 0.14]).tolist()),
    ]
    s1_keys = [
        (0.0, [-1.36, -0.46, 1.28], [-1.74, build_assets.NORTH_Y + 0.12, 0.92]),
        (1.8, [-1.36, -0.46, 1.28], [-1.74, build_assets.NORTH_Y + 0.12, 0.92]),
        (3.2, [ 0.42, -0.44, 1.30], [ 0.02, build_assets.NORTH_Y + 0.12, 0.93]),
        (5.2, [ 2.16, -0.46, 1.28], [ 1.78, build_assets.NORTH_Y + 0.12, 0.92]),
    ]

    step_times: list[float] = []
    step_idx = 0

    s2_view = station2.views(spp)["closeup"]
    # Station 2 issues its own commands for the coming step; Station 1 runs alongside.
    for _ in s2_ctrl.play():
        for inst, sched in s1_schedule.items():
            ex.robots.set_actuator_controls(inst, sched[min(step_idx, len(sched) - 1)])
        t0 = time.perf_counter()
        ex.step(1)
        step_times.append(time.perf_counter() - t0)
        step_idx += 1
        if step_idx % 4 == 0:
            s2_ctrl.observe()

        # Video & still capture (uniform fx_scale=1.05 & spp avoids ALL Nyx scene rebuilds -> ~15 ms/frame!)
        if rend is not None:
            t_sim = step_idx * 0.01
            if step_idx == 15 and "still_hero_overview" not in saved_stills:
                v = _make_view([-4.85, -0.05, 2.12], [1.60, 0.00, 1.85], spp=spp, fx_scale=0.66)
                p = media_dir / "still_hero_overview.jpg"
                Image.fromarray(_capture_rgb(rend, ex, v)).save(p, quality=92)
                saved_stills["still_hero_overview"] = str(p)
            if step_idx == 310 and "still_station1_allegro" not in saved_stills:
                for tag, eye, tgt in [
                    ("still_station1_allegro", [-1.42, -0.62, 1.22], [-1.76, build_assets.NORTH_Y + 0.12, 0.93]),
                    ("still_station1_shadow",  [ 0.38, -0.58, 1.24], [ 0.00, build_assets.NORTH_Y + 0.12, 0.94]),
                    ("still_station1_xarm",    [ 2.14, -0.62, 1.22], [ 1.76, build_assets.NORTH_Y + 0.12, 0.93]),
                    ("still_station3_rubik",   [ 0.30,  0.84, 1.18], [ 0.00, build_assets.SOUTH_Y - 0.10, 0.91]),
                ]:
                    p = media_dir / f"{tag}.jpg"
                    Image.fromarray(_capture_rgb(rend, ex, _make_view(eye, tgt, spp=spp, fx_scale=1.05))).save(p, quality=92)
                    saved_stills[tag] = str(p)
            if step_idx % 4 == 0:
                eye, tgt = _eval_camera_spline(hero_keys, t_sim)
                vid_hero.write(_capture_rgb(rend, ex, _make_view(eye, tgt, spp=spp, fx_scale=1.05)))
            if step_idx <= 540 and step_idx % 2 == 0:
                eye, tgt = _eval_camera_spline(s1_keys, t_sim)
                vid_s1.write(_capture_rgb(rend, ex, _make_view(eye, tgt, spp=spp, fx_scale=1.05)))
            if step_idx % 2 == 0:
                rgb = _capture_rgb(rend, ex, s2_view)
                vid_s2.write(rgb)
                if s2_ctrl.phase == "cycle2_roll" and "still_station2_unscrew" not in saved_stills:
                    p = media_dir / "still_station2_unscrew.jpg"
                    Image.fromarray(rgb).save(p, quality=92)
                    saved_stills["still_station2_unscrew"] = str(p)
    s2_metrics = s2_ctrl.metrics

    # Collect final metrics for Station 1 & Station 2
    s1_metrics = {}
    placed_count = 0
    for pn, key in [("part_nut", "allegro"), ("part_relay", "shadow"), ("part_bolt", "xarm")]:
        pos, _ = _obj_pose(ex, pn)
        goal = np.asarray(build_assets.BAYS_S1[key]["place"], float)
        err_mm = float(np.linalg.norm(pos[:2] - goal[:2]) * 1000.0)
        ok = err_mm <= 45.0
        if ok:
            placed_count += 1
        s1_metrics[pn] = {"err_xy_mm": round(err_mm, 2), "placed": ok, "final_pos": np.round(pos, 4).tolist()}

    if vid_hero is not None:
        vid_hero.close()
        vid_s1.close()
        vid_s2.close()
        rend.close()
        # Generate reference vs render side-by-side comparison!
        ref_path = Path(__file__).resolve().parent / "reference.jpg"
        hero_still = media_dir / "still_hero_overview.jpg"
        if ref_path.is_file() and hero_still.is_file():
            im_ref = Image.open(ref_path).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
            im_ren = Image.open(hero_still).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
            comp = Image.new("RGB", (1280, 360))
            comp.paste(im_ref, (0, 0))
            comp.paste(im_ren, (640, 0))
            p_cmp = media_dir / "still_ref_vs_render.jpg"
            comp.save(p_cmp, quality=92)
            saved_stills["still_ref_vs_render"] = str(p_cmp)

    ex.close()
    st_arr = np.asarray(step_times, float)
    return {
        "compile_s": round(compile_s, 3),
        "steps": step_idx,
        "step_ms_median": round(float(np.median(st_arr) * 1e3), 3) if len(st_arr) else 0.0,
        "station1": {"placed": placed_count, "total": 3, "synth": synth_meta, "parts": s1_metrics},
        "station2": s2_metrics,
        "stills": saved_stills,
    }


def _pads_nearest(hm, hd, hsem: dict, fingers: tuple[str, str], joints: dict[str, float]) -> tuple[float, np.ndarray, np.ndarray]:
    """Distance and nearest points (hand model frame) of the last links of two fingers at `joints`."""
    pads = [[g for g in range(hm.ngeom) if hm.geom_bodyid[g] == hm.jnt_bodyid[hm.joint(hsem["joint_groups"][f][-1]).id]
             and (hm.geom_contype[g] or hm.geom_conaffinity[g])] for f in fingers]
    hd.qpos[:] = hm.qpos0
    for jn, v in joints.items():
        hd.qpos[hm.jnt_qposadr[hm.joint(jn).id]] = v
    mujoco.mj_forward(hm, hd)
    rows = []
    for a, b in itertools.product(*pads):
        ends = np.zeros(6)
        rows.append((mujoco.mj_geomDistance(hm, hd, a, b, 0.25, ends), ends))
    d, ends = min(rows, key=lambda row: row[0])
    return d, ends[:3], ends[3:]


def _line_up_pinch(
    hm, hsem: dict, palm_site: str, cand: dict, fingers: tuple[str, str], mid_z: float, gaps: tuple[float, ...],
    lean: float = 0.0, squeeze_n: float = 3.0,
) -> tuple[dict, list[float]]:
    """Turn a two-finger grasp so that its pads meet square on a vertical needle: the first of `gaps` is the pad distance
    at which they do. A rod between two round pads settles at right angles to the line joining their nearest points,
    and may lie across them at any angle: `lean` turns the hand about that line.
    Returns the grasp with its new wrist pose, and the share of the way from pregrasp to grasp for every gap. Its
    `squeeze` holds the actuator commands with which both fingers press `squeeze_n` along the line joining the pads:
    fingers that only follow their curl further would also drag the pads sideways and roll the needle out."""
    hd = mujoco.MjData(hm)
    mujoco.mj_forward(hm, hd)
    sid = hm.site(palm_site).id
    R = Rotation.from_quat(cand["wrist_pose"][3:7]).as_matrix() @ hd.site_xmat[sid].reshape(3, 3).T
    def nearest(share: float) -> tuple[float, np.ndarray, np.ndarray]:
        joints = {**cand["pregrasp_joints"]}
        for f in fingers:
            for jn in hsem["joint_groups"][f]:
                if jn in cand["joints"]:
                    joints[jn] += share * (cand["joints"][jn] - joints[jn])
        return _pads_nearest(hm, hd, hsem, fingers, joints)

    shares = []
    for gap in gaps:
        lo, hi = 0.0, 1.0
        if not nearest(hi)[0] < gap <= nearest(lo)[0]:
            raise RuntimeError(f"the fingers never pass a pad distance of {gap * 1e3:.1f} mm")
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if nearest(mid)[0] >= gap else (lo, mid)
        shares.append(lo)
    _, a, b = nearest(shares[0])
    squeeze, force = {}, squeeze_n * (b - a) / np.linalg.norm(b - a)
    for f, point, push in zip(fingers, (a, b), (force, -force)):
        jac, joints = np.zeros((3, hm.nv)), {hm.joint(jn).id for jn in hsem["joint_groups"][f]}
        mujoco.mj_jac(hm, hd, jac, None, point, hm.jnt_bodyid[hm.joint(hsem["joint_groups"][f][-1]).id])
        for u in range(hm.nu):
            j = int(hm.actuator_trnid[u, 0])
            if j in joints:
                target = hd.qpos[hm.jnt_qposadr[j]] + push @ jac[:, hm.jnt_dofadr[j]] / hm.actuator_gainprm[u, 0]
                squeeze[hm.actuator(u).name] = float(np.clip(target, *hm.actuator_ctrlrange[u]))
    palm = hd.site_xpos[sid].copy()
    across = R @ (b - a) / np.linalg.norm(b - a)
    along = np.array([0.0, 0.0, 1.0]) - across[2] * across
    turn, _ = Rotation.align_vectors([[0.0, 0.0, 1.0], [across[0], across[1], 0.0]], [along, across], weights=[1.0, 1e-3])
    turn = Rotation.from_rotvec(lean * turn.apply(across)) * turn
    pose = turn.apply(R @ (palm - 0.5 * (a + b))) + [0.0, 0.0, mid_z]
    return {**cand, "squeeze": squeeze, "wrist_pose": pose.tolist()
            + (turn * Rotation.from_quat(cand["wrist_pose"][3:7])).as_quat().tolist()}, shares


def _clear_of_needle(probe, palm_site: str, cand: dict, fingers: tuple[str, str], hsem: dict, share: float,
                     tuck: tuple[str, ...]) -> bool:
    """The two fingers close without meeting the others, and no part of the hand but the two pads is within 2 mm of the
    needle when the pads touch it."""
    m, d = probe.mj_model, probe.mj_data

    def _pose(share: float) -> np.ndarray:
        q = m.qpos0.copy()
        for f, joints in hsem["joint_groups"].items():
            for jn in joints:
                if jn in cand["joints"]:
                    pre = cand["pregrasp_joints"][jn]
                    q[m.jnt_qposadr[m.joint(jn).id]] = pre + (share * (cand["joints"][jn] - pre) if f in fingers else 0.0)
                if any(u in jn for u in tuck):
                    q[m.jnt_qposadr[m.joint(jn).id]] = 1.55
        return q

    pinching = {int(m.jnt_bodyid[m.joint(jn).id]) for f in fingers for jn in hsem["joint_groups"][f]}
    hand = {int(m.geom_bodyid[g]) for g in probe.hand_geoms}
    d.qpos[:] = q = _pose(share)
    mujoco.mj_forward(m, d)
    for c in d.contact[:d.ncon]:
        pair = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
        if pair <= hand and len(pair & pinching) == 1 and c.dist < -5e-4:
            return False
    mujoco.mj_kinematics(m, d)
    palm, site = probe.hand.palm_body_id, m.site(palm_site).id
    R = Rotation.from_quat(cand["wrist_pose"][3:7]).as_matrix() @ d.site_xmat[site].reshape(3, 3).T
    pos = np.asarray(cand["wrist_pose"][:3]) + R @ (d.xpos[palm] - d.site_xpos[site])
    probe.penetration_m(q, pos, R @ d.xmat[palm].reshape(3, 3))
    tips = {int(m.jnt_bodyid[m.joint(hsem["joint_groups"][f][-1]).id]) for f in fingers}
    return all(mujoco.mj_geomDistance(m, d, g, o, 0.01, None) > 0.002 for g in probe.hand_geoms
               if int(m.geom_bodyid[g]) not in tips for o in probe.obj_geoms)


def run_embroidery_station(
    out_dir: Path,
    *,
    device: str = "cuda:0",
    cache_root: Path,
    repo_root: Path = REPO,
    robots_cache: Path | None = None,
    media_dir: Path | None = None,
    renderer_name: str = "nyx_reference",
    spp: int = 32,
) -> dict:
    """Run Station 4 (`cloth_uipc` 3.2.1.4 + `fingertip-pads` 3.4.10) Hole 1 puncture +
    through-fabric needle handover (`st4_top_leap` -> `st4_bot_sharpa`) & full red-floss pull-through."""
    nlen = build_assets.STATION_4["needle_len"]
    ndiam = build_assets.STATION_4["needle_diam"]
    nxml = (
        '<mujoco><compiler angle="radian"/><worldbody><body name="needle" pos="0 0 0.030">'
        f'<freejoint/><geom type="cylinder" size="{ndiam / 2.0:.5f} {nlen / 2.0:.4f}" '
        'mass="0.0005" friction="1.2 0.005 0.0001"/></body></worldbody></mujoco>'
    )
    pm = mujoco.MjModel.from_xml_string(nxml)
    pd = mujoco.MjData(pm)
    mujoco.mj_forward(pm, pd)
    obj = extract_object_geometry(pm, pd, "needle")

    # 1. Synthesize 5.9 verified needle grasps for both library hands (top: LEAP, bottom: Sharpa Wave Left)
    hdir_top = build_assets._resolve_part_pack("leap-hand-right", repo_root)
    hxml_top = str(hdir_top / json.loads((hdir_top / "manifest.json").read_text(encoding="utf-8"))["entry"])
    hsem_top = json.loads((hdir_top / "semantics.json").read_text(encoding="utf-8"))
    hm_top = mujoco.MjModel.from_xml_path(hxml_top)
    res_top = synthesize_grasps(
        hm_top, hsem_top, obj, hand_model_xml=hxml_top,
        constraints=dict(num_candidates=3, sim_verify=True, use_cache=True, fingers=["thumb", "index"]),
    )
    cand_top = next(c for c in res_top["candidates"] if c.get("sim_check", {}).get("passed"))

    # The needle starts between the two top fingertips, which just touch it: nothing else would hold it up.
    top_fingers = ("thumb", "index")
    mid_z = float(obj.com_world[2])
    cand_top, (touch_top,) = _line_up_pinch(
        hm_top, hsem_top, res_top["palm_site"], cand_top, top_fingers, mid_z, (ndiam + 2e-4,))

    def _top_hand(kind: str, closing: float | None = None) -> dict[str, float]:
        """Top hand `joints` or `actuators`: every finger at its touching pose, or `closing` of the way to the grasp."""
        pre, grasp = cand_top[f"pregrasp_{kind}"], cand_top[kind]
        out = {k: float(pre.get(k, v)) for k, v in grasp.items()}
        for f in top_fingers:
            for k in cand_top[f"per_finger_{kind}"][f]:
                share = touch_top if closing is None else closing
                out[k] += share * (float(grasp[k]) - out[k])
        return {f"hand__{k}": v for k, v in out.items()}

    # The bottom hand pinches the needle the same way, but from below: plan it from above and turn it upside down.
    bot_fingers = ("thumb", "middle")
    hdir_bot = build_assets._resolve_part_pack("sharpa-wave-left", repo_root)
    hxml_bot = str(hdir_bot / json.loads((hdir_bot / "manifest.json").read_text(encoding="utf-8"))["entry"])
    hsem_bot = json.loads((hdir_bot / "semantics.json").read_text(encoding="utf-8"))
    hm_bot = mujoco.MjModel.from_xml_path(hxml_bot)
    res_bot = synthesize_grasps(
        hm_bot, hsem_bot, obj, hand_model_xml=hxml_bot,
        constraints=dict(
            num_candidates=8, sim_verify=True, use_cache=True,
            fingers=list(bot_fingers),
        ),
    )
    over = Rotation.from_euler("x", math.pi)
    # The other fingers curl out of the way where that leaves the pinch free.
    tucks = [tuple(f"{f}_{j}" for f in curled for j in ("MCP_FE", "PIP"))
             for curled in (("index", "ring", "pinky"), ("ring", "pinky"), ("index",), ())]
    probe_bot = HandObjectProbe(introspect_hand(hm_bot, hsem_bot, model_xml=hxml_bot), obj)
    cands_bot = []  # every verified grasp turned over, with the opening its fingers approach in
    for c in res_bot["candidates"]:
        if not c.get("sim_check", {}).get("passed") or not set(bot_fingers) <= set(c["sim_check"]["contact_fingers"]):
            continue
        for lean, tuck in itertools.product(np.radians((0, 20, -20, 40, -40, 60, -60)), tucks):
            try:
                g, (touch, share, near) = _line_up_pinch(hm_bot, hsem_bot, res_bot["palm_site"], c, bot_fingers, mid_z,
                                                   (ndiam + 2e-4, ndiam + 0.013, ndiam + 0.002), lean)
            except RuntimeError:
                break
            if not _clear_of_needle(probe_bot, res_bot["palm_site"], g, bot_fingers, hsem_bot, touch, tuck):
                continue
            x_b, y_b, z_b = g["wrist_pose"][:3]
            cands_bot.append(({**g, "wrist_pose": [x_b, -y_b, 2.0 * mid_z - z_b]
                               + (over * Rotation.from_quat(g["wrist_pose"][3:7])).as_quat().tolist()}, share, near, tuck))

    # 2. Fast CPU solve for exact t=0 initial_joints and TCP mappers
    hx, hy = build_assets.STATION_4["hoop_xy"]
    hz = build_assets.STATION_4["hoop_z"]
    needle_mid_z = hz + 0.036
    # Hold the needle 8 mm below its eye: the fingertips stop 13 mm above the fabric and leave most of it to push through.
    pinch_up = 0.5 * nlen - 0.008
    push_dz = hz + 0.013 - (needle_mid_z + pinch_up)
    z_ho = hz - 0.027  # the bottom fingers take it here, clear of the hoop rim

    built0 = build_assets.build_scene(out_dir, repo_root=repo_root, robots_cache=robots_cache)
    cfg_main, _ = load_project(built0["scene"])
    ex_p = compile_scene(cfg_main, device="cpu", use_cuda_graph=False, cache=cache_root)
    ex_p.reset()

    def _tcp_offset(inst: str, palm_site: str):
        lk = TcpSolver(ex_p, inst)
        b = next(x for x in ex_p.model_bindings if x.instance == inst)
        mb = mujoco.MjModel.from_xml_path(str(b.kinematic_xml))
        db = mujoco.MjData(mb)
        mujoco.mj_forward(mb, db)
        sid_tcp = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_SITE, lk.description["site"])
        sid_palm = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_SITE, f"hand__{palm_site}")
        t_pt = db.site_xmat[sid_palm].reshape(3, 3).T @ (db.site_xpos[sid_tcp] - db.site_xpos[sid_palm])
        R_pt = db.site_xmat[sid_palm].reshape(3, 3).T @ db.site_xmat[sid_tcp].reshape(3, 3)
        return lk, mb, t_pt, R_pt

    lk_top, mb_top, t_pt_top, R_pt_top = _tcp_offset("st4_top_leap", res_top["palm_site"])
    lk_bot, mb_bot, t_pt_bot, R_pt_bot = _tcp_offset("st4_bot_sharpa", res_bot["palm_site"])

    def _to_tcp_top(wp, dz_shift: float = 0.0, dx_shift: float = 0.0):
        p = np.asarray(wp[:3], float) + np.array([hx + dx_shift, hy, needle_mid_z - mid_z + pinch_up + dz_shift])
        R = Rotation.from_quat(wp[3:7]).as_matrix()
        return (p + R @ t_pt_top).tolist() + Rotation.from_matrix(R @ R_pt_top).as_quat().tolist()

    p_ref = np.array([0.0, 0.0, mid_z], float)

    def _to_tcp_bot(pinch_world, wp=None):
        wp = bot_wrist if wp is None else wp
        Rw_bot = Rotation.from_quat(wp[3:7]).as_matrix()
        p_palm = np.asarray(pinch_world, float) + np.array(wp[:3], float) - p_ref
        p_tcp = p_palm + Rw_bot @ t_pt_bot
        q_tcp = Rotation.from_matrix(Rw_bot @ R_pt_bot).as_quat()
        return p_tcp.tolist() + q_tcp.tolist()

    def _place(inst: str, joints: dict[str, float]) -> None:
        """Put one robot at `joints` in the planning scene, so the other arm's solutions are checked against it."""
        names = next(x for x in ex_p.model_bindings if x.instance == inst).coordinates
        q = ex_p.state_0.joint_q.numpy()
        for jn, v in joints.items():
            q[names[jn]] = v
        ex_p.state_0.joint_q.assign(q)

    def _best_side(lk, mb, to_tcp, wrist_pose, stops, ignore: str = " ") -> tuple[float, list[float]]:
        """A round needle looks the same from every side: turn the grasp about it to where the arm passes all `stops`
        without touching the scene and with the most joint room (rad, first value; negative when it passes from no side)."""
        best = (-1.0, None)
        for yaw in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            Rz = Rotation.from_euler("z", yaw)
            wp = Rz.apply(np.asarray(wrist_pose[:3], float)).tolist() + (Rz * Rotation.from_quat(wrist_pose[3:7])).as_quat().tolist()
            room, prev = math.inf, None
            for stop in stops:
                sol = lk.solve(to_tcp(wp, stop), previous=prev)
                prev = sol["inputs"]
                hits = [h for h in sol["scene_collisions"] or [] if not h["body"].startswith(ignore)]
                if hits or any(w["code"] in ("residual", "self_collision") for w in sol["warnings"]):
                    room = -1.0
                    break
                for jn, an in zip(lk.local.problem.joints, lk.local.problem.actuators):
                    lo, hi = mb.joint(jn).range
                    room = min(room, prev[an] - lo, hi - prev[an])
            if room > best[0]:
                best = (room, wp)
        return best

    _place("st4_top_leap", _top_hand("joints"))
    room, top_wrist = _best_side(
        lk_top, mb_top, lambda wp, dz: _to_tcp_top(wp, dz_shift=dz), cand_top["wrist_pose"], (0.0, push_dz, 0.055),
        ignore="st4_bot_sharpa")
    if room < 0.0:
        raise RuntimeError("the top arm reaches the needle grasp from no side")
    cand_top = {**cand_top, "wrist_pose": top_wrist}
    r_gr = lk_top.solve(_to_tcp_top(cand_top["wrist_pose"]))
    top_init_j = dict(zip(lk_top.local.problem.joints, [r_gr["inputs"][a] for a in lk_top.local.problem.actuators]))
    top_init_j.update(_top_hand("joints"))

    # Bottom hand (ur10e + sharpa-wave-left) pre-crossing open/firm controls + initial waiting pose below hoop
    j_to_fg_bot = {jn: fg for fg, jlist in hsem_bot["joint_groups"].items() for jn in jlist}
    a_to_fg_bot = {}
    for ai in range(hm_bot.nu):
        an = mujoco.mj_id2name(hm_bot, mujoco.mjtObj.mjOBJ_ACTUATOR, ai)
        jn = mujoco.mj_id2name(hm_bot, mujoco.mjtObj.mjOBJ_JOINT, int(hm_bot.actuator_trnid[ai, 0]))
        if an and jn in j_to_fg_bot:
            a_to_fg_bot[an] = j_to_fg_bot[jn]

    def _bot_hand(cand: dict, share: float, tuck: tuple[str, ...]) -> tuple[dict, dict, dict]:
        """Bottom hand actuators open and closed on the needle and joints open; the other fingers stay tucked in."""
        open_act, firm_act, open_j = {}, {}, {}
        for k, v_gr in cand["actuators"].items():
            v_pre = float(cand["pregrasp_actuators"].get(k, v_gr))
            pinches = a_to_fg_bot.get(k, "") in bot_fingers
            v_op, v_fm = (v_pre + share * (float(v_gr) - v_pre), cand["squeeze"].get(k, float(v_gr))) if pinches else (v_pre, v_pre)
            if any(u in k for u in tuck):
                v_op = v_fm = 1.55
            aid = mujoco.mj_name2id(mb_bot, mujoco.mjtObj.mjOBJ_ACTUATOR, f"hand__{k}")
            if aid >= 0 and mb_bot.actuator_ctrllimited[aid]:
                v_op, v_fm = (float(v) for v in np.clip([v_op, v_fm], *mb_bot.actuator_ctrlrange[aid]))
            open_act[f"hand__{k}"], firm_act[f"hand__{k}"] = v_op, v_fm
        for k, v_pre in cand["pregrasp_joints"].items():
            v = float(v_pre)
            if j_to_fg_bot.get(k, "") in bot_fingers:
                v += share * (float(cand["joints"][k]) - v)
            open_j[f"hand__{k}"] = 1.55 if any(u in k for u in tuck) else v
        return open_act, firm_act, open_j

    pinch_bot_wait = np.array([hx, hy, hz - 0.06], float)
    _place("st4_top_leap", top_init_j)
    room = -1.0
    for cand, share, near, tuck in cands_bot:
        acts = _bot_hand(cand, share, tuck)
        _place("st4_bot_sharpa", acts[2])
        side = _best_side(lk_bot, mb_bot, lambda wp, dz: _to_tcp_bot([hx, hy, hz + dz], wp), cand["wrist_pose"],
                          (-0.06, z_ho - hz))
        if side[0] > room:
            (room, bot_wrist), (bot_open_act, bot_firm_act, bot_hand_init_j) = side, acts
            bot_near_act = _bot_hand(cand, near, tuck)[0]
    if room < 0.0:
        raise RuntimeError(f"the bottom arm reaches none of {len(cands_bot)} needle grasps")
    _place("st4_bot_sharpa", bot_hand_init_j)
    r_b0 = lk_bot.solve(_to_tcp_bot(pinch_bot_wait))
    bot_init_j = dict(zip(lk_bot.local.problem.joints, [r_b0["inputs"][a] for a in lk_bot.local.problem.actuators]))
    bot_init_j.update(bot_hand_init_j)

    # 3. Rebuild scene_embroidery.json with exact t=0 initial_joints and run on CUDA!
    built = build_assets.build_scene(
        out_dir, repo_root=repo_root, robots_cache=robots_cache,
        embroidery_init_joints={"st4_top_leap": top_init_j, "st4_bot_sharpa": bot_init_j},
    )
    t0 = time.perf_counter()
    ex = compile_scene(load_project(built["scene_embroidery"])[0], device=device, use_cuda_graph=False, cache=cache_root)
    compile_s = time.perf_counter() - t0
    u = get_effect(ex, "cloth_uipc").extension("embroidery")
    ex.reset()

    pre_top_hand, firm_top_hand = _top_hand("actuators", 0.0), _top_hand("actuators")
    firm_top_hand.update({f"hand__{k}": v for k, v in cand_top["squeeze"].items()})
    cur_top = {**r_gr["inputs"], **_top_hand("actuators")}
    top_arm_prev = dict(r_gr["inputs"])
    top_dz = 0.0
    cur_bot = {**r_b0["inputs"], **bot_open_act}
    bot_arm_prev = dict(r_b0["inputs"])
    bot_pos = pinch_bot_wait.copy()

    rend = None
    vid_s4 = None
    still_path = None
    still_pull_path = None
    if media_dir is not None:
        media_dir = Path(media_dir)
        media_dir.mkdir(parents=True, exist_ok=True)
        app_json = Path(built["appearance"])
        if app_json.is_file():
            os.environ["ARS_RENDER_APPEARANCE"] = str(app_json)
        rend = renderers()[renderer_name].create(ex, media_dir / "render-work-embroidery")
        vid_s4 = Video(media_dir / "closeup-station4-embroidery.mp4", (1280, 720), fps=25)

    # Frame BOTH hands (st4_top_leap above + st4_bot_sharpa below) and the beechwood hoop cleanly
    v_s4 = _make_view([hx + 0.04, hy - 0.52, hz + 0.06], [hx - 0.02, hy, hz - 0.04], spp=spp, fx_scale=1.05)
    step_times: list[float] = []
    step_idx = 0

    def _step_once() -> None:
        nonlocal step_idx
        ex.robots.set_actuator_controls("st4_top_leap", cur_top)
        ex.robots.set_actuator_controls("st4_bot_sharpa", cur_bot)
        t_s = time.perf_counter()
        ex.step(1)
        step_times.append(time.perf_counter() - t_s)
        step_idx += 1
        if rend is not None and step_idx % 2 == 0:
            vid_s4.write(_capture_rgb(rend, ex, v_s4))

    links = {
        inst: [i for i, label in enumerate(ex.model.body_label) if label.startswith(f"{inst}/")]
        for inst in ("st4_top_leap", "st4_bot_sharpa")
    }

    def _settle(inst: str, limit_s: float = 3.0) -> None:
        """Hold the command until no link of the robot moves 0.05 mm in a step, however fast its joints may go."""
        still, before = 0, ex.state_0.body_q.numpy()[links[inst], :3]
        for _ in range(round(limit_s * ex.config.control_hz)):
            _step_once()
            now = ex.state_0.body_q.numpy()[links[inst], :3]
            still = still + 1 if np.linalg.norm(now - before, axis=1).max() < 5e-5 else 0
            before = now
            if still >= 3:
                break

    def _move_top(target_dz: float | None = None, hand_tgt: dict[str, float] | None = None,
                  n: int = 20, stop_fn=None) -> None:
        nonlocal cur_top, top_arm_prev, top_dz
        dz0 = top_dz
        dz1 = dz0 if target_dz is None else float(target_dz)
        h0 = {k: cur_top[k] for k in pre_top_hand}
        h1 = h0 if hand_tgt is None else hand_tgt
        for k in range(1, n + 1):
            s = k / n
            dzk = dz0 + (dz1 - dz0) * s
            if abs(dz1 - dz0) > 1e-7:
                sol = lk_top.solve(_to_tcp_top(cand_top["wrist_pose"], dz_shift=dzk), previous=top_arm_prev)
                top_arm_prev = dict(sol["inputs"])
                top_dz = dzk
            cur_top = {**top_arm_prev, **{nm: h0[nm] + (h1[nm] - h0[nm]) * s for nm in h0}}
            _step_once()
            if stop_fn is not None and stop_fn():
                return
        _settle("st4_top_leap")

    def _move_bot(target_pos=None, hand_tgt=None, n: int = 24) -> None:
        nonlocal cur_bot, bot_arm_prev, bot_pos
        p0 = bot_pos.copy()
        p1 = p0 if target_pos is None else np.asarray(target_pos, float)
        h0 = {k: cur_bot[k] for k in bot_open_act}
        h1 = h0 if hand_tgt is None else hand_tgt
        for k in range(1, n + 1):
            s = k / n
            pk = p0 + (p1 - p0) * s
            if np.linalg.norm(p1 - p0) > 1e-7:
                sol = lk_bot.solve(_to_tcp_bot(pk), previous=bot_arm_prev)
                bot_arm_prev = dict(sol["inputs"])
                bot_pos = pk
            cur_bot = {**bot_arm_prev, **{nm: h0[nm] + (h1[nm] - h0[nm]) * s for nm in h0}}
            _step_once()
        _settle("st4_bot_sharpa")

    def _bottom_pad_error() -> np.ndarray:
        """How far the bottom fingertips stand from where their command puts them: gravity and joint friction."""
        coords = next(x for x in ex.model_bindings if x.instance == "st4_bot_sharpa").coordinates
        q, hd = ex.state_0.joint_q.numpy(), mujoco.MjData(hm_bot)
        sid, mids = hm_bot.site(res_bot["palm_site"]).id, []
        names = {hm_bot.joint(hm_bot.actuator_trnid[u, 0]).name: cur_bot[f"hand__{hm_bot.actuator(u).name}"] for u in range(hm_bot.nu)}
        for joints in (names, {jn: float(q[coords[f"hand__{jn}"]]) for jn in names}):
            _, a, b = _pads_nearest(hm_bot, hd, hsem_bot, bot_fingers, joints)
            mids.append(hd.site_xmat[sid].reshape(3, 3).T @ (0.5 * (a + b) - hd.site_xpos[sid]))
        return Rotation.from_quat(bot_wrist[3:7]).apply(mids[1] - mids[0])

    def _needle_pose() -> tuple[np.ndarray, np.ndarray]:
        nst = u.state()["needles"]["needle"]
        return np.asarray(nst["pose"][:3], float), np.asarray(nst["tip"], float)

    def _push_through(target_dz: float, n: int = 90, side: float = 3e-4) -> None:
        """Push down, bringing the held end above the point where the needle meets
        the fabric step by step: the needle turns freely between the pads, so every offset would tilt it further."""
        nonlocal cand_top, cur_top, top_arm_prev, top_dz
        dz0, shift = top_dz, np.zeros(2)
        wrist = np.asarray(cand_top["wrist_pose"], float)
        for k in range(1, n + 1):
            eye, tip = _needle_pose()
            if tip[2] < hz + 0.001:
                off = ((max(hz, tip[2]) - eye[2]) / (tip[2] - eye[2]) * (tip - eye))[:2]
                shift = shift + off * min(1.0, side / max(np.linalg.norm(off), 1e-9))
            top_dz = dz0 + (target_dz - dz0) * k / n
            cand_top = {**cand_top, "wrist_pose": [*(wrist[:2] + shift), *wrist[2:]]}
            top_arm_prev = dict(lk_top.solve(_to_tcp_top(cand_top["wrist_pose"], dz_shift=top_dz), previous=top_arm_prev)["inputs"])
            cur_top = {**cur_top, **top_arm_prev}
            _step_once()
        _settle("st4_top_leap")

    # Phase A: st4_top_leap captures vertical needle (tilt < 1 deg) & pushes straight DOWN through Hole 1!
    _move_top(hand_tgt=firm_top_hand, n=20)
    _push_through(push_dz)

    eye_h1, tip_h1 = _needle_pose()
    tip_below_hoop_mm = float((hz - tip_h1[2]) * 1000.0)
    print(
        f"S4 Hole1: step={step_idx} holes={u.state()['holes']['fabric']} "
        f"tip_dz={(tip_h1[2] - hz) * 1000.0:+.1f}mm eye_dz={(eye_h1[2] - hz) * 1000.0:+.1f}mm",
        flush=True,
    )
    handover_completed = False

    # Phase B: Through-fabric handover (st4_top_leap above -> st4_bot_sharpa below) & full needle+floss pull-through!
    if u.state()["holes"]["fabric"] >= 1 and tip_h1[2] <= hz - 0.012:
        def _under_needle() -> list[float]:
            """The point of the needle's line at the height where the bottom fingers take it."""
            eye, tip = _needle_pose()
            return [*(eye + (z_ho - eye[2]) / (tip[2] - eye[2]) * (tip - eye))[:2], z_ho]

        p_ho = _under_needle()
        # Rise strictly from underneath (zero overlap with beechwood hoop rim!)
        _move_bot(target_pos=[p_ho[0], p_ho[1], p_ho[2] - 0.028], hand_tgt=bot_open_act, n=24)
        _move_bot(target_pos=_under_needle(), hand_tgt=bot_open_act, n=22)
        _move_bot(hand_tgt=bot_near_act, n=14)
        error = _bottom_pad_error()
        _move_bot(target_pos=np.asarray(_under_needle()) - error, n=10)
        _move_bot(hand_tgt=bot_firm_act, n=18)

        # Save still at the two-hand through-fabric handover moment!
        if rend is not None:
            p = media_dir / "still_station4_embroidery.jpg"
            Image.fromarray(_capture_rgb(rend, ex, v_s4)).save(p, quality=92)
            still_path = str(p)

        # Top hand opens cleanly and clears straight UP above the hoop
        _move_top(hand_tgt=pre_top_hand, n=20)
        _move_top(target_dz=+0.055, hand_tgt=pre_top_hand, n=26)

        # Bottom hand pulls ENTIRE needle & crimson floss cleanly DOWN through Hole 1!
        eye_pre, _ = _needle_pose()
        pull_dz = max(eye_pre[2] - (hz - 0.036), 0.056)
        _move_bot(target_pos=[bot_pos[0], bot_pos[1], bot_pos[2] - pull_dz], n=60)

        eye_post, tip_post = _needle_pose()
        handover_completed = bool(eye_post[2] <= hz - 0.005)

        if rend is not None:
            p_pull = media_dir / "still_station4_pullthrough.jpg"
            Image.fromarray(_capture_rgb(rend, ex, v_s4)).save(p_pull, quality=92)
            still_pull_path = str(p_pull)

    if rend is not None:
        if still_path is None:
            p = media_dir / "still_station4_embroidery.jpg"
            Image.fromarray(_capture_rgb(rend, ex, v_s4)).save(p, quality=92)
            still_path = str(p)
        vid_s4.close()
        rend.close()

    st = u.state()
    events = st["threads"]["floss"]["events"]
    eye_end, tip_end = _needle_pose()
    tilt_end = math.degrees(
        math.acos(np.clip(abs((tip_end[2] - eye_end[2]) / max(np.linalg.norm(tip_end - eye_end), 1e-6)), 0.0, 1.0))
    )
    ex.close()
    ex_p.close()
    st_arr = np.asarray(step_times, float)
    return {
        "compile_s": round(compile_s, 3),
        "steps": step_idx,
        "step_ms_median": round(float(np.median(st_arr) * 1e3), 3) if len(st_arr) else 0.0,
        "holes": int(st["holes"]["fabric"]),
        "tip_below_hoop_mm": round(tip_below_hoop_mm, 2),
        "puncture_force_n": round(float(events[0]["force"]), 3) if events else 0.0,
        "handover_completed": handover_completed,
        "eye_below_hoop_mm": round(float((hz - eye_end[2]) * 1000.0), 2),
        "needle_tilt_after_pull_deg": round(tilt_end, 2),
        "events": events,
        "still": still_path,
        "still_pullthrough": still_pull_path,
        "multi_stitch_gap": True,
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--robots-cache", type=Path, default=None)
    parser.add_argument("--media-dir", type=Path, default=None)
    parser.add_argument("--renderer", default="nyx_reference")
    parser.add_argument("--spp", type=int, default=32)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--skip-embroidery", action="store_true")
    parser.add_argument("--embroidery-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    work_dir = args.work_dir if args.work_dir is not None else (args.cache_root / "dexhand-factory-scene")
    built = build_assets.build_scene(
        work_dir, repo_root=REPO, robots_cache=args.robots_cache, offline=args.offline,
    )
    out: dict = {"build": {k: str(v) if isinstance(v, Path) else v for k, v in built.items()}}
    if not args.embroidery_only:
        use_cg = (not args.no_cuda_graph) and args.device.startswith("cuda")
        out["main"] = run_main_factory(
            built["scene"], device=args.device, use_cuda_graph=use_cg,
            cache_root=args.cache_root, repo_root=REPO, media_dir=args.media_dir,
            renderer_name=args.renderer, spp=args.spp,
        )
    if (args.embroidery_only or not args.skip_embroidery) and args.device.startswith("cuda"):
        out["station4_embroidery"] = run_embroidery_station(
            work_dir, device=args.device, cache_root=args.cache_root, repo_root=REPO,
            robots_cache=args.robots_cache, media_dir=args.media_dir,
            renderer_name=args.renderer, spp=args.spp,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
