"""Run crisp, aligned origami paper folds using ARS framework cloth_uipc, Panda, and 4-DOF brass straightedge.

Demonstrates three folds (all contact+friction only, no welding or pinning):
  1. Fold in half (u = 0.50, valley, 2 layers, flat & aligned);
  2. Fold into quarters (v = 0.50 on top of Fold 1, 4 layers, flat & aligned), plus checkpoint/recover proof;
  3. Valley + mountain Z-fold (u = 1/3 valley, u = 2/3 mountain, 3 layers, flat & aligned).

Usage (CUDA required):
  python examples/soft-goods/origami/run.py --out <dir> [--sequence all|half_quarter|zfold] [--render]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scene import TOP, build_scene, fold_goals


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


# Right-handed hand frames (det = +1; hand Z = approach axis, hand Y = finger-opening axis along +-Z):
def H_posX(deg: float) -> np.ndarray:
    base = np.column_stack(([0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]))
    return _rot_y(-deg) @ base


def H_negX(deg: float) -> np.ndarray:
    base = np.column_stack(([0., 1., 0.], [0., 0., 1.], [1., 0., 0.]))
    return _rot_y(deg) @ base


def H_posY(deg: float) -> np.ndarray:
    base = np.column_stack(([1., 0., 0.], [0., 0., 1.], [0., -1., 0.]))
    return _rot_x(deg) @ base


def H_dir(dir_out: np.ndarray, deg: float, *, roll_flip: bool = False) -> np.ndarray:
    """Right-handed hand frame aligned to arbitrary horizontal outward overhang direction `dir_out` (ox, oy):
    at deg=0 approaches -dir_out with jaws opening along +-Z; tilts 1:1 over the fold line up to deg.
    `roll_flip=True` rotates 180 deg around hand approach Z (symmetric parallel jaw) to keep wrist away from limits."""
    theta_deg = math.degrees(math.atan2(float(dir_out[1]), float(dir_out[0])))
    R = _rot_z(theta_deg) @ H_posX(deg)
    return (R @ _rot_z(180.0)) if roll_flip else R


def _plan_live_arc(solve_wp_live, prefix: str, p_edge: np.ndarray, p_hinge: np.ndarray, p_target: np.ndarray,
                   d_out: np.ndarray, *, bite: float, z_grasp: float, z_arc_base: float, z_place: float,
                   pre_clear: float = 0.055, pull_clear: float = 0.048,
                   arc_degs: tuple[int, ...] = (25, 50, 75, 100, 125, 145, 160, 168),
                   flips: tuple[bool, ...] = (False, True), r_shorten: float = 0.007) -> dict:
    """Plan a continuous-branch IK trajectory for a live fold arc, auto-selecting `roll_flip` for minimum joint jump."""
    p_grasp_xy = p_edge[:2] - bite * d_out
    p_place_xy = p_target[:2] + bite * d_out
    R = float(np.linalg.norm(p_grasp_xy - p_hinge[:2]))
    pre_xy = p_edge[:2] + pre_clear * d_out
    pull_xy = p_target[:2] - pull_clear * d_out
    end_deg = float(arc_degs[-1])

    best_w, best_jump, best_flip = None, float('inf'), False
    q_seeds = [
        None,
        dict(actuator1=-0.8, actuator2=0.2, actuator3=-0.3, actuator4=-2.0, actuator5=0.2, actuator6=2.1, actuator7=0.8),
        dict(actuator1=-1.5, actuator2=0.3, actuator3=0.4, actuator4=-1.9, actuator5=-0.3, actuator6=2.2, actuator7=1.6),
    ]
    for flip in flips:
      for q_seed in q_seeds:
        if q_seed is not None and best_jump < 1.05:
            break
        try:
            w = {}
            w['pre_hi'] = solve_wp_live(f'{prefix}_pre_hi', [pre_xy[0], pre_xy[1], TOP + 0.125], H_dir(d_out, 0.0, roll_flip=flip), previous=q_seed)
            w['pre'] = solve_wp_live(f'{prefix}_pre', [pre_xy[0], pre_xy[1], z_grasp + 0.001], H_dir(d_out, 0.0, roll_flip=flip), previous=w['pre_hi'])
            w['grasp'] = solve_wp_live(f'{prefix}_grasp', [p_grasp_xy[0], p_grasp_xy[1], z_grasp], H_dir(d_out, 0.0, roll_flip=flip), previous=w['pre'])
            # Lift straight up +26 mm outside the table edge so the lower finger clears the table lip before sweeping inward!
            w['lift0'] = solve_wp_live(f'{prefix}_lift0', [p_grasp_xy[0], p_grasp_xy[1], TOP + 0.026], H_dir(d_out, 12.0, roll_flip=flip), previous=w['grasp'])
            # Shorten arc radius while folding over the clamped 8 mm-tall straightedge
            # so inextensible (K = 22.5 kN/m) paper stays gently arched instead of stretching taut.
            R_arc = max(0.030, R - r_shorten)
            prev = w['lift0']
            for deg in arc_degs:
                rad = math.radians(deg)
                r_use = R_arc if deg <= 145 else (R - 0.003)
                xy = p_hinge[:2] + (r_use * math.cos(rad)) * d_out
                w[f'a{deg}'] = solve_wp_live(
                    f'{prefix}_a{deg}', [xy[0], xy[1], z_arc_base + r_use * math.sin(rad)],
                    H_dir(d_out, float(deg), roll_flip=flip), previous=prev,
                )
                prev = w[f'a{deg}']
            w['place'] = solve_wp_live(f'{prefix}_place', [p_place_xy[0], p_place_xy[1], z_place], H_dir(d_out, end_deg, roll_flip=flip), previous=prev)
            w['open'] = solve_wp_live(f'{prefix}_open', [p_place_xy[0], p_place_xy[1], z_place + 0.010], H_dir(d_out, end_deg, roll_flip=flip), previous=w['place'])
            w['pull'] = solve_wp_live(f'{prefix}_pull', [pull_xy[0], pull_xy[1], z_place + 0.012], H_dir(d_out, end_deg, roll_flip=flip), previous=w['open'])
            w['lift'] = solve_wp_live(f'{prefix}_lift', [pull_xy[0], pull_xy[1], TOP + 0.155], H_dir(d_out, 120.0, roll_flip=flip), previous=w['pull'])
            seq = [w['pre_hi'], w['pre'], w['grasp'], w['lift0'], *[w[f'a{d}'] for d in arc_degs], w['place'], w['open'], w['pull'], w['lift']]
            mj = max(max(abs(b[k] - a[k]) for k in a) for a, b in zip(seq, seq[1:]))
            if mj < best_jump:
                best_w, best_jump, best_flip = w, mj, flip
        except RuntimeError:
            continue
    if best_w is None:
        raise RuntimeError(f'No continuous IK branch found for {prefix}')
    print(f'  [{prefix}_ik] roll_flip={best_flip} max_jump={best_jump:.3f}rad R={R:.4f}m', flush=True)
    return best_w


def _sample_uv(pts: np.ndarray, uv: np.ndarray, targets_uv: list[tuple[float, float]]) -> np.ndarray:
    """Average live 3D world position of the vertices nearest to each (u, v) target."""
    out = []
    for tu, tv in targets_uv:
        d2 = (uv[:, 0] - tu) ** 2 + (uv[:, 1] - tv) ** 2
        out.append(pts[int(np.argmin(d2))])
    return np.mean(out, axis=0)


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _live_fold_frame(u, edge_uvs, hinge_uvs, target_uvs):
    """Return live world geometry `(p_edge, p_hinge, p_target, dir_out, bar_yaw)` for a fold step."""
    pts = u.cloth_positions('paper')
    uv = u.cloth_rest_uv[0]
    p_edge = _sample_uv(pts, uv, edge_uvs)
    p_hinge = _sample_uv(pts, uv, hinge_uvs)
    p_target = _sample_uv(pts, uv, target_uvs)
    vec = (p_edge - p_hinge)[:2]
    dir_out = vec / max(float(np.linalg.norm(vec)), 1e-9)
    # Straightedge bar long axis is local X; align it along crease direction (-oy, ox).
    bar_yaw = _wrap_angle(math.atan2(float(dir_out[0]), float(-dir_out[1])))
    return p_edge, p_hinge, p_target, dir_out, bar_yaw


def _encode_video(frames_dir: Path, video_path: Path, fps: int = 30):
    import av
    from PIL import Image
    pngs = sorted(frames_dir.glob('frame_*.png'))
    if not pngs:
        return
    video_path.parent.mkdir(parents=True, exist_ok=True)
    first = np.asarray(Image.open(pngs[0]).convert('RGB'))
    with av.open(str(video_path), mode='w') as container:
        stream = container.add_stream('libx264', rate=fps)
        stream.width, stream.height = int(first.shape[1]), int(first.shape[0])
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '18'}
        for png in pngs:
            arr = np.asarray(Image.open(png).convert('RGB'))
            frame = av.VideoFrame.from_ndarray(arr, format='rgb24')
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    print(f'Encoded video ({len(pngs)} frames): {video_path}', flush=True)


def _make_ik_solver(ep_dir: Path, ctx):
    from scipy.spatial.transform import Rotation
    from ars.base.project.loading import load_project
    from ars.world.robots.tcp import TcpSolver
    from ars.world.scene.compiler import compile_scene

    panda_manifest = REPO_ROOT / 'content/robots/arms/franka-panda/manifest.json'
    menagerie = REPO_ROOT / 'third_party/mujoco_menagerie'
    seed_robot = dict(name='arm', pack=str(panda_manifest),
                      source_root=str(menagerie), position=[0.38, 0.44, 0.55])
    seed_dir = ep_dir / 'ik_seed'
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / 'scene.json').write_text(json.dumps(dict(
        schema_version=1, bodies=[], solver='mujoco', robots=[seed_robot], control_hz=120, substeps=4, ground_height=0.0,
    )), encoding='utf-8')
    seed = compile_scene(load_project(seed_dir / 'scene.json')[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
    ik = TcpSolver(seed, 'arm')
    joints_map = dict(zip(ik.local.problem.joints, ik.local.problem.actuators))
    arm_acts = list(joints_map.values())

    def solve_wp(name: str, pos, R_hand: np.ndarray, *, previous: dict | None = None, tol: float = 0.005) -> dict:
        quat = Rotation.from_matrix(R_hand).as_quat().tolist()
        res = ik.solve([*pos, *quat], previous=previous)
        if res.get('status') != 'ok' and res.get('position_error_m', 1.0) > tol:
            res = ik.solve([*pos, *quat], previous=None)
        if res.get('status') != 'ok' and res.get('position_error_m', 1.0) > tol:
            raise RuntimeError(f'IK failed for {name} at {pos}: {res}')
        return {k: float(v) for k, v in res['inputs'].items()}

    return arm_acts, joints_map, solve_wp, seed


def _run_episode(tag: str, *, out_dir: Path, size: float, cells: int, gsm: float, plastic: bool,
                 render: bool, render_every: int, camera_eye, camera_target, video_path: Path | None,
                 stills_dir: Path | None, ctx, sequence_fn):
    from ars.app.runtime.observe.cloth_state import cloth_state
    from ars.base.contracts.physics.effects import effect
    from ars.base.project.loading import load_project
    from ars.base.tasks.definition import Goal
    from ars.base.tasks.goals import GoalEvaluator
    from ars.world.scene.compiler import compile_scene
    from ars.base.contracts.scene.rules import resolve

    ep_dir = out_dir / tag
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True)

    arm_acts, joints_map, solve_wp, _ik_seed = _make_ik_solver(ep_dir, ctx)

    OPEN_CTRL = 64.0
    plan = sequence_fn(solve_wp, size)
    init_q = plan['init_q']
    init_bar = plan['init_bar']

    init_j = {j: float(init_q[a]) for j, a in joints_map.items()}
    init_j.update(finger_joint1=0.010, finger_joint2=0.010)
    init_c = {**{a: float(init_q[a]) for a in arm_acts}, 'actuator8': OPEN_CTRL}

    scene_kw = plan.get('scene_kw', {})
    raw = build_scene(REPO_ROOT, ep_dir / 'packs', robot_initial_joints=init_j, robot_initial_ctrl=init_c,
                      size=size, cells=cells, gsm=gsm, plastic=plastic, presser_pose=tuple(init_bar), **scene_kw)
    scene_dir = ep_dir / 'scene'
    scene_dir.mkdir(parents=True)
    (scene_dir / 'scene.json').write_text(json.dumps(raw, indent=2), encoding='utf-8')
    cfg, _ = load_project(scene_dir / 'scene.json')
    e = compile_scene(cfg, device='cuda:0', use_cuda_graph=False, cache=ctx.cache)

    goals_raw = fold_goals(size=size)
    evals = {}
    for k, g_raw in goals_raw.items():
        g = Goal.parse(g_raw)
        g.bind(cfg)
        evals[k] = GoalEvaluator(g)

    renderer = None
    frames_dir = ep_dir / 'frames'
    view_cfg = None
    if render:
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        frames_dir.mkdir(parents=True)
        os.environ['ARS_RENDER_APPEARANCE'] = str(HERE / 'appearance.json')
        renderer = RENDERERS['nyx_fast'].create(e, ep_dir / 'nyx')
        W, H = 960, 540
        view_cfg = dict(
            width=W, height=H,
            intrinsics=dict(fx=1.55 * H, fy=1.55 * H, cx=(W - 1) / 2, cy=(H - 1) / 2),
            world_from_optical=look_at_matrix(camera_eye, camera_target).tolist(),
            options=dict(spp=32, denoise=True),
        )

    u = effect(e, 'cloth_uipc')
    labels = list(e.model.body_label)
    fingers = [resolve(labels, 'arm/left_finger'), resolve(labels, 'arm/right_finger')]
    step_times, uipc_times = [], []
    frame_idx, total_step, max_finger_force = 0, 0, 0.0
    cur_q = dict(init_q)
    bar_pos = list(init_bar)
    has_lifter = bool(scene_kw.get("include_lifter", False))
    lifter_pos = [-0.04, 0.36, -0.14, 0.0, 0.0]

    def capture_frame(name: str | None = None):
        nonlocal frame_idx
        if renderer is None:
            return
        from PIL import Image
        with e.read_state() as st:
            img = renderer.capture(st, view_cfg)[0]['color']
        arr = np.asarray(img.cpu() if hasattr(img, 'cpu') else img)[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
        if name:
            Image.fromarray(arr).save(frames_dir / f'{name}.png')
            if stills_dir is not None:
                stills_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(stills_dir / f'{name}.png')
        else:
            Image.fromarray(arr).save(frames_dir / f'frame_{frame_idx:04d}.png')
            frame_idx += 1

    def drive_q(qb, grip_val, steps, bar_target=None, lifter_target=None):
        nonlocal total_step, max_finger_force, cur_q, bar_pos, lifter_pos
        qa = dict(cur_q)
        b0 = list(bar_pos)
        b1 = list(bar_target) if bar_target is not None else list(bar_pos)
        l0 = list(lifter_pos)
        l1 = list(lifter_target) if lifter_target is not None else list(lifter_pos)
        for k in range(steps):
            s = (k + 1) / max(1, steps)
            t = s * s * (3 - 2 * s)
            cmd = {n: float(qa[n] + (qb[n] - qa[n]) * t) for n in arm_acts}
            cmd['actuator8'] = float(grip_val(s) if callable(grip_val) else grip_val)
            e.robots.set_actuator_controls('arm', cmd)
            e.robots.set_actuator_controls('presser', dict(
                act_x=float(b0[0] + (b1[0] - b0[0]) * t),
                act_y=float(b0[1] + (b1[1] - b0[1]) * t),
                act_z=float(b0[2] + (b1[2] - b0[2]) * t),
                act_yaw=float(b0[3] + (b1[3] - b0[3]) * t),
            ))
            if has_lifter:
                e.robots.set_actuator_controls('lifter', dict(
                    l_x=float(l0[0] + (l1[0] - l0[0]) * t),
                    l_y=float(l0[1] + (l1[1] - l0[1]) * t),
                    l_z=float(l0[2] + (l1[2] - l0[2]) * t),
                    l_yaw=float(l0[3] + (l1[3] - l0[3]) * t),
                    l_pitch=float(l0[4] + (l1[4] - l0[4]) * t),
                ))
            t0 = time.perf_counter()
            e.step()
            step_times.append(time.perf_counter() - t0)
            uipc_times.append(u.step_seconds)
            f_norm = float(np.linalg.norm(u.wrench[fingers, :3], axis=1).sum())
            max_finger_force = max(max_finger_force, f_norm)
            if render and (total_step % render_every == 0):
                capture_frame()
            total_step += 1
            if total_step % 50 == 0:
                print(f'  [{tag}] step={total_step} uipc={u.step_seconds*1e3:.1f}ms F={f_norm:.2f}N bar_z={b0[2]+(b1[2]-b0[2])*t:.4f}', flush=True)
        cur_q = dict(qb)
        bar_pos = list(b1)
        lifter_pos = list(l1)

    def read_phase(phase_name: str, still_name: str | None = None):
        snap = e.snapshot()
        sheet = snap['cloth_uipc']['sheets']['paper']
        verdicts = {k: ev(snap) for k, ev in evals.items()}
        cs = cloth_state(e, 'paper', [], [])
        if still_name:
            capture_frame(still_name)
        creases_brief = [(c['sign'], c['angle_deg'], c['straightness_m'], c['edge_alignment_m'], c['span_frac'])
                         for c in sheet['creases'][:3]]
        print(
            f'[{tag}:{phase_name}] step={total_step} layers={sheet["layer_count"]}/{sheet["layer_count_max"]} '
            f'h={sheet["height_span_m"]*1e3:.1f}mm panel={sheet["panel_flatness_m"]*1e3:.1f}mm '
            f'outline={sheet["outline_extents_m"]} rect={sheet["outline_rectangularity"]:.2f} '
            f'creases={creases_brief} '
            + ' '.join(f'{k}={v.success}' for k, v in verdicts.items()),
            flush=True,
        )
        for k, v in verdicts.items():
            failed = {mk: mv for mk, mv in v.metrics.items() if mv is False and mk != 'goal'}
            if failed and k in phase_name:
                print(f'   -> {k} failed metrics: { {mk: v.metrics.get(mk + ".value") for mk in failed} }', flush=True)
        return dict(
            sheet=sheet,
            goals={k: dict(success=v.success, metrics=v.metrics) for k, v in verdicts.items()},
            cloth_state_layers=cs['layer_count'],
        )

    try:
        extra = plan['execute'](e, u, drive_q, solve_wp, read_phase, capture_frame, OPEN_CTRL)
        if render and video_path:
            _encode_video(frames_dir, video_path)
        summary = dict(
            tag=tag,
            total_steps=total_step,
            mean_step_ms=round(float(np.mean(step_times)) * 1000, 2),
            mean_uipc_ms=round(float(np.mean(uipc_times)) * 1000, 2),
            max_finger_force_N=round(max_finger_force, 3),
            **extra,
        )
        (ep_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        return summary
    finally:
        if renderer is not None:
            renderer.close()
        e.close()
        _ik_seed.close()


def _plan_half_quarter(solve_wp, size: float):
    """Sequence A: Half fold (x=0, valley, 2 layers) -> checkpoint test -> Quarter fold (y=0, valley, 4 layers).
    Uses full-width brass folding blade + 1.2 mm brass drafting straightedge (contact+friction only, no welding/pinning)
    on a union_jack thin-paper mesh so both orthogonal creases (and their 4-layer intersection) press crisp & flat."""
    PARK_BAR = [0.058, -0.025, 0.003, math.pi / 2]
    PARK_LIFTER = [-0.04, 0.36, -0.14, 0.0, 0.0]
    wps = {}
    wps['park'] = solve_wp('park', [0.18, 0.22, TOP + 0.24], H_posX(45.0))
    init_bar = [-0.0145, 0.0, 0.055, math.pi / 2]

    def _blade_fold(e, u, drive_q, read_phase, *, p_hinge, d_out, yaw_bar, table_edge, clamp_off, bz_clamp,
                    lz_over, lz_press, retract_xy, iron_offsets, label_prefix=''):
        blade_yaw = _wrap_angle(math.atan2(float(-d_out[0]), float(d_out[1])))
        clamp_xy = p_hinge[:2] - clamp_off * d_out
        proj_h = float(np.dot(p_hinge[:2], d_out))
        r_clear = max(0.055, (table_edge - proj_h) + 0.004)
        p_out0 = p_hinge[:2] + r_clear * d_out
        p_out_pre = p_hinge[:2] + (r_clear + 0.090) * d_out

        # 1. Clamp 1.2mm brass straightedge on the crease; bring blade under overhang from below (-55mm) and scoop up
        drive_q(wps['park'], 64.0, 22,
                bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), 0.090, yaw_bar],
                lifter_target=[float(p_out_pre[0]), float(p_out_pre[1]), -0.055, blade_yaw, 0.0])
        drive_q(wps['park'], 64.0, 24,
                bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), bz_clamp, yaw_bar],
                lifter_target=[float(p_out0[0]), float(p_out0[1]), -0.055, blade_yaw, 0.0])
        drive_q(wps['park'], 64.0, 26,
                lifter_target=[float(p_out0[0]), float(p_out0[1]), 0.015, blade_yaw, 0.0])

        # 2. Sweep full-width blade 0 -> 183.5 deg cleanly over the 1.2mm straightedge
        for deg, off, lz in ((25, r_clear * 0.85, 0.016), (50, r_clear * 0.55, 0.016), (75, r_clear * 0.22, 0.015),
                             (100, 0.0, lz_over), (125, 0.0, lz_over), (150, 0.0, lz_over),
                             (170, 0.0, lz_over), (180, 0.0, lz_over), (183.5, 0.0, lz_over - 0.0005)):
            pp = p_hinge[:2] + off * d_out
            drive_q(wps['park'], 64.0, 16,
                    lifter_target=[float(pp[0]), float(pp[1]), lz, blade_yaw, math.radians(deg)])

        # 3. Lift 1.2mm straightedge +1.5mm clear of paper, then slide out sideways while blade holds all layers aligned
        drive_q(wps['park'], 64.0, 10, bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), bz_clamp + 0.0020, yaw_bar])
        drive_q(wps['park'], 64.0, 28, bar_target=[float(retract_xy[0]), float(retract_xy[1]), bz_clamp + 0.0020, yaw_bar])
        drive_q(wps['park'], 64.0, 16, bar_target=[float(retract_xy[0]), float(retract_xy[1]), 0.125, yaw_bar])
        cov_xy = p_hinge[:2] + 0.020 * d_out
        cx, cy = float(cov_xy[0]), float(cov_xy[1])
        drive_q(wps['park'], 64.0, 16, lifter_target=[cx, cy, lz_over + 0.002, blade_yaw, math.radians(181.0)])
        for deg, lz, stp in ((180.0, 0.0020, 18), (180.0, lz_press, 24), (180.0, lz_press, 38)):
            drive_q(wps['park'], 64.0, stp, lifter_target=[cx, cy, lz, blade_yaw, math.radians(deg)])

        if label_prefix:
            read_phase(f'{label_prefix}_pressed')

        # 4. Release blade gently (+8mm over 36 steps -> zero barrier catapult), then lift straight UP and park
        drive_q(wps['park'], 64.0, 36, lifter_target=[cx, cy, lz_press + 0.008, blade_yaw, math.radians(180)])
        drive_q(wps['park'], 64.0, 24, lifter_target=[cx, cy, 0.115, blade_yaw, math.radians(180)])
        park_hi = np.clip(cov_xy + 0.22 * d_out, [-0.36, -0.26], [0.26, 0.36])
        drive_q(wps['park'], 64.0, 22, lifter_target=[float(park_hi[0]), float(park_hi[1]), 0.115, 0.0, 0.0])
        drive_q(wps['park'], 64.0, 20, lifter_target=PARK_LIFTER)
        if label_prefix == 'f2':
            read_phase('f2_after_blade_up')

        # 5. Gentle vertical ironing at stack IPC thickness (zero over-compression) with slow release
        cur_xy = [float(retract_xy[0]), float(retract_xy[1])]
        cur_yaw = yaw_bar
        for item in iron_offsets:
            p_xy, bz = item[0], item[1]
            yw = item[2] if len(item) > 2 else yaw_bar
            drive_q(wps['park'], 64.0, 14, bar_target=[cur_xy[0], cur_xy[1], 0.065, cur_yaw])
            drive_q(wps['park'], 64.0, 18, bar_target=[float(p_xy[0]), float(p_xy[1]), 0.065, yw])
            drive_q(wps['park'], 64.0, 28, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yw])
            drive_q(wps['park'], 64.0, 36, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yw])
            drive_q(wps['park'], 64.0, 34, bar_target=[float(p_xy[0]), float(p_xy[1]), bz + 0.008, yw])
            cur_xy = [float(p_xy[0]), float(p_xy[1])]
            cur_yaw = yw
        drive_q(wps['park'], 64.0, 18, bar_target=[cur_xy[0], cur_xy[1], 0.095, cur_yaw])
        drive_q(wps['park'], 64.0, 22, bar_target=[PARK_BAR[0], PARK_BAR[1], 0.095, PARK_BAR[3]])
        drive_q(wps['park'], 64.0, 20, bar_target=PARK_BAR)

    def execute(e, u, drive_q, solve_wp_live, read_phase, capture_frame, OPEN_CTRL):
        records = {}
        drive_q(wps['park'], OPEN_CTRL, 20, bar_target=init_bar, lifter_target=PARK_LIFTER)
        records['settle'] = read_phase('settle')

        # ---- Fold 1: Half fold along x = 0 (+X overhang -> -X, 2 layers) ----
        d1 = np.array([1.0, 0.0])
        h1 = np.array([-0.0060, 0.0, TOP])
        yaw1 = math.pi / 2
        _blade_fold(
            e, u, drive_q, read_phase,
            p_hinge=h1, d_out=d1, yaw_bar=yaw1, table_edge=0.074, clamp_off=0.0085,
            bz_clamp=0.00007, lz_over=0.0045, lz_press=-0.00120,
            retract_xy=[-0.0145, -0.250],
            iron_offsets=[
                (np.array([-0.008, 0.0]), 0.00020),
                (np.array([-0.050, 0.0]), 0.00024),
                (np.array([-0.088, 0.0]), 0.00024),
                (np.array([-0.006, 0.0]), 0.00020),
            ],
            label_prefix='f1',
        )
        drive_q(wps['park'], OPEN_CTRL, 90)
        records['fold1_persist'] = read_phase('fold1_persist', still_name='fold1_half_persist')

        # ---- Checkpoint & recover proof with plastic rest angles intact ----
        e.scene_snapshots()
        pt = e.capture_checkpoint()
        x0 = u.cloth_positions('paper').copy()
        for _ in range(20):
            e.step()
        x20 = u.cloth_positions('paper').copy()
        e.restore_checkpoint(pt)
        err0 = float(np.max(np.linalg.norm(u.cloth_positions('paper') - x0, axis=1)))
        for _ in range(20):
            e.step()
        err20 = float(np.max(np.linalg.norm(u.cloth_positions('paper') - x20, axis=1)))
        print(f'[ckpt] rec0={err0:.3e} m rec20={err20:.3e} m', flush=True)
        records['checkpoint'] = dict(rec0_m=err0, rec20_m=err20)

        # ---- Fold 2: Quarter fold along y = 0 (+Y overhang -> -Y, 4 layers) ----
        p_edge, p_hinge, p_target, d_out, yaw2 = _live_fold_frame(
            u,
            edge_uvs=[(0.05, size), (0.15, size)],
            hinge_uvs=[(0.05, 0.5 * size), (0.15, 0.5 * size)],
            target_uvs=[(0.05, 0.0), (0.15, 0.0)],
        )
        bar_tan = np.array([-d_out[1], d_out[0]])
        if float(bar_tan[0]) > 0.0:
            bar_tan = -bar_tan
        p_hinge_eff = p_hinge.copy()
        p_hinge_eff[:2] = p_hinge[:2] - 0.0140 * d_out
        clamp2 = p_hinge_eff[:2] - 0.0135 * d_out
        retract2 = np.clip(clamp2 + 0.250 * bar_tan, [-0.38, -0.28], [0.28, 0.28])
        print(f'  [f2_live] edge={p_edge.round(4)} hinge={p_hinge.round(4)} d_out={d_out.round(3)} yaw={math.degrees(yaw2):.1f}deg', flush=True)
        _blade_fold(
            e, u, drive_q, read_phase,
            p_hinge=p_hinge_eff, d_out=d_out, yaw_bar=yaw2, table_edge=0.072, clamp_off=0.0135,
            bz_clamp=0.00024, lz_over=0.0048, lz_press=-0.00050,
            retract_xy=retract2,
            iron_offsets=[
                # Gentle 0.85-1.05mm presses close the 4-layer quarter flat with zero IPC barrier bounce
                (p_target[:2] + 0.012 * d_out, 0.00090, yaw2),
                (0.5 * (p_hinge[:2] + p_target[:2]), 0.00095, yaw2),
                (p_hinge[:2] - 0.012 * d_out, 0.00105, yaw2),
                (p_target[:2] + 0.012 * d_out, 0.00085, yaw2),
                (0.5 * (p_hinge[:2] + p_target[:2]) + np.array([0.040, 0.0]), 0.00095, math.pi / 2),
                (p_target[:2] + 0.010 * d_out, 0.00086, yaw2),
                (0.5 * (p_hinge[:2] + p_target[:2]), 0.00092, yaw2),
                (p_target[:2] + 0.010 * d_out, 0.00085, yaw2),
            ],
            label_prefix='f2',
        )
        drive_q(wps['park'], OPEN_CTRL, 90)
        records['fold2_persist'] = read_phase('fold2_persist', still_name='fold2_quarter_persist')
        return records

    return dict(init_q=wps['park'], init_bar=init_bar, execute=execute,
                scene_kw=dict(include_lifter=True, triangulation='union_jack', paper_thickness=0.000025, d_hat=0.00012,
                              ruler_half_z=0.0006, tool_kp=4000.0, proxy_stiffness=5000.0,
                              creases=[
                                  dict(start=[0.5 * size, 0.0], end=[0.5 * size, size], width=0.005, stiffness_scale=0.90, yield_angle=0.04),
                                  dict(start=[0.0, 0.5 * size], end=[size, 0.5 * size], width=0.005, stiffness_scale=0.90, yield_angle=0.04),
                              ],
                              table_center=(-0.018, -0.045), table_half=(0.092, 0.117, 0.025)))


def _plan_zfold(solve_wp, size: float):
    """Sequence B: Valley fold at u = 1/3 (x = -size/6) + Mountain fold at u = 2/3 (world x = -size/2) -> 3 layers."""
    x_v = -size / 6.0   # -0.03333 m (u = 1/3)
    R1 = 0.095 - x_v    # 0.12833 m
    PARK_BAR = [0.058, -0.025, 0.003, math.pi / 2]

    wps = {}
    wps['z1_pre'] = solve_wp('z1_pre', [0.155, 0.0, TOP + 0.002], H_posX(0))
    wps['z1_grasp'] = solve_wp('z1_grasp', [0.095, 0.0, TOP + 0.0015], H_posX(0), previous=wps['z1_pre'])
    prev = wps['z1_grasp']
    for deg in (30, 60, 90, 115, 140, 158, 168):
        rad = math.radians(deg)
        wps[f'z1_a{deg}'] = solve_wp(
            f'z1_a{deg}', [x_v + R1 * math.cos(rad), 0.0, TOP + 0.006 + R1 * math.sin(rad)],
            H_posX(float(deg)), previous=prev,
        )
        prev = wps[f'z1_a{deg}']
    wps['z1_place'] = solve_wp('z1_place', [x_v - R1, 0.0, TOP + 0.010], H_posX(168.0), previous=prev)
    wps['z1_open'] = solve_wp('z1_open', [x_v - R1, 0.0, TOP + 0.020], H_posX(168.0), previous=wps['z1_place'])
    wps['z1_pull'] = solve_wp('z1_pull', [x_v - R1 - 0.045, 0.0, TOP + 0.022], H_posX(168.0), previous=wps['z1_open'])
    wps['z1_lift'] = solve_wp('z1_lift', [x_v - R1 - 0.045, 0.0, TOP + 0.150], H_posX(120.0), previous=wps['z1_pull'])
    wps['park'] = solve_wp('z_park', [0.16, 0.18, TOP + 0.22], H_posX(50.0), previous=wps['z1_lift'])

    init_bar = [x_v - 0.010, 0.0, 0.055, math.pi / 2]

    def execute(e, u, drive_q, solve_wp_live, read_phase, capture_frame, OPEN_CTRL):
        records = {}
        # ---- Z1: Valley fold at u = 1/3 (x = -0.0333) ----
        drive_q(wps['z1_pre'], OPEN_CTRL, 20, bar_target=[x_v - 0.010, 0.0, 0.055, math.pi / 2])
        drive_q(wps['z1_pre'], OPEN_CTRL, 24, bar_target=[x_v - 0.010, 0.0, 0.0020, math.pi / 2])
        drive_q(wps['z1_grasp'], OPEN_CTRL, 30)
        drive_q(wps['z1_grasp'], 0.0, 55)
        for deg in (30, 60, 90):
            drive_q(wps[f'z1_a{deg}'], 0.0, 16)
        drive_q(wps['z1_a90'], 0.0, 18, bar_target=[x_v - 0.010, 0.0, 0.155, math.pi / 2])
        drive_q(wps['z1_a90'], 0.0, 22, bar_target=[-0.260, 0.0, 0.155, math.pi / 2])
        for deg in (115, 140, 158, 168):
            drive_q(wps[f'z1_a{deg}'], 0.0, 16)
        drive_q(wps['z1_place'], 0.0, 22)

        drive_q(wps['z1_open'], OPEN_CTRL, 26)
        drive_q(wps['z1_pull'], OPEN_CTRL, 24)
        drive_q(wps['z1_lift'], OPEN_CTRL, 22)
        drive_q(wps['park'], OPEN_CTRL, 24)

        _, p_h1, p_t1, _, yaw1 = _live_fold_frame(
            u,
            edge_uvs=[(size, 0.5 * size)],
            hinge_uvs=[(size / 3.0, 0.5 * size)],
            target_uvs=[(0.0, 0.5 * size)],
        )
        v_1 = (p_h1 - p_t1)[:2]
        d_1 = v_1 / max(float(np.linalg.norm(v_1)), 1e-9)
        yaw1_p = _wrap_angle(math.atan2(float(d_1[0]), float(-d_1[1])))
        cur_xy = [-0.260, 0.0]
        for p_xy, bz in (
            (p_h1[:2] - 0.008 * d_1, 0.0020),
            (0.5 * (p_h1[:2] + p_t1[:2]), 0.0022),
            (p_t1[:2] + 0.006 * d_1, 0.0022),
            (p_h1[:2] - 0.006 * d_1, 0.0018),
        ):
            drive_q(wps['park'], OPEN_CTRL, 14, bar_target=[cur_xy[0], cur_xy[1], 0.070, yaw1_p])
            drive_q(wps['park'], OPEN_CTRL, 18, bar_target=[float(p_xy[0]), float(p_xy[1]), 0.070, yaw1_p])
            drive_q(wps['park'], OPEN_CTRL, 26, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yaw1_p])
            drive_q(wps['park'], OPEN_CTRL, 14, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yaw1_p])
            cur_xy = [float(p_xy[0]), float(p_xy[1])]
        drive_q(wps['park'], OPEN_CTRL, 18, bar_target=[cur_xy[0], cur_xy[1], 0.115, yaw1_p])
        drive_q(wps['park'], OPEN_CTRL, 25)
        records['z1_valley'] = read_phase('z1_valley')

        # ---- Z2: Mountain fold at u = 2/3 using exact LIVE sheet frame & 16 mm pad bite ----
        p_edge, p_hinge, p_target, d_out, yaw2 = _live_fold_frame(
            u,
            edge_uvs=[(size, 0.5 * size)],
            hinge_uvs=[(2.0 * size / 3.0, 0.5 * size)],
            target_uvs=[(size / 3.0, 0.5 * size)],
        )
        bite2 = 0.014
        z_grasp = max(TOP + 0.0010, float(p_edge[2]))
        print(f'  [z2_live] edge={p_edge.round(4)} hinge={p_hinge.round(4)} target={p_target.round(4)} d_out={d_out.round(3)} yaw={math.degrees(yaw2):.1f}deg', flush=True)
        z2_degs = (25, 50, 75, 100, 125, 145, 160, 168)
        w2 = _plan_live_arc(
            solve_wp_live, 'z2', p_edge, p_hinge, p_target, d_out,
            bite=bite2, z_grasp=z_grasp, z_arc_base=TOP + 0.004, z_place=TOP + 0.012,
            pre_clear=0.042, pull_clear=0.048, arc_degs=z2_degs, flips=(True,), r_shorten=0.007,
        )

        clamp_xy = p_hinge[:2] - 0.0090 * d_out
        bar_tan = np.array([-d_out[1], d_out[0]])
        if float(np.dot(bar_tan, clamp_xy - np.array([0.38, 0.44]))) < 0.0:
            bar_tan = -bar_tan
        retract_xy = np.clip(clamp_xy + 0.260 * bar_tan, [-0.38, -0.28], [0.28, 0.28])
        drive_q(w2['pre_hi'], OPEN_CTRL, 90, bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), 0.125, yaw2])
        drive_q(w2['pre_hi'], OPEN_CTRL, 25)
        drive_q(w2['pre'], OPEN_CTRL, 45, bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), 0.0030, yaw2])
        drive_q(w2['pre'], OPEN_CTRL, 20)
        drive_q(w2['grasp'], OPEN_CTRL, 45)
        drive_q(w2['grasp'], OPEN_CTRL, 15)
        drive_q(w2['grasp'], 0.0, 65)
        drive_q(w2['lift0'], 0.0, 22)
        for deg in (25, 50, 75, 100, 125, 145):
            drive_q(w2[f'a{deg}'], 0.0, 18)
        # Slide straightedge out sideways at a145 along the mountain crease line
        drive_q(w2['a145'], 0.0, 10, bar_target=[float(clamp_xy[0]), float(clamp_xy[1]), 0.0040, yaw2])
        drive_q(w2['a145'], 0.0, 32, bar_target=[float(retract_xy[0]), float(retract_xy[1]), 0.0040, yaw2])
        drive_q(w2['a145'], 0.0, 18, bar_target=[float(retract_xy[0]), float(retract_xy[1]), 0.125, yaw2])
        for deg in (160, 168):
            drive_q(w2[f'a{deg}'], 0.0, 18)
        drive_q(w2['place'], 0.0, 22)

        drive_q(w2['open'], OPEN_CTRL, 26)
        drive_q(w2['pull'], OPEN_CTRL, 24)
        drive_q(w2['lift'], OPEN_CTRL, 22)
        drive_q(wps['park'], OPEN_CTRL, 24)

        # Vertical presses across the 3-layer Z-fold (mountain edge, center, valley edge, mountain edge)
        _, p_hm, p_hv, _, _ = _live_fold_frame(
            u,
            edge_uvs=[(size, 0.5 * size)],
            hinge_uvs=[(2.0 * size / 3.0, 0.5 * size)],
            target_uvs=[(size / 3.0, 0.5 * size)],
        )
        v_mv = (p_hv - p_hm)[:2]
        d_mv = v_mv / max(float(np.linalg.norm(v_mv)), 1e-9)
        yaw3 = _wrap_angle(math.atan2(float(d_mv[0]), float(-d_mv[1])))
        cur_xy = [float(retract_xy[0]), float(retract_xy[1])]
        for p_xy, bz in (
            (p_hm[:2] + 0.008 * d_mv, 0.0030),
            (0.5 * (p_hm[:2] + p_hv[:2]), 0.0032),
            (p_hv[:2] - 0.008 * d_mv, 0.0028),
            (p_hm[:2] + 0.006 * d_mv, 0.0028),
            (p_hv[:2] - 0.006 * d_mv, 0.0028),
        ):
            drive_q(wps['park'], OPEN_CTRL, 14, bar_target=[cur_xy[0], cur_xy[1], 0.070, yaw3])
            drive_q(wps['park'], OPEN_CTRL, 18, bar_target=[float(p_xy[0]), float(p_xy[1]), 0.070, yaw3])
            drive_q(wps['park'], OPEN_CTRL, 26, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yaw3])
            drive_q(wps['park'], OPEN_CTRL, 14, bar_target=[float(p_xy[0]), float(p_xy[1]), bz, yaw3])
            cur_xy = [float(p_xy[0]), float(p_xy[1])]
        drive_q(wps['park'], OPEN_CTRL, 18, bar_target=[cur_xy[0], cur_xy[1], 0.095, yaw3])
        drive_q(wps['park'], OPEN_CTRL, 24, bar_target=[PARK_BAR[0], PARK_BAR[1], 0.095, PARK_BAR[3]])
        drive_q(wps['park'], OPEN_CTRL, 22, bar_target=PARK_BAR)

        drive_q(wps['park'], OPEN_CTRL, 90)
        records['zfold_persist'] = read_phase('zfold_persist', still_name='fold3_zfold_persist')
        return dict(records=records)

    return dict(init_q=wps['z1_pre'], init_bar=init_bar, execute=execute,
                scene_kw=dict(table_center=(-0.018, 0.0), table_half=(0.092, 0.140, 0.025)))


def main():
    ap = argparse.ArgumentParser(description='ARS origami framework example (half, quarter, and valley+mountain Z-fold)')
    ap.add_argument('--out', type=Path, required=True, help='Output directory for runs/summaries/frames')
    ap.add_argument('--sequence', choices=('all', 'half_quarter', 'zfold'), default='all')
    ap.add_argument('--cells', type=int, default=24, help='Grid resolution N (NxN alternating; 24 hits 1/2, 1/3, 1/4)')
    ap.add_argument('--gsm', type=float, default=80.0, help='Paper areal weight [g/m^2]')
    ap.add_argument('--elastic', action='store_true', help='Disable plastic bending (elastic baseline)')
    ap.add_argument('--render', action='store_true', help='Render close-up Nyx clips and stills')
    ap.add_argument('--render-every', type=int, default=4, help='Capture Nyx frame every N control steps')
    ap.add_argument('--video-dir', type=Path, default=None, help='Directory for encoded MP4 clips and stills')
    args = ap.parse_args()

    from ars.base.records.artifacts import RunContext
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = RunContext.create(task_id='origami-example', candidate_commit='0' * 40)
    size = 0.20
    video_dir = args.video_dir or (args.out / 'media')

    results = {}
    if args.sequence in ('all', 'half_quarter'):
        results['half_quarter'] = _run_episode(
            'half_quarter', out_dir=args.out, size=size, cells=args.cells, gsm=args.gsm,
            plastic=not args.elastic, render=args.render, render_every=args.render_every,
            # Close-up 3/4 view framing the paper & straightedge tightly
            camera_eye=(-0.28, -0.26, 0.99), camera_target=(-0.035, -0.015, 0.755),
            video_path=(video_dir / 'origami_half_quarter.mp4') if args.render else None,
            stills_dir=video_dir if args.render else None,
            ctx=ctx, sequence_fn=_plan_half_quarter,
        )
    if args.sequence in ('all', 'zfold'):
        results['zfold'] = _run_episode(
            'zfold', out_dir=args.out, size=size, cells=args.cells, gsm=args.gsm,
            plastic=not args.elastic, render=args.render, render_every=args.render_every,
            camera_eye=(-0.30, -0.24, 0.99), camera_target=(-0.060, 0.0, 0.755),
            video_path=(video_dir / 'origami_zfold.mp4') if args.render else None,
            stills_dir=video_dir if args.render else None,
            ctx=ctx, sequence_fn=_plan_zfold,
        )

    (args.out / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
