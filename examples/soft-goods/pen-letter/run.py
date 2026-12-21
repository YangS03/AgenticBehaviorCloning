"""Write "ARS" with a pen and put the pen back (act 1); acts 2-5 (fold, spill, crumple, bin) are work in progress.

All 5 acts rely ONLY on two Franka Panda robot arms with parallel grippers, a lathe-turned navy-and-gold
fountain pen, a brushed-brass ruler/bone folder, asset-library ceramic water mug, glazed pen holder cup,
and floor-standing office wastebasket inside a walnut study corner, plus ARS framework physics
(MuJoCo-Warp, libuipc cloth_uipc, PBF water, WritingEffect). Zero scripted motion of paper, ink, pen, or water.

Usage (CUDA required):
  python examples/soft-goods/pen-letter/run.py --out <dir> [--render] [--acts 1]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
for _p in (str(HERE), str(REPO_ROOT / 'src')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scene import (
    ARM_X,
    ARM_Y,
    ARM_Z,
    BIN_POS,
    BIN_RIM_Z,
    DESK_TOP,
    KNOB_Y,
    MUG_POS,
    PEN_CUP_FLOOR_Z,
    PEN_CUP_POS,
    PEN_TIP_LOCAL_Z,
    RULER_START,
    SHEET_H,
    SHEET_W,
    TOP,
    WRITE_BOX,
    build_scene,
    find_menagerie,
    pen_letter_goals,
)

OPEN_PEN = 130.0   # ~41 mm jaw gap around 16 mm pen barrel (12.5 mm clearance/side)
OPEN_PAPER = 64.0  # ~20 mm jaw gap
OPEN_WIDE = 255.0  # 80 mm full Panda jaw span
RULER_YAW = 90.0      # hand yaw on the ruler knob: jaws close along X, so the hand stays in front of the sheet
RULER_HALF_W = 0.022
FOLD_YAW = 60.0       # how far from the front the folding hand comes in on the sheet's side edge [deg]
FOLD_SEED = {arm: {f'actuator{i + 1}': v for i, v in enumerate(q)} for arm, q in dict(  # elbow low and to the front
    left_arm=(-1.80, 1.75, 1.24, -2.55, -0.31, 2.88, -2.43),
    right_arm=(1.80, 1.75, -1.24, -2.55, 0.31, 2.88, 0.86),
).items()}
ZERO_Q = {f'actuator{i}': 0.0 for i in range(1, 8)}

# Hero camera: frames the full walnut writing desk, paper ("ARS"), pen upright in cup, crimson mug,
# brass ruler, emerald banker's lamp, notebooks, brass clock, floor wastebasket, bookshelves & study window.
HERO_CAM_EYE = [0.05, -0.96, TOP + 0.68]
HERO_CAM_TARGET = [0.03, 0.00, DESK_TOP - 0.01]
HERO_CAM_FOCAL_SCALE = 1.00


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]], dtype=float)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]], dtype=float)


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype=float)





def _cubic_bezier(p0, p1, p2, p3, n: int = 24):
    pts = []
    for i in range(n + 1):
        t = i / n
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _resample_arc_length(pts_m: list[tuple[float, float]], ds_m: float = 0.0030) -> list[tuple[float, float]]:
    """Resample a 2D polyline (in metres) at uniform arc-length spacing ds_m, preserving exact endpoints."""
    if len(pts_m) < 2:
        return list(pts_m)
    cum = [0.0]
    for (x0, y0), (x1, y1) in zip(pts_m[:-1], pts_m[1:]):
        cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
    total = cum[-1]
    if total <= 1e-9:
        return [pts_m[0], pts_m[-1]]
    n_seg = max(2, int(round(total / ds_m)))
    out = []
    j = 0
    for k in range(n_seg + 1):
        s = total * (k / n_seg)
        while j + 1 < len(cum) - 1 and cum[j + 1] < s:
            j += 1
        span = max(cum[j + 1] - cum[j], 1e-12)
        a = (s - cum[j]) / span
        x = pts_m[j][0] + a * (pts_m[j + 1][0] - pts_m[j][0])
        y = pts_m[j][1] + a * (pts_m[j + 1][1] - pts_m[j][1])
        out.append((x, y))
    return out


def smooth_ars_strokes(box: tuple[float, float, float, float] = (0.15, 0.29, 0.85, 0.71),
                       gap: float = 0.28, ds_m: float = 0.0030) -> list[tuple[str, list[tuple[float, float]]]]:
    """Proper smooth glyph strokes for 'ARS' inside normalized UV box, resampled uniformly in sheet metres.

    Returns list of (stroke_name, [(u_norm, v_norm), ...]).
    Uses crisp separate strokes for sharp corners (apex of A, stem/bowl/leg of R) and a C1-smooth
    cubic Bezier spline for the bowl of R and the full S curve.
    """
    u0, v0, u1, v1 = box
    total_units = 3.0 + 2.0 * gap
    char_w = (u1 - u0) / total_units
    char_h = v1 - v0

    # Glyph strokes in [0, 1] x [0, 1] (y up) matching STROKE_FONT proportions with smooth Bezier curves.
    r_bowl = (
        [(0.00, 1.00), (0.56, 1.00)]
        + _cubic_bezier((0.56, 1.00), (0.86, 1.00), (0.98, 0.90), (0.98, 0.75), 14)[1:]
        + _cubic_bezier((0.98, 0.75), (0.98, 0.60), (0.86, 0.50), (0.56, 0.50), 14)[1:]
        + [(0.00, 0.50)]
    )
    s_curve = (
        _cubic_bezier((0.92, 0.86), (0.80, 1.09), (0.18, 1.09), (0.05, 0.78), 16)
        + _cubic_bezier((0.05, 0.78), (-0.03, 0.60), (0.20, 0.54), (0.50, 0.50), 16)[1:]
        + _cubic_bezier((0.50, 0.50), (0.80, 0.46), (1.03, 0.40), (0.95, 0.22), 16)[1:]
        + _cubic_bezier((0.95, 0.22), (0.82, -0.09), (0.20, -0.09), (0.05, 0.14), 16)[1:]
    )
    glyph_defs = [
        ('A', [
            ('A_left', [(0.50, 1.00), (0.00, 0.00)]),
            ('A_right', [(0.50, 1.00), (1.00, 0.00)]),
            ('A_bar', [(0.22, 0.36), (0.78, 0.36)]),
        ]),
        ('R', [
            ('R_stem', [(0.00, 1.00), (0.00, 0.00)]),
            ('R_bowl', r_bowl),
            ('R_leg', [(0.45, 0.50), (0.96, 0.00)]),
        ]),
        ('S', [
            ('S_curve', s_curve),
        ]),
    ]

    result = []
    for idx, (_ch, s_list) in enumerate(glyph_defs):
        x_off = u0 + idx * (1.0 + gap) * char_w
        for s_name, raw_pts in s_list:
            pts_m = [((x_off + px * char_w) * SHEET_W, (v0 + py * char_h) * SHEET_H) for px, py in raw_pts]
            dense_m = _resample_arc_length(pts_m, ds_m=ds_m)
            dense_uv = [(xm / SHEET_W, ym / SHEET_H) for xm, ym in dense_m]
            result.append((s_name, dense_uv))
    return result


def measure_stroke_quality(canvas, strokes: list[tuple[str, list[tuple[float, float]]]],
                           box: tuple[float, float, float, float] = (0.15, 0.29, 0.85, 0.71),
                           gap: float = 0.28, ink_thresh: float = 0.30) -> dict:
    """Measure handwriting quality directly from the simulated ink canvas:
    per-letter baseline deviation, cap height & height variance, stroke continuity/gaps, and line width consistency.
    """
    from scipy.ndimage import distance_transform_edt

    ink = np.asarray(canvas.ink, dtype=np.float32)  # [N, N], row=v (y up), col=u (x right)
    n = ink.shape[0]
    (bu0, bv0), _ = canvas.uv_bounds
    du, dv = float(canvas.du), float(canvas.dv)
    tu, tv = float(canvas.texel_u), float(canvas.texel_v)
    mask = ink >= ink_thresh

    u0, v0, u1, v1 = box
    total_units = 3.0 + 2.0 * gap
    char_w = (u1 - u0) / total_units
    target_base_mm = v0 * dv * 1000.0
    target_cap_mm = v1 * dv * 1000.0
    target_h_mm = (v1 - v0) * dv * 1000.0

    ys_mm = (np.arange(n, dtype=np.float64) + 0.5) * tv * 1000.0
    xs_mm = (np.arange(n, dtype=np.float64) + 0.5) * tu * 1000.0

    # Distance transform on ink mask -> local half-width along skeleton ridge
    dt_in = distance_transform_edt(mask, sampling=(tv * 1000.0, tu * 1000.0))

    letters = {}
    bases, caps, heights = [], [], []
    for idx, ch in enumerate(('A', 'R', 'S')):
        xu0 = (u0 + idx * (1.0 + gap) * char_w - 0.10 * char_w) * du * 1000.0
        xu1 = (u0 + (idx * (1.0 + gap) + 1.0) * char_w + 0.10 * char_w) * du * 1000.0
        cols = (xs_mm >= xu0) & (xs_mm <= xu1)
        sub = mask[:, cols]
        ry, rx = np.where(sub)
        if len(ry) == 0:
            letters[ch] = dict(present=False)
            continue
        ymin = float(ys_mm[ry].min())
        ymax = float(ys_mm[ry].max())
        h_mm = ymax - ymin
        # Local stroke width from top-quartile ridge pixels of dt_in inside this letter
        sub_dt = dt_in[:, cols][sub]
        ridge = sub_dt[sub_dt >= np.percentile(sub_dt, 70)]
        w_med = float(2.0 * np.median(ridge)) if len(ridge) else 0.0
        bases.append(ymin)
        caps.append(ymax)
        heights.append(h_mm)
        letters[ch] = dict(
            present=True,
            baseline_mm=round(ymin, 2),
            baseline_dev_mm=round(ymin - target_base_mm, 2),
            cap_mm=round(ymax, 2),
            cap_dev_mm=round(ymax - target_cap_mm, 2),
            height_mm=round(h_mm, 2),
            median_width_mm=round(w_med, 2),
            mean_ink=round(float(ink[:, cols][sub].mean()), 3),
        )

    # Stroke continuity / gaps along each planned stroke
    dt_out = distance_transform_edt(~mask, sampling=(tv * 1000.0, tu * 1000.0))
    stroke_stats = {}
    all_max_gap = 0.0
    total_gaps = 0
    total_pts = 0
    covered_pts = 0
    for s_name, pts_uv in strokes:
        # Check whether each resampled stroke sample is within 4.0 mm of inked pixels
        in_gap = False
        cur_gap_mm = 0.0
        max_gap_mm = 0.0
        n_gaps = 0
        s_cov = 0
        prev_m = None
        for pu, pv in pts_uv:
            ix = int(np.clip(round(pu * n - 0.5), 0, n - 1))
            iy = int(np.clip(round(pv * n - 0.5), 0, n - 1))
            hit = float(dt_out[iy, ix]) <= 4.0
            cur_m = (pu * du * 1000.0, pv * dv * 1000.0)
            seg_mm = 0.0 if prev_m is None else math.hypot(cur_m[0] - prev_m[0], cur_m[1] - prev_m[1])
            if hit:
                s_cov += 1
                if in_gap:
                    max_gap_mm = max(max_gap_mm, cur_gap_mm)
                    in_gap = False
                    cur_gap_mm = 0.0
            else:
                if not in_gap:
                    in_gap = True
                    n_gaps += 1
                    cur_gap_mm = seg_mm
                else:
                    cur_gap_mm += seg_mm
            prev_m = cur_m
        if in_gap:
            max_gap_mm = max(max_gap_mm, cur_gap_mm)
        total_pts += len(pts_uv)
        covered_pts += s_cov
        total_gaps += n_gaps
        all_max_gap = max(all_max_gap, max_gap_mm)
        stroke_stats[s_name] = dict(
            coverage=round(s_cov / max(len(pts_uv), 1), 4),
            gap_count=n_gaps,
            max_gap_mm=round(max_gap_mm, 2),
        )

    all_ridge = dt_in[mask]
    ridge_hi = all_ridge[all_ridge >= np.percentile(all_ridge, 70)] if len(all_ridge) else np.zeros(1)
    widths_mm = 2.0 * ridge_hi
    w_med = float(np.median(widths_mm))
    w_iqr = float(np.percentile(widths_mm, 75) - np.percentile(widths_mm, 25))
    w_cv = float(np.std(widths_mm) / max(float(np.mean(widths_mm)), 1e-6))

    return dict(
        target_baseline_mm=round(target_base_mm, 2),
        target_cap_mm=round(target_cap_mm, 2),
        target_height_mm=round(target_h_mm, 2),
        baseline_std_mm=round(float(np.std(bases)), 2) if len(bases) else None,
        baseline_range_mm=round(float(max(bases) - min(bases)), 2) if len(bases) else None,
        baseline_max_dev_mm=round(float(max(abs(b - target_base_mm) for b in bases)), 2) if len(bases) else None,
        height_std_mm=round(float(np.std(heights)), 2) if len(heights) else None,
        height_range_mm=round(float(max(heights) - min(heights)), 2) if len(heights) else None,
        stroke_coverage=round(covered_pts / max(total_pts, 1), 4),
        total_gaps=total_gaps,
        max_gap_mm=round(all_max_gap, 2),
        width_median_mm=round(w_med, 2),
        width_iqr_mm=round(w_iqr, 2),
        width_cv=round(w_cv, 3),
        letters=letters,
        strokes=stroke_stats,
    )


def _align_hand_upright(R_pen: np.ndarray, R_hand: np.ndarray) -> np.ndarray:
    """Compute minimal hand rotation that brings the held pen's local +Z axis straight upright (+Z world)."""
    u = np.asarray(R_pen[:, 2], dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-9)
    v = np.array([0.0, 0.0, 1.0], dtype=float)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 0.999999:
        return R_hand
    axis = np.cross(u, v)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return R_hand
    k = axis / s
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=float)
    R_corr = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    return R_corr @ R_hand


def H_down(yaw_deg: float = 0.0) -> np.ndarray:
    """Right-handed Panda hand frame pointing straight down (-Z approach, fingers open along Y rotated by yaw)."""
    base = np.array([[1., 0., 0.], [0., -1., 0.], [0., 0., -1.]], dtype=float)
    return _rot_z(yaw_deg) @ base


def H_horiz(dir_out_xy: tuple[float, float], tilt_deg: float = 0.0, roll_flip: bool = False) -> np.ndarray:
    """Right-handed hand frame approaching -dir_out_xy with jaws opening along +-Z; tilts over fold line by tilt_deg."""
    ox, oy = float(dir_out_xy[0]), float(dir_out_xy[1])
    theta = math.degrees(math.atan2(oy, ox))
    base = np.column_stack(([0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]))
    R = _rot_z(theta) @ _rot_y(-tilt_deg) @ base
    return (R @ _rot_z(180.0)) if roll_flip else R


def H_fold(side: float, turn_deg: float) -> np.ndarray:
    """Hand frame that pinches the sheet's left (side -1) or right (+1) edge from the front corner, turned with the
    paper about the Y axis. Coming in at an angle lets one arm turn the paper over without running into a joint limit."""
    base = H_horiz((side, 0.0), 0.0, True)
    turn = H_horiz((side, 0.0), turn_deg) @ H_horiz((side, 0.0)).T
    return turn @ _rot_z(-side * FOLD_YAW) @ base


def _make_dual_ik(ep_dir: Path, cache: Path):
    from scipy.spatial.transform import Rotation
    from ars.base.project.loading import load_project
    from ars.world.robots.tcp import TcpSolver
    from ars.world.scene.compiler import compile_scene

    panda_manifest = REPO_ROOT / 'content/robots/arms/franka-panda/manifest.json'
    menagerie = find_menagerie(REPO_ROOT)
    robots = [
        dict(name='left_arm', pack=str(panda_manifest),
             source_root=str(menagerie), position=[-ARM_X, ARM_Y, ARM_Z], quaternion=[0.0, 0.0, 0.0, 1.0]),
        dict(name='right_arm', pack=str(panda_manifest),
             source_root=str(menagerie), position=[ARM_X, ARM_Y, ARM_Z], quaternion=[0.0, 0.0, 1.0, 0.0]),
    ]
    seed_dir = ep_dir / 'ik_seed'
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / 'scene.json').write_text(json.dumps(dict(
        schema_version=1, bodies=[], solver='mujoco', robots=robots, control_hz=120, substeps=4, ground_height=0.0,
    )), encoding='utf-8')
    seed = compile_scene(load_project(seed_dir / 'scene.json')[0], device='cpu', use_cuda_graph=False, cache=cache)

    solvers, maps = {}, {}
    for arm in ('left_arm', 'right_arm'):
        ik = TcpSolver(seed, arm)
        jmap = dict(zip(ik.local.problem.joints, ik.local.problem.actuators))
        maps[arm] = jmap

        def _solve(name, pos, R_hand, *, previous=None, tol=0.008, _ik=ik, _arm=arm):
            quat = Rotation.from_matrix(R_hand).as_quat().tolist()
            res = _ik.solve([*pos, *quat], previous=previous)
            if res.get('status') != 'ok' and res.get('position_error_m', 1.0) > tol:
                res = _ik.solve([*pos, *quat], previous=None)
            if res.get('status') != 'ok' and (res.get('position_error_m', 1.0) > tol
                                              or res.get('orientation_error_rad', 9.0) > 0.05):
                raise RuntimeError(f'IK failed for {_arm}/{name} at {pos}: {res}')
            return {k: float(v) for k, v in res['inputs'].items()}

        solvers[arm] = _solve
    return solvers, maps, seed


def _encode_video(frames_dir: Path, video_path: Path, fps: int = 15):
    import av
    from PIL import Image
    pngs = sorted(frames_dir.glob('frame_*.png'))
    if not pngs:
        return
    video_path.parent.mkdir(parents=True, exist_ok=True)
    im0 = Image.open(pngs[0]).convert('RGB')
    w, h = im0.size
    container = av.open(str(video_path), mode='w')
    stream = container.add_stream('libx264', rate=fps)
    stream.width, stream.height = w, h
    stream.pix_fmt = 'yuv420p'
    stream.options = {'crf': '18', 'preset': 'medium'}
    for p in pngs:
        frame = av.VideoFrame.from_image(Image.open(p).convert('RGB'))
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f'[video] Encoded {len(pngs)} frames -> {video_path} ({video_path.stat().st_size / 1e6:.2f} MB)', flush=True)


def _make_frame_sheet(stills: list[tuple[str, Path]], out_path: Path):
    from PIL import Image, ImageDraw
    valid = [(lbl, p) for lbl, p in stills if p.is_file()]
    if not valid:
        return
    cols = min(4, len(valid))
    rows = int(math.ceil(len(valid) / cols))
    tw, th = 480, 270
    hdr = 28
    sheet = Image.new('RGB', (cols * tw, rows * (th + hdr)), (26, 28, 34))
    draw = ImageDraw.Draw(sheet)
    for i, (lbl, p) in enumerate(valid):
        r, c = divmod(i, cols)
        im = Image.open(p).convert('RGB').resize((tw, th), Image.LANCZOS)
        sheet.paste(im, (c * tw, r * (th + hdr) + hdr))
        draw.text((c * tw + 8, r * (th + hdr) + 7), lbl, fill=(235, 240, 248))
    sheet.save(out_path)
    print(f'[sheet] Wrote {len(valid)}-panel frame sheet -> {out_path}', flush=True)


def _bbox_diagonal_m(sheet_snap: dict) -> float:
    lo = sheet_snap['bbox']['min']
    hi = sheet_snap['bbox']['max']
    return float(math.sqrt(sum((float(b) - float(a)) ** 2 for a, b in zip(lo, hi))))


def sheet_shift(uipc, u: float, v: float) -> np.ndarray:
    """How far the sheet has moved in XY from its start pose, at the vertex nearest to normalized (u, v)."""
    rest = uipc.cloth_rest_uv[0]
    i = int(np.argmin((rest[:, 0] - u * SHEET_W) ** 2 + (rest[:, 1] - v * SHEET_H) ** 2))
    start = np.array([rest[i, 0] - 0.5 * SHEET_W, rest[i, 1] - 0.5 * SHEET_H])
    return np.asarray(uipc.cloth_positions('paper')[i, :2], dtype=float) - start


def read_pen_tip(ex, pen_bi: int, hand_bi: int):
    """Live pen pose: body position, nib position, TCP height over the nib, nib XY offset, tilt, linear and angular speed."""
    from ars.base.contracts.world_frame import rotation_matrix
    bq = ex.state_0.body_q.numpy()
    bqd = ex.state_0.body_qd.numpy()
    pb = bq[pen_bi]
    rb = np.asarray(rotation_matrix(pb[3:7]))
    tip_w = pb[:3] + rb @ np.array([0.0, 0.0, PEN_TIP_LOCAL_Z])
    tilt_deg = float(math.degrees(math.acos(np.clip(rb[2, 2], -1.0, 1.0))))
    hb = bq[hand_bi]
    tcp_w = hb[:3] + np.asarray(rotation_matrix(hb[3:7])) @ np.array([0.0, 0.0, 0.1034])
    return (pb[:3], tip_w, float(tcp_w[2] - tip_w[2]), (tip_w[:2] - tcp_w[:2]), tilt_deg,
            float(np.linalg.norm(bqd[pen_bi, :3])), float(np.linalg.norm(bqd[pen_bi, 3:6])))


def nib_force(uipc, pen_bi: int, tip_w: np.ndarray) -> float:
    """Normal contact force [N] between the nib and the paper, from the simulated shell contacts."""
    return sum(float(c.normal_force) for c in uipc.shell_contacts({'paper'})
               if c.body == pen_bi and float(c.normal_force) > 0.0
               and float(np.linalg.norm(np.asarray(c.point_world) - tip_w)) <= 0.024)


def left_hold_poses(solve_left, park: dict) -> tuple[dict, dict]:
    """Closed left fingertips above and on the free top-left corner of the sheet, clear of the letters and the right hand."""
    R = _rot_z(-35.0) @ _rot_y(-44.0) @ H_down(0.0)
    pre = solve_left('l_hold_pre', [-0.116, 0.096, TOP + 0.09], R, previous=park)
    return pre, solve_left('l_hold', [-0.116, 0.096, TOP + 0.0074], R, previous=pre)


def writing_controls(ex, uipc, *, solve_right, move, right_q, pen_bi: int, hand_bi: int) -> SimpleNamespace:
    """The readings and motions ``write_strokes`` needs."""
    def tip():
        return read_pen_tip(ex, pen_bi, hand_bi)
    return SimpleNamespace(
        solve_right=solve_right, move=move, right_q=right_q, pen_tip_state=tip,
        pen_contact_force=lambda: nib_force(uipc, pen_bi, tip()[1]),
        body_q=lambda: ex.state_0.body_q.numpy(),
        sheet_shift=lambda u, v: sheet_shift(uipc, u, v), pen_bi=pen_bi, hand_bi=hand_bi)


def write_strokes(ctl, strokes, R_write: np.ndarray, *, f_target: float = 0.65, preload_m: float = 0.00035,
                  stroke_steps: int = 5, on_stroke=None):
    """Write pen strokes on the live sheet with the pen held by the right hand, lifting the nib between strokes.

    ``ctl`` supplies the closed-loop readings and the arm motion: ``solve_right``, ``move``, ``right_q``,
    ``body_q``, ``pen_tip_state``, ``pen_contact_force``, ``sheet_shift``, ``pen_bi`` and ``hand_bi``.
    """
    from ars.base.contracts.world_frame import rotation_matrix
    solve = ctl.solve_right
    for s_idx, (s_name, pts_uv) in enumerate(strokes):
        # Re-read live pen geometry before each stroke
        _, _, dz_live, dxy_live, tilt_live, _, _ = ctl.pen_tip_state()
        if s_idx > 0 and tilt_live > 2.5:
            bq_s = ctl.body_q()
            R_write = _align_hand_upright(
                np.asarray(rotation_matrix(bq_s[ctl.pen_bi, 3:7])),
                np.asarray(rotation_matrix(bq_s[ctl.hand_bi, 3:7])),
            )
        z_hover = TOP + dz_live + 0.028
        # Target world XY points on the live paper, following any small shift of the sheet
        sheet_shift_x, sheet_shift_y = 0.5 * (ctl.sheet_shift(*pts_uv[0]) + ctl.sheet_shift(*pts_uv[-1]))
        target_xy = [
            (-0.5 * SHEET_W + u * SHEET_W + sheet_shift_x,
             -0.5 * SHEET_H + v * SHEET_H + sheet_shift_y)
            for u, v in pts_uv
        ]

        # 1. Clean hover move over stroke start & static XY calibration (zero velocity-lag windup!)
        tx0, ty0 = target_xy[0]
        cmd_x0 = tx0 - float(dxy_live[0])
        cmd_y0 = ty0 - float(dxy_live[1])
        if s_idx == 0:
            # Two-stage transit from pen cup so arm arrives completely settled over A apex (zero shift!)
            q_mid0 = solve('w_mid_0', [0.12, 0.02, z_hover + 0.030], R_write, previous=ctl.right_q())
            ctl.move(qr_t=q_mid0, gr_t=0.0, steps=38, settle_tol=0.015, max_extra=35)
        q_above = solve(f'w_ab_{s_idx}', [cmd_x0, cmd_y0, z_hover], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_above, gr_t=0.0, steps=28 if s_idx > 0 else 42, settle_tol=0.004, max_extra=75)
        ctl.move(steps=12 if s_idx == 0 else 4)

        # Fine hover alignment so the stationary nib sits within <0.5 mm of stroke start before descending
        _, tip_h, dz_live, dxy_live, _, _, _ = ctl.pen_tip_state()
        xy_static = np.clip(np.array([tx0 - float(tip_h[0]), ty0 - float(tip_h[1])], dtype=float), -0.014, 0.014)
        cmd_x0 = tx0 - float(dxy_live[0]) + float(xy_static[0])
        cmd_y0 = ty0 - float(dxy_live[1]) + float(xy_static[1])
        q_above2 = solve(f'w_ab2_{s_idx}', [cmd_x0, cmd_y0, z_hover], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_above2, gr_t=0.0, steps=12, settle_tol=0.005, max_extra=20)

        # 2. Gentle vertical touchdown until first confirmed real contact F_n >= 0.30 N (never jams pen!)
        z_start = TOP + dz_live + 0.0030
        q_pre_dn = solve(f'w_pdn_{s_idx}', [cmd_x0, cmd_y0, z_start + 0.005], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_pre_dn, gr_t=0.0, steps=14, settle_tol=0.008, max_extra=20)

        z_td_hit = z_start
        for td_i in range(20):
            z_try = z_start - 0.0006 * td_i
            q_td = solve(f'w_td_{s_idx}_{td_i}', [cmd_x0, cmd_y0, z_try], R_write, previous=ctl.right_q())
            ctl.move(qr_t=q_td, gr_t=0.0, steps=5, settle_tol=0.008, max_extra=10)
            if ctl.pen_contact_force() >= 0.30:
                z_td_hit = z_try
                break
        else:
            z_td_hit = z_start - 0.0006 * 19
        z_cmd = z_td_hit - preload_m
        q_seat = solve(f'w_seat_{s_idx}', [cmd_x0, cmd_y0, z_cmd], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_seat, gr_t=0.0, steps=6, settle_tol=0.008, max_extra=8)
        ctl.move(steps=3)
        # Keep z_cmd bounded safely around this stroke's own touchdown height so pen never over-jams
        z_lo = z_td_hit - 0.0028
        z_hi = z_td_hit + 0.0022

        # 3. Smooth arc-length stroke traversal:
        #    - Deadband contact-force Z regulation [f_target, f_hi_band] (zero bounce gaps, zero over-jam!)
        #    - Leaky small XY trim around static hover calibration (zero windup hooks/overshoot!)
        n_pts = len(target_xy)
        forces_log = []
        errs_log = []
        xy_trim = np.zeros(2, dtype=float)
        xy_bias = xy_static.copy()
        fn_filt = ctl.pen_contact_force()
        f_hi_band = f_target + 0.55
        for p_i in range(1, n_pts):
            tx, ty = target_xy[p_i]
            tx_prev, ty_prev = target_xy[p_i - 1]
            _, tip_cur, _, _, _, _, _ = ctl.pen_tip_state()
            track_err = np.array([tx_prev - float(tip_cur[0]), ty_prev - float(tip_cur[1])], dtype=float)
            errs_log.append(float(np.linalg.norm(track_err)) * 1000.0)
            xy_trim = np.clip(0.76 * xy_trim + 0.14 * track_err, -0.0050, 0.0050)
            xy_bias = xy_static + xy_trim

            fn_cur = ctl.pen_contact_force()
            fn_filt = 0.50 * fn_cur + 0.50 * fn_filt
            forces_log.append(fn_cur)
            if fn_cur < 0.25:
                dz_corr = -0.00038
            elif fn_filt < f_target:
                dz_corr = -0.00020
            elif fn_filt > f_hi_band:
                dz_corr = +0.00025
            else:
                dz_corr = 0.0
            z_cmd = float(np.clip(z_cmd + dz_corr, z_lo, z_hi))

            st_n = stroke_steps + (2 if (p_i <= 2 or p_i >= n_pts - 2) else 0)
            q_seg = solve(
                f'w_{s_idx}_{p_i}',
                [tx - float(dxy_live[0]) + float(xy_bias[0]),
                 ty - float(dxy_live[1]) + float(xy_bias[1]),
                 z_cmd],
                R_write, previous=ctl.right_q(),
            )
            ctl.move(qr_t=q_seg, gr_t=0.0, steps=st_n)

        # Let the trailing nib reach the stroke's end point, then lift straight up
        tx_end, ty_end = target_xy[-1]
        end_cmd = [tx_end - float(dxy_live[0]) + float(xy_static[0]),
                   ty_end - float(dxy_live[1]) + float(xy_static[1])]
        q_end = solve(f'w_end_{s_idx}', [*end_cmd, z_cmd], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_end, gr_t=0.0, steps=5)
        for _ in range(12):
            _, tip_cur, _, _, _, _, _ = ctl.pen_tip_state()
            if math.hypot(tx_end - float(tip_cur[0]), ty_end - float(tip_cur[1])) < 0.0007:
                break
            ctl.move(steps=1)
        q_up = solve(f'w_up_{s_idx}', [*end_cmd, z_hover], R_write, previous=ctl.right_q())
        ctl.move(qr_t=q_up, gr_t=0.0, steps=20, settle_tol=0.015, max_extra=15)
        _tl = ctl.pen_tip_state()[4]
        f_med = float(np.median(forces_log)) if forces_log else 0.0
        e_med = float(np.median(errs_log)) if errs_log else 0.0
        if _tl > 20.0:
            raise RuntimeError(f'Pen slipped during stroke {s_name}: tilt={_tl:.2f}deg')
        if on_stroke is not None:
            on_stroke(s_idx, s_name, f_med, e_med, _tl)


def main():
    ap = argparse.ArgumentParser(description='Run 5-act pen-writing, letter-fold, spill, crumple & bin demo.')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=None, help='Shared Warp/robot cache directory')
    ap.add_argument('--acts', type=int, default=1, choices=(1, 2, 3, 4, 5),
                    help='run acts 1..N; only act 1 is verified, acts 2-5 are work in progress and may fail')
    ap.add_argument('--render', action='store_true', help='Enable Nyx rendering of frames, stills, and video')
    ap.add_argument('--spp', type=int, default=24)
    ap.add_argument('--frame-stride', type=int, default=4, help='Capture 1 frame every N control steps (4 -> 15fps half-speed)')
    ap.add_argument('--skip-writing', action='store_true', help='Start at act 2 with a blank sheet (to work on the later acts)')
    ap.add_argument('--target-force', type=float, default=0.65, help='Target pen-paper normal contact force during writing [N]')
    ap.add_argument('--step-mm', type=float, default=3.5, help='Arc-length waypoint spacing along glyph strokes [mm]')
    ap.add_argument('--stroke-steps', type=int, default=5, help='Control steps per resampled stroke waypoint')
    ap.add_argument('--preload-mm', type=float, default=0.35, help='Extra downward preload after initial contact [mm]')
    ap.add_argument('--sweep-y', type=float, default=0.042, help='Act 3 natural spill sweep Y-offset north of mug [m]')
    args = ap.parse_args()

    np.random.seed(42)
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache.resolve() if args.cache is not None else (out_dir / 'cache'))
    cache_dir.mkdir(parents=True, exist_ok=True)

    from ars.base.contracts.physics.effects import effect
    from ars.base.contracts.scene.rules import resolve
    from ars.base.contracts.world_frame import rotation_matrix
    from ars.base.project.loading import load_project
    from ars.base.tasks.definition import Goal
    from ars.base.tasks.goals import GoalEvaluator
    from ars.world.scene.compiler import compile_scene

    t0 = time.perf_counter()
    print('[setup] Building dual Panda IK solvers...', flush=True)
    ik, jmaps, seed_ex = _make_dual_ik(out_dir, cache_dir)

    L_PARK = ik['left_arm']('l_park', [-0.30, -0.06, TOP + 0.18], H_down(0.0))
    R_PARK = ik['right_arm']('r_park', [0.30, -0.06, TOP + 0.18], H_down(180.0))

    # Pen pickup directly above glazed pen holder cup (rim at DESK_TOP+0.092 = 0.832; pen top at 0.902)
    R_PEN_PRE = ik['right_arm']('r_pen_pre', [PEN_CUP_POS[0], PEN_CUP_POS[1], TOP + 0.16], H_down(180.0), previous=R_PARK)
    R_PEN_GRASP = ik['right_arm']('r_pen_grasp', [PEN_CUP_POS[0], PEN_CUP_POS[1], DESK_TOP + 0.132], H_down(180.0), previous=R_PEN_PRE)

    L_HOLD_PRE, L_HOLD = left_hold_poses(ik['left_arm'], L_PARK)

    def _init_pair(arm_name, q_acts, grip_val):
        act_to_j = {v: k for k, v in jmaps[arm_name].items()}
        j = {act_to_j[a]: val for a, val in q_acts.items()}
        f_pos = 0.04 * (grip_val / 255.0)
        j['finger_joint1'] = f_pos
        j['finger_joint2'] = f_pos
        c = {**q_acts, 'actuator8': float(grip_val)}
        return j, c

    lj, lc = _init_pair('left_arm', L_PARK, 150.0)
    rj, rc = _init_pair('right_arm', R_PEN_PRE, OPEN_PEN)

    scene_dict = build_scene(REPO_ROOT, left_joints=lj, left_ctrl=lc,
                             right_joints=rj, right_ctrl=rc, include_water=(args.acts >= 3))
    scene_path = out_dir / 'scene.json'
    scene_path.write_text(json.dumps(scene_dict, indent=2), encoding='utf-8')
    cfg = load_project(scene_path)[0]

    print('[setup] Compiling CUDA scene (MuJoCo-Warp + libuipc + PBF + WritingEffect)...', flush=True)
    ex = compile_scene(cfg, device='cuda:0', use_cuda_graph=False, cache=cache_dir, checkpoints=False)
    uipc = effect(ex, 'cloth_uipc')
    w_eff = effect(ex, 'writing')

    goals_raw = pen_letter_goals()
    evals = {}
    for name, g_raw in goals_raw.items():
        g = Goal.parse(g_raw)
        g.bind(cfg)
        evals[name] = GoalEvaluator(g)

    j_labels = list(ex.model.joint_label)
    j_qstart = ex.model.joint_q_start.numpy()
    arm_jidx = {}
    for arm in ('left_arm', 'right_arm'):
        act_to_j = {v: k for k, v in jmaps[arm].items()}
        arm_jidx[arm] = {a: int(j_qstart[resolve(j_labels, f'{arm}/{j}')]) for a, j in act_to_j.items()}

    labels = list(ex.model.body_label)
    pen_bi = int(resolve(labels, 'pen/pen'))
    ruler_bi = int(resolve(labels, 'ruler/ruler'))
    lh_bi = int(resolve(labels, 'left_arm/hand'))
    rh_bi = int(resolve(labels, 'right_arm/hand'))

    renderer = None
    frames_dir = out_dir / 'frames'
    stills_dir = out_dir / 'stills'
    stills_dir.mkdir(exist_ok=True)
    stills: list[tuple[str, Path]] = []
    view_cfg = None
    if args.render:
        from ars.world.render.cameras import look_at_matrix
        from ars.world.render.registry import RENDERERS
        frames_dir.mkdir(exist_ok=True)
        os.environ['ARS_RENDER_APPEARANCE'] = str(HERE / 'appearance.json')
        renderer = RENDERERS['nyx_fast'].create(ex, out_dir / 'nyx')
        W, H = 960, 540
        f = HERO_CAM_FOCAL_SCALE * H
        view_cfg = dict(
            width=W, height=H,
            intrinsics=dict(fx=f, fy=f, cx=(W - 1) / 2, cy=(H - 1) / 2),
            world_from_optical=look_at_matrix(HERO_CAM_EYE, HERO_CAM_TARGET).tolist(),
            options=dict(spp=args.spp, denoise=True),
        )

    def _capture_rgb(custom_view=None) -> np.ndarray:
        with ex.read_state() as st:
            img = renderer.capture(st, view_cfg if custom_view is None else custom_view)[0]['color']
        arr = np.asarray(img.cpu() if hasattr(img, 'cpu') else img)[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
        return arr

    def capture_closeup_ars(tag: str = 'closeup_ars'):
        from PIL import Image
        # Save raw 512x512 ink canvas PNG for exact inspection
        canvas = w_eff.canvas('letter_canvas')
        c_rgb = canvas.render_rgb(side='front')
        Image.fromarray(c_rgb).save(stills_dir / f'{tag}_canvas.png')
        if renderer is None:
            return
        from ars.world.render.cameras import look_at_matrix
        W_c, H_c = 960, 540
        f_c = 1.25 * H_c
        v_close = dict(
            width=W_c, height=H_c,
            intrinsics=dict(fx=f_c, fy=f_c, cx=(W_c - 1) / 2, cy=(H_c - 1) / 2),
            world_from_optical=look_at_matrix([0.0, -0.14, TOP + 0.42], [0.0, 0.0, TOP]).tolist(),
            options=dict(spp=max(args.spp, 32), denoise=True),
        )
        arr = _capture_rgb(v_close)
        p = stills_dir / f'{tag}.png'
        Image.fromarray(arr).save(p)
        print(f'  [still] {tag}: {p}', flush=True)

    cur_l, cur_r = dict(L_PARK), dict(R_PEN_PRE)
    cur_gl, cur_gr = 150.0, OPEN_PEN
    step_count = 0
    frame_idx = 0

    def capture_still(tag: str, label: str):
        if renderer is None:
            return
        from PIL import Image
        arr = _capture_rgb()
        p = stills_dir / f'{tag}.png'
        Image.fromarray(arr).save(p)
        stills.append((label, p))
        print(f'  [still] {tag}: {p}', flush=True)

    def step_once(ql, gl, qr, gr):
        nonlocal step_count, frame_idx
        ex.robots.set_actuator_controls('left_arm', {**ql, 'actuator8': float(gl)})
        ex.robots.set_actuator_controls('right_arm', {**qr, 'actuator8': float(gr)})
        ex.step()
        step_count += 1
        if renderer is not None and (step_count % args.frame_stride == 0):
            from PIL import Image
            arr = _capture_rgb()
            Image.fromarray(arr).save(frames_dir / f'frame_{frame_idx:05d}.png')
            frame_idx += 1

    def move(ql_t=None, gl_t=None, qr_t=None, gr_t=None, steps: int = 36, settle_tol: float | None = None,
             max_extra: int = 180):
        """Smooth cosine arm ramp + immediate gripper setpoint."""
        nonlocal cur_l, cur_r, cur_gl, cur_gr
        ql0, qr0 = dict(cur_l), dict(cur_r)
        ql1 = dict(ql0 if ql_t is None else ql_t)
        qr1 = dict(qr0 if qr_t is None else qr_t)
        gl1 = cur_gl if gl_t is None else float(gl_t)
        gr1 = cur_gr if gr_t is None else float(gr_t)
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps))
            ql = {j: ql0[j] + a * (ql1[j] - ql0[j]) for j in ql0}
            qr = {j: qr0[j] + a * (qr1[j] - qr0[j]) for j in qr0}
            step_once(ql, gl1, qr, gr1)
        if settle_tol is not None:
            for _ in range(max_extra):
                jq = ex.state_0.joint_q.numpy()
                el = max(abs(float(jq[arm_jidx['left_arm'][a]]) - v) for a, v in ql1.items())
                er = max(abs(float(jq[arm_jidx['right_arm'][a]]) - v) for a, v in qr1.items())
                if max(el, er) < settle_tol:
                    break
                step_once(ql1, gl1, qr1, gr1)
        cur_l, cur_r, cur_gl, cur_gr = ql1, qr1, gl1, gr1

    def arm_move(arm: str, q=None, g=None, steps: int = 24, tol: float | None = None):
        if arm == 'left_arm':
            move(ql_t=q, gl_t=g, steps=steps, settle_tol=tol)
        else:
            move(qr_t=q, gr_t=g, steps=steps, settle_tol=tol)

    def wait(steps: int):
        move(steps=steps)

    def sample_uv(u_val: float, v_val: float) -> np.ndarray:
        pts = uipc.cloth_positions('paper')
        uv = uipc.cloth_rest_uv[0]
        return pts[int(np.argmin((uv[:, 0] - u_val) ** 2 + (uv[:, 1] - v_val) ** 2))]

    def pen_tip_state():
        return read_pen_tip(ex, pen_bi, rh_bi)

    def pen_pose_record(tag: str) -> dict:
        p_pos, tip_w, _, _, tilt_deg, lin_spd, ang_spd = pen_tip_state()
        dx = float(tip_w[0] - PEN_CUP_POS[0])
        dy = float(tip_w[1] - PEN_CUP_POS[1])
        r_tip_mm = float(math.hypot(dx, dy) * 1000.0)
        r_body_mm = float(math.hypot(float(p_pos[0] - PEN_CUP_POS[0]), float(p_pos[1] - PEN_CUP_POS[1])) * 1000.0)
        rec = dict(
            tag=tag,
            body_pos=[round(float(x), 4) for x in p_pos],
            tip_pos=[round(float(x), 4) for x in tip_w],
            tip_radial_err_mm=round(r_tip_mm, 2),
            body_radial_err_mm=round(r_body_mm, 2),
            tip_above_cup_floor_mm=round(float((tip_w[2] - PEN_CUP_FLOOR_Z) * 1000.0), 2),
            tilt_deg=round(tilt_deg, 2),
            lin_speed_m_s=round(lin_spd, 4),
            ang_speed_rad_s=round(ang_spd, 4),
        )
        print(f'  [pen_check:{tag}] tip_r={r_tip_mm:.1f}mm body_r={r_body_mm:.1f}mm z_floor={rec["tip_above_cup_floor_mm"]:.1f}mm tilt={tilt_deg:.2f}deg v={lin_spd:.4f}m/s w={ang_spd:.4f}rad/s', flush=True)
        return rec

    def ruler_state(arm: str):
        bq = ex.state_0.body_q.numpy()
        rb = bq[ruler_bi]
        Rr = np.asarray(rotation_matrix(rb[3:7]))
        bot = rb[:3] + Rr @ np.array([0.0, 0.0, -0.0025])
        knob = rb[:3] + Rr @ np.array([0.0, KNOB_Y, 0.020])
        hb = bq[lh_bi if arm == 'left_arm' else rh_bi]
        Rh = np.asarray(rotation_matrix(hb[3:7]))
        tcp = hb[:3] + Rh @ np.array([0.0, 0.0, 0.1034])
        return rb[:3], bot, knob, Rr, float(tcp[2] - bot[2])

    def pick_ruler(arm: str, lift: bool = True) -> float:
        _, bot0, knob0, _, _ = ruler_state(arm)
        yaw = RULER_YAW
        prev = cur_l if arm == 'left_arm' else cur_r
        z_grip = float(bot0[2]) + 0.025
        q_hi = ik[arm]('r_hi', [float(knob0[0]), float(knob0[1]), max(z_grip + 0.11, TOP + 0.14)], H_down(yaw), previous=prev)
        q_dn = ik[arm]('r_dn', [float(knob0[0]), float(knob0[1]), z_grip], H_down(yaw), previous=q_hi)
        arm_move(arm, q_hi, 120.0, steps=36, tol=0.02)
        arm_move(arm, q_dn, 120.0, steps=40, tol=0.008)
        arm_move(arm, g=0.0, steps=100)
        if lift:
            q_up = ik[arm]('r_up', [float(knob0[0]), float(knob0[1]), TOP + 0.14], H_down(yaw), previous=q_dn)
            arm_move(arm, q_up, 0.0, steps=32, tol=0.025)
        rp2, _, _, Rr2, dz = ruler_state(arm)
        tilt = math.degrees(math.acos(np.clip(Rr2[2, 2], -1.0, 1.0)))
        print(f'  [ruler picked by {arm}] pos={rp2.round(4)} dz={dz:.4f} tilt={tilt:.2f}deg', flush=True)
        return dz

    def place_ruler_at(arm: str, x_center: float, y_center: float, z_surf: float, dz: float, release: bool = True):
        yaw = RULER_YAW
        prev = cur_l if arm == 'left_arm' else cur_r
        kx, ky = x_center, y_center + KNOB_Y
        q_hi = ik[arm]('rp_hi', [kx, ky, TOP + 0.14], H_down(yaw), previous=prev)
        q_dn = ik[arm]('rp_dn', [kx, ky, z_surf + dz + 0.0012], H_down(yaw), previous=q_hi)
        arm_move(arm, q_hi, 0.0, steps=35, tol=0.025)
        arm_move(arm, q_dn, 0.0, steps=34, tol=0.008)
        if release:
            wait(18)
            arm_move(arm, g=115.0, steps=30)
            arm_move(arm, g=200.0, steps=28)
            wait(16)
            arm_move(arm, q_hi, 200.0, steps=34, tol=0.03)

    def follow(arm: str, qs: list, grip: float, steps: int):
        """Drive one arm through closely spaced joint waypoints in one smooth motion, without stopping at each."""
        nonlocal cur_l, cur_r, cur_gl, cur_gr
        path = [dict(cur_l if arm == 'left_arm' else cur_r), *qs]
        for k in range(1, steps + 1):
            a = 0.5 * (1.0 - math.cos(math.pi * k / steps)) * (len(path) - 1)
            i = min(int(a), len(path) - 2)
            q = {j: path[i][j] + (a - i) * (path[i + 1][j] - path[i][j]) for j in path[0]}
            if arm == 'left_arm':
                cur_l, cur_gl = q, grip
            else:
                cur_r, cur_gr = q, grip
            step_once(cur_l, cur_gl, cur_r, cur_gr)

    def line(arm: str, tag: str, p0, p1, R, prev: dict, n: int = 6) -> list:
        """Joint waypoints of a straight TCP line from p0 (excluded) to p1."""
        out = []
        for i in range(1, n + 1):
            p = [float(a0 + (b0 - a0) * i / n) for a0, b0 in zip(p0, p1)]
            prev = ik[arm](f'{tag}_{i}', p, R, previous=prev, tol=0.003)
            out.append(prev)
        return out

    def fold_over_ruler(fold_arm: str, u_edge: float, u_hinge: float, s: float, z_surf: float, tag: str):
        """Fold the flap on side ``s`` (-1 left, +1 right) over a ruler laid with its long edge on the hinge line."""
        # 1. The right arm lays the ruler on the middle panel, edge on the hinge, knob in front of the sheet
        hinge = sample_uv(u_hinge, 0.5 * SHEET_H)
        xh, yc = float(hinge[0]), float(hinge[1])
        y_ruler = yc - 0.012
        dz = pick_ruler('right_arm') if tag == 'f1' else ruler_state('right_arm')[4]
        place_ruler_at('right_arm', xh - s * RULER_HALF_W, y_ruler, z_surf, dz, release=True)
        arm_move('right_arm', R_PARK, 150.0, steps=30, tol=0.03)

        # 2. Take the overhanging edge between the jaws, coming from the front corner, and carry it round the hinge
        #    at constant radius with the hand turning with the paper
        edge = sample_uv(u_edge, 0.5 * SHEET_H)
        x_edge, z_edge = float(edge[0]), float(edge[2])
        bite = 0.013
        reach = abs(x_edge - xh) - bite
        solve = ik[fold_arm]
        away = lambda deg: -H_fold(s, deg)[:, 2]
        p_grasp = np.array([x_edge - bite * s, yc, z_edge])
        p_pre = p_grasp + 0.065 * away(0.0)
        q_pre = solve(f'{tag}_pre', p_pre.tolist(), H_fold(s, 0.0), previous=FOLD_SEED[fold_arm], tol=0.003)
        q_hi = solve(f'{tag}_hi', [*p_pre[:2], TOP + 0.12], H_fold(s, 0.0), previous=q_pre, tol=0.003)
        q_in = line(fold_arm, f'{tag}_in', p_pre, p_grasp, H_fold(s, 0.0), q_pre)
        arm_move(fold_arm, q_hi, OPEN_WIDE, steps=70, tol=0.02)
        arm_move(fold_arm, q_pre, OPEN_WIDE, steps=36, tol=0.01)
        follow(fold_arm, q_in, OPEN_WIDE, 40)
        wait(12)
        arm_move(fold_arm, g=0.0, steps=110)
        arc, prev = [], q_in[-1]
        end = 150.0
        for d in np.arange(5.0, end + 0.1, 5.0):
            rad, w = math.radians(d), min(1.0, d / 40.0)
            r = reach - 0.002 * w
            z = z_edge * (1.0 - w) + (z_surf + 0.005) * w + r * math.sin(rad)
            prev = solve(f'{tag}_a{d:.0f}', [xh + s * r * math.cos(rad), yc, z], H_fold(s, d), previous=prev, tol=0.003)
            arc.append(prev)
        p_end = np.array([xh + s * r * math.cos(rad), yc, z])
        follow(fold_arm, arc, 0.0, 240)
        wait(20)
        print(f'  [{tag}] edge at {sample_uv(u_edge, 0.5 * SHEET_H).round(4)} hinge x={xh:.4f}', flush=True)
        # 3. Open a little, slide the fingers out of the flap the way they came, and leave upwards
        arm_move(fold_arm, g=70.0, steps=36)
        p_out = p_end + 0.075 * away(end)
        q_out = line(fold_arm, f'{tag}_out', p_end, p_out, H_fold(s, end), arc[-1])
        follow(fold_arm, q_out, 70.0, 55)
        q_up = line(fold_arm, f'{tag}_up', p_out, [*p_out[:2], TOP + 0.15], H_fold(s, end), q_out[-1])
        follow(fold_arm, q_up, 150.0, 40)
        arm_move(fold_arm, L_PARK if fold_arm == 'left_arm' else R_PARK, 150.0, steps=60, tol=0.03)

        # 4. Draw the ruler out of the fold towards the front edge
        dz = pick_ruler('right_arm', lift=False)
        rp, _, knob, _, _ = ruler_state('right_arm')
        z0 = float(rp[2]) - 0.0025 + dz
        p0 = [float(knob[0]), float(knob[1]), z0]
        p1 = [p0[0], p0[1] - 0.175, z0 + 0.001]
        q_draw = line('right_arm', f'{tag}_draw', p0, p1, H_down(RULER_YAW), cur_r, n=8)
        follow('right_arm', q_draw, 0.0, 90)

        # 5. Lean the flap over with the ruler and press along the crease, then on the middle of the stack
        dz = ruler_state('right_arm')[4]
        ky = yc + KNOB_Y + 0.004
        hi = [xh + s * 0.050, ky, TOP + 0.075 + dz]
        lean = [xh - s * 0.012, ky, TOP + 0.022 + dz]
        press = [xh - s * 0.016, ky, z_surf + dz - 0.001]
        q_hi = ik['right_arm'](f'{tag}_r_hi', hi, H_down(RULER_YAW), previous=q_draw[-1], tol=0.003)
        q_lean = line('right_arm', f'{tag}_lean', hi, lean, H_down(RULER_YAW), q_hi)
        q_press = line('right_arm', f'{tag}_press', lean, press, H_down(RULER_YAW), q_lean[-1], n=3)
        arm_move('right_arm', q_hi, 0.0, steps=60, tol=0.02)
        follow('right_arm', q_lean, 0.0, 50)
        follow('right_arm', q_press, 0.0, 36)
        wait(50)
        mid = [xh - s * 0.036, ky, press[2]]
        up1, up2 = [*press[:2], press[2] + 0.010], [*mid[:2], mid[2] + 0.010]
        R = H_down(RULER_YAW)
        q = line('right_arm', f'{tag}_u1', press, up1, R, q_press[-1], n=2)
        q += line('right_arm', f'{tag}_u2', up1, up2, R, q[-1], n=2)
        q += line('right_arm', f'{tag}_u3', up2, mid, R, q[-1], n=2)
        follow('right_arm', q, 0.0, 60)
        wait(40)
        q = line('right_arm', f'{tag}_u4', mid, [*mid[:2], TOP + 0.14], R, q[-1], n=3)
        follow('right_arm', q, 0.0, 40)

    def act_1_write_and_return():
        # =====================================================================
        # ACT 1: PICK UP PEN FROM HOLDER, WRITE "ARS", RETURN PEN UPRIGHT INTO HOLDER
        # =====================================================================
        print('\n=== ACT 1: Write "ARS" & Return Pen Upright ===', flush=True)
        move(ql_t=L_HOLD_PRE, gl_t=0.0, qr_t=R_PEN_GRASP, gr_t=OPEN_PEN, steps=65, settle_tol=0.008, max_extra=80)
        # Re-center right hand directly onto live pen barrel XY before closing jaws
        _p0, _, _, _, _, _, _ = pen_tip_state()
        R_PEN_GRASP_EXACT = ik['right_arm']('r_pen_grasp_ex', [float(_p0[0]), float(_p0[1]), DESK_TOP + 0.132], H_down(180.0), previous=cur_r)
        move(qr_t=R_PEN_GRASP_EXACT, gr_t=OPEN_PEN, steps=18, settle_tol=0.006, max_extra=40)
        move(ql_t=L_HOLD, gl_t=0.0, gr_t=0.0, steps=135)

        # Lift straight vertically out of the 92 mm tall glazed pen holder cup before lateral motion!
        R_PEN_LIFT = ik['right_arm']('r_pen_lift', [PEN_CUP_POS[0], PEN_CUP_POS[1], TOP + 0.16], H_down(180.0), previous=cur_r)
        move(qr_t=R_PEN_LIFT, gr_t=0.0, steps=65, settle_tol=0.020)

        p_pos, tip_w, dz_tip, dxy_tip, tilt0, _, _ = pen_tip_state()
        print(f'  [pen] lifted pos={p_pos.round(4)} tip={tip_w.round(4)} dz={dz_tip:.4f}m dxy={dxy_tip.round(4)} tilt={tilt0:.2f}deg', flush=True)
        if float(p_pos[2]) < TOP + 0.05:
            raise RuntimeError(f'Pen pickup failed: pen stayed at z={p_pos[2]:.4f}')

        # Align held pen upright right after cup pickup so pen tilt stays steady (<2 deg) across all strokes
        bq_w0 = ex.state_0.body_q.numpy()
        R_pen_w0 = np.asarray(rotation_matrix(bq_w0[pen_bi, 3:7]))
        R_hand_w0 = np.asarray(rotation_matrix(bq_w0[rh_bi, 3:7]))
        R_write = _align_hand_upright(R_pen_w0, R_hand_w0) if tilt0 > 0.8 else H_down(180.0)

        write_box = WRITE_BOX
        strokes = smooth_ars_strokes(write_box, gap=0.28, ds_m=args.step_mm / 1000.0)
        t_write0 = time.perf_counter()
        step_write0 = step_count

        def on_stroke(s_idx, s_name, f_med, e_med, tilt):
            row = ex.snapshot()['surface_canvas']['letter_canvas']
            print(
                f'  [stroke {s_idx+1}/{len(strokes)} {s_name}] t={time.perf_counter()-t0:.1f}s step={step_count} '
                f'F_med={f_med:.2f}N err_med={e_med:.2f}mm tilt={tilt:.2f}deg ink={row["total_ink"]:.5f} '
                f'recall={row["target_recall"]:.3f} precision={row["target_precision"]:.3f}', flush=True)
            if s_name == 'R_bowl':
                capture_still('01_writing', '1. Writing "ARS" (real contact)')

        ctl = writing_controls(ex, uipc, solve_right=ik['right_arm'], move=move, right_q=lambda: cur_r,
                               pen_bi=pen_bi, hand_bi=rh_bi)
        write_strokes(ctl, strokes, R_write, f_target=float(args.target_force),
                      preload_m=args.preload_mm / 1000.0, stroke_steps=args.stroke_steps, on_stroke=on_stroke)

        write_wall_s = time.perf_counter() - t_write0
        write_steps = max(1, step_count - step_write0)
        report['writing_perf'] = dict(
            steps=write_steps,
            wall_s=round(write_wall_s, 2),
            ms_per_step=round(1000.0 * write_wall_s / write_steps, 2),
        )

        # ---- CAREFUL, POSE- & TILT-COMPENSATED VERTICAL RETURN OF PEN INTO HOLDER ----
        bq_ret = ex.state_0.body_q.numpy()
        R_pen_ret = np.asarray(rotation_matrix(bq_ret[pen_bi, 3:7]))
        R_hand_ret = np.asarray(rotation_matrix(bq_ret[rh_bi, 3:7]))
        R_drop_orient = _align_hand_upright(R_pen_ret, R_hand_ret)
        _, _, dz_ret, dxy_ret, tilt_ret, _, _ = pen_tip_state()
        print(f'  [pen return] live dz={dz_ret:.4f} dxy={dxy_ret.round(4)} tilt={tilt_ret:.2f}deg -> straightening wrist', flush=True)
        cx_cup, cy_cup = PEN_CUP_POS[0], PEN_CUP_POS[1]
        z_hi_drop = TOP + 0.175
        R_DROP_HI = ik['right_arm']('r_drop_hi', [cx_cup, cy_cup, z_hi_drop], R_drop_orient, previous=cur_r)
        move(ql_t=L_HOLD_PRE, qr_t=R_DROP_HI, gr_t=0.0, steps=48, settle_tol=0.020)
        move(ql_t=L_PARK, gl_t=150.0, steps=30, settle_tol=0.025)
        wait(12)

        # Re-measure upright pen right above cup (both tip & body XY) for dead-center vertical entry!
        p_pos2, tip_w2, dz_ret2, dxy_ret2, tilt_ret2, _, _ = pen_tip_state()
        bq_ret2 = ex.state_0.body_q.numpy()
        R_pen_ret2 = np.asarray(rotation_matrix(bq_ret2[pen_bi, 3:7]))
        R_hand_ret2 = np.asarray(rotation_matrix(bq_ret2[rh_bi, 3:7]))
        R_drop_orient2 = _align_hand_upright(R_pen_ret2, R_hand_ret2) if tilt_ret2 > 1.0 else R_drop_orient
        hb2 = bq_ret2[rh_bi]
        tcp_w2 = hb2[:3] + R_hand_ret2 @ np.array([0.0, 0.0, 0.1034])
        # Center the midpoint of tip and barrel over cup center so neither tip nor barrel touches the rim!
        pen_mid_xy = 0.5 * (tip_w2[:2] + p_pos2[:2])
        dxy_mid = pen_mid_xy - tcp_w2[:2]
        drop_x2 = cx_cup - float(dxy_mid[0])
        drop_y2 = cy_cup - float(dxy_mid[1])
        print(f'  [pen align] above cup tilt={tilt_ret2:.2f}deg dz={dz_ret2:.4f} dxy_mid={dxy_mid.round(4)}', flush=True)

        z_entry = PEN_CUP_FLOOR_Z + dz_ret2 + 0.064   # tip ~22mm inside the 86mm deep cup cavity
        z_seat = PEN_CUP_FLOOR_Z + dz_ret2 + 0.004    # tip 4mm above cup floor -> gentle seat with zero jam
        R_DROP_CTR = ik['right_arm']('r_drop_ctr', [drop_x2, drop_y2, z_hi_drop], R_drop_orient2, previous=cur_r)
        R_DROP_ENT = ik['right_arm']('r_drop_ent', [drop_x2, drop_y2, z_entry], R_drop_orient2, previous=R_DROP_CTR)
        R_DROP_SEAT = ik['right_arm']('r_drop_seat', [drop_x2, drop_y2, z_seat], R_drop_orient2, previous=R_DROP_ENT)
        R_DROP_OUT = ik['right_arm']('r_drop_out', [drop_x2, drop_y2, z_hi_drop], R_drop_orient2, previous=R_DROP_SEAT)
        move(qr_t=R_DROP_CTR, gr_t=0.0, steps=22, settle_tol=0.012)
        move(qr_t=R_DROP_ENT, gr_t=0.0, steps=34, settle_tol=0.012)
        move(qr_t=R_DROP_SEAT, gr_t=0.0, steps=42, settle_tol=0.008)
        wait(16)
        # Two-stage gentle release so jaws don't kick the pen laterally, then straight vertical retreat!
        move(gr_t=OPEN_PEN, steps=28)
        move(gr_t=165.0, steps=26)
        wait(24)
        move(qr_t=R_DROP_OUT, gr_t=165.0, steps=38, settle_tol=0.020)
        move(qr_t=R_PARK, gr_t=150.0, steps=34, settle_tol=0.025)

        # Verify pen_in_holder_rest (hold_for 0.5 s = 60 steps) using general ARS GoalEvaluator!
        v_pen_rest = None
        for hk in range(66):
            wait(1)
            if hk % 6 == 0 or hk == 65:
                v_pen_rest = evals['pen_in_holder_rest'](ex.snapshot())
        snap1 = ex.snapshot()
        w_row = snap1['surface_canvas']['letter_canvas']
        v_write = evals['write'](snap1)
        v_pen_now = evals['pen_in_holder'](snap1)
        pen_after_write = pen_pose_record('after_write')
        sq = measure_stroke_quality(w_eff.canvas('letter_canvas'), strokes, box=write_box, gap=0.28)
        report['act1_write'] = dict(passed=bool(v_write.success), canvas=w_row, stroke_quality=sq)
        print(
            f'  [STROKE QUALITY] base_max_dev={sq["baseline_max_dev_mm"]}mm base_range={sq["baseline_range_mm"]}mm '
            f'h_std={sq["height_std_mm"]}mm h_range={sq["height_range_mm"]}mm '
            f'cov={sq["stroke_coverage"]*100:.1f}% gaps={sq["total_gaps"]} (max={sq["max_gap_mm"]}mm) '
            f'w_med={sq["width_median_mm"]}mm w_cv={sq["width_cv"]}',
            flush=True,
        )
        report['pen_after_write'] = dict(
            passed=bool(v_pen_now.success and v_pen_rest is not None and v_pen_rest.success),
            pose=pen_after_write,
            metrics=v_pen_now.metrics,
            hold_metrics=v_pen_rest.metrics if v_pen_rest is not None else {},
        )
        print(f'  [ACT 1 RESULT] write={v_write.success} pen_in_holder={report["pen_after_write"]["passed"]} | iou={w_row["target_iou"]:.3f} tilt={pen_after_write["tilt_deg"]}deg', flush=True)
        capture_still('02_written_flat', f'2. Written "ARS" & pen upright in holder (IoU={w_row["target_iou"]:.2f})')
        capture_closeup_ars('closeup_ars')

    report = {}
    try:
        wait(24)
        report['pen_initial'] = pen_pose_record('initial')

        if not args.skip_writing:
            act_1_write_and_return()
        else:
            move(ql_t=L_PARK, qr_t=R_PARK, gr_t=150.0, steps=60, settle_tol=0.025)
        if args.acts < 2:
            (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            return

        # =====================================================================
        # ACT 2: BIMANUAL LETTER-FOLD IN THIRDS (Brass paperweight + bookmark slide + stamp)
        # =====================================================================
        print('\n=== ACT 2: Letter-Fold in Thirds ===', flush=True)
        # Each third is folded over the straight edge of the brass ruler, then the ruler is drawn out and rubs the crease flat
        fold_over_ruler('left_arm', 0.0, SHEET_W / 3.0, -1.0, TOP + 0.0015, 'f1')
        capture_still('03_fold1', '3. First third folded & creased (1/3)')
        fold_over_ruler('right_arm', SHEET_W, 2.0 * SHEET_W / 3.0, +1.0, TOP + 0.0035, 'f2')
        place_ruler_at('right_arm', RULER_START[0], RULER_START[1], DESK_TOP, ruler_state('right_arm')[4], release=True)
        move(ql_t=L_PARK, qr_t=R_PARK, steps=32, settle_tol=0.03)
        wait(24)

        snap2 = ex.snapshot()
        sh2 = snap2['cloth_uipc']['sheets']['paper']
        v_fold = evals['letter_fold'](snap2)
        report['act2_letter_fold'] = dict(
            passed=bool(v_fold.success),
            layers=sh2['layer_count'],
            flatness_m=round(float(sh2['flatness_m']), 4),
            creases=sh2['creases'],
            metrics=v_fold.metrics,
        )
        print(f'  [ACT 2 RESULT] passed={v_fold.success} layers={sh2["layer_count"]} flatness={sh2["flatness_m"]*1000:.1f}mm metrics={v_fold.metrics}', flush=True)
        capture_still('04_letter_folded', f'4. Folded in thirds ({sh2["layer_count"]} layers, h={sh2["flatness_m"]*1000:.1f}mm)')

        if args.acts < 3:
            (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            return

        # =====================================================================
        # ACT 3: ACCIDENTAL WATER SPILL (Continuous natural arm sweep brushing mug)
        # =====================================================================
        print('\n=== ACT 3: Accidental Water Spill & Wet Soaking ===', flush=True)
        mx, my, mz = MUG_POS
        # Continuous fluid back-of-desk sweep from right-back toward left-front (NO pause at the mug!):
        # gripper naturally brushes the north-east rim of the crimson mug in mid-stride, tipping it onto the letter.
        R_SW_START = ik['right_arm']('r_sw_s', [mx + 0.145, my + 0.070, TOP + 0.088], H_down(180.0), previous=cur_r)
        R_SW_MID = ik['right_arm']('r_sw_m', [mx + 0.012, my + args.sweep_y, TOP + 0.058], H_down(180.0), previous=R_SW_START)
        R_SW_PAST = ik['right_arm']('r_sw_p', [mx - 0.010, my - 0.068, TOP + 0.058], H_down(180.0), previous=R_SW_MID)
        R_SW_RECOIL = ik['right_arm']('r_sw_r', [mx + 0.080, my - 0.080, TOP + 0.195], H_down(180.0), previous=R_SW_PAST)
        move(qr_t=R_SW_START, gr_t=0.0, steps=42, settle_tol=0.025)
        # Zero settle pause between MID and PAST -> single fluid accidental knock!
        move(qr_t=R_SW_MID, gr_t=0.0, steps=26)
        move(qr_t=R_SW_PAST, gr_t=0.0, steps=28)
        capture_still('05_accident_spill', '5. Accidental mug knock-over')
        move(qr_t=R_SW_RECOIL, gr_t=OPEN_PAPER, steps=34, settle_tol=0.03)
        move(qr_t=R_PARK, gr_t=OPEN_PAPER, steps=36, settle_tol=0.03)

        for wk in range(4):
            wait(55)
            _w3 = ex.snapshot()['surface_canvas']['letter_canvas']
            print(f'  [soak {(wk+1)*55}/220] t={time.perf_counter()-t0:.1f}s wet={_w3["wet_fraction"]:.3f} abs_ml={_w3["absorbed_ml"]:.3f} bleed={_w3["bleed_spread"]:.3f}', flush=True)
        snap3 = ex.snapshot()
        w_wet = snap3['surface_canvas']['letter_canvas']
        v_wet = evals['wet'](snap3)
        mbi = int(resolve(labels, 'water_cup/part0'))
        bq3 = ex.state_0.body_q.numpy()
        rmug = np.asarray(rotation_matrix(bq3[mbi, 3:7]))
        mug_tilt = math.degrees(math.acos(np.clip(rmug[2, 2], -1.0, 1.0)))
        report['act3_wet'] = dict(
            passed=bool(v_wet.success),
            canvas=w_wet,
            mug_tilt_deg=round(mug_tilt, 1),
            min_bending_scale=float(uipc.edge_bending_scales['paper'].min()) if 'paper' in uipc.edge_bending_scales else 1.0,
        )
        print(f'  [ACT 3 RESULT] passed={v_wet.success} mug_tilt={mug_tilt:.1f}deg | wet={w_wet["wet_fraction"]:.3f} abs_ml={w_wet["absorbed_ml"]:.3f} bleed={w_wet["bleed_spread"]:.3f}', flush=True)
        capture_still('06_wet_bleed', f'6. Soaked & ink bled (wet={w_wet["wet_fraction"]*100:.0f}%)')

        if args.acts < 4:
            (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            return

        # =====================================================================
        # ACT 4: CRUMPLE THE WET SOFTENED PAPER (approaching strictly from south/high, clear of tipped mug!)
        # =====================================================================
        print('\n=== ACT 4: Crumple the Soaked Paper ===', flush=True)
        pts_w = uipc.cloth_positions('paper')
        cx, cy = float(pts_w[:, 0].mean()), float(pts_w[:, 1].mean())
        xl, xr = float(pts_w[:, 0].min()), float(pts_w[:, 0].max())
        yl, yr = float(pts_w[:, 1].min()), float(pts_w[:, 1].max())
        print(f'  [crumple] wet paper x=[{xl:.3f},{xr:.3f}] y=[{yl:.3f},{yr:.3f}] c=({cx:.3f},{cy:.3f})', flush=True)

        # Approach from south-front high corridor (y <= 0.0, z = TOP+0.18) so arm never clips the tipped mug!
        # On ISO A5 (210 x 148 mm -> 70 x 148 mm folded in thirds), yaw=90 closes along X and yaw=180 closes along Y;
        # squeezing across the widest axis crumples the softened wet packet cleanly below 0.165 m.
        yaw_grab = 90.0 if (xr - xl) > (yr - yl) else 0.0
        cy_safe = float(np.clip(cy, -0.055, 0.015))
        cx = float(np.clip(cx, -0.075, 0.075))
        R_G_S = ik['right_arm']('r_gs', [cx + 0.08, -0.11, TOP + 0.18], H_down(yaw_grab), previous=cur_r)
        R_G0 = ik['right_arm']('r_g0', [cx, cy_safe, TOP + 0.15], H_down(yaw_grab), previous=R_G_S)
        R_G1 = ik['right_arm']('r_g1', [cx, cy_safe, TOP + 0.0035], H_down(yaw_grab), previous=R_G0)
        move(qr_t=R_G_S, gr_t=OPEN_WIDE, steps=32, settle_tol=0.025)
        move(qr_t=R_G0, gr_t=OPEN_WIDE, steps=30, settle_tol=0.025)
        move(qr_t=R_G1, gr_t=OPEN_WIDE, steps=32, settle_tol=0.015)
        move(gr_t=0.0, steps=135)
        wait(15)

        snap4 = ex.snapshot()
        sh4 = snap4['cloth_uipc']['sheets']['paper']
        diag4 = _bbox_diagonal_m(sh4)
        v_crumple = evals['crumple'](snap4)
        report['act4_crumple'] = dict(
            passed=bool(v_crumple.success),
            diagonal_m=round(diag4, 4),
            rest_diagonal_m=round(math.hypot(SHEET_W, SHEET_H), 4),
            bbox=sh4['bbox'],
            metrics=v_crumple.metrics,
        )
        print(f'  [ACT 4 RESULT] passed={v_crumple.success} diagonal={diag4:.4f}m (flat={math.hypot(SHEET_W, SHEET_H):.4f}m)', flush=True)
        capture_still('07_crumpled', f'7. Wet paper crumpled (diag={diag4*100:.1f}cm)')

        if args.acts < 5:
            (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            return

        # =====================================================================
        # ACT 5: DROP CRUMPLED PAPER INTO FLOOR-STANDING OFFICE WASTEBASKET
        # =====================================================================
        print('\n=== ACT 5: Throw into Floor-Standing Office Wastebasket ===', flush=True)
        bx, by, bz = BIN_POS
        # Lift high, travel cleanly along front-south arc clear of pen cup (0.315,-0.095) and ruler (0.215,+0.165)
        R_LIFT_B = ik['right_arm']('r_lift_b', [cx, cy_safe, TOP + 0.16], H_down(yaw_grab), previous=cur_r)
        R_MID_B = ik['right_arm']('r_mid_b', [0.10, -0.20, TOP + 0.14], H_down(yaw_grab), previous=R_LIFT_B)
        R_OVER_B = ik['right_arm']('r_over_b', [bx, by, TOP + 0.04], H_down(yaw_grab), previous=R_MID_B)
        R_DROP_B = ik['right_arm']('r_drop_b', [bx, by, BIN_RIM_Z + 0.08], H_down(yaw_grab), previous=R_OVER_B)
        move(qr_t=R_LIFT_B, gr_t=0.0, steps=48, settle_tol=0.025)
        move(qr_t=R_MID_B, gr_t=0.0, steps=42, settle_tol=0.025)
        move(qr_t=R_OVER_B, gr_t=0.0, steps=44, settle_tol=0.025)
        move(qr_t=R_DROP_B, gr_t=0.0, steps=42, settle_tol=0.025)
        move(gr_t=OPEN_WIDE, steps=45)
        wait(24)
        move(qr_t=R_OVER_B, gr_t=OPEN_WIDE, steps=35, settle_tol=0.03)
        move(qr_t=R_PARK, gr_t=150.0, steps=42, settle_tol=0.03)
        wait(120)

        snap5 = ex.snapshot()
        v_bin = evals['in_bin'](snap5)
        v_pen_final = evals['pen_in_holder'](snap5)
        pen_final = pen_pose_record('final_end')
        sh5 = snap5['cloth_uipc']['sheets']['paper']
        report['act5_bin'] = dict(passed=bool(v_bin.success), centroid=sh5['centroid'], bbox=sh5['bbox'], metrics=v_bin.metrics)
        report['pen_final'] = dict(passed=bool(v_pen_final.success), pose=pen_final, metrics=v_pen_final.metrics)
        print(f'  [ACT 5 RESULT] in_bin={v_bin.success} pen_final={v_pen_final.success} centroid={sh5["centroid"]} tilt={pen_final["tilt_deg"]}deg', flush=True)
        capture_still('08_in_bin', '8. Crumpled letter in bin & pen upright in holder')

        report['total_steps'] = step_count
        report['wall_s'] = round(time.perf_counter() - t0, 2)
        (out_dir / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('\n=== SUMMARY ===', json.dumps(report, indent=2), flush=True)

        if args.render:
            _encode_video(frames_dir, out_dir / 'pen_letter_halfspeed.mp4', fps=15)
            _make_frame_sheet(stills, out_dir / 'frame_sheet.png')
    finally:
        if renderer is not None:
            renderer.close()
        ex.close()
        seed_ex.close()


if __name__ == '__main__':
    main()
