"""Camera fit for ars_camera_fit: refine source-frame camera poses from the agent's own correspondences (scene XYZ <->
image pixels), in process beside source_compare.py.

The agent marks points it can place in the scene (corners, edges, markers it modelled) on a source frame; this module
refines that frame's OpenCV camera_to_world (metres; camera +X right, +Y down, +Z forward) with the frame's intrinsics
held fixed (or given), by least squares on the pixel error from several starts (the given pose, a DLT pose from 6+
points, a plane pose from 4+ near-coplanar points). It reports, per frame, the fit error before and after, the error on
points the fit did not use (named held-out points and leave-one-out refits), the pose uncertainty, image coverage,
depths and plain advice. Nothing is judged or gated: the agent decides which frames to improve and what to commit.

request: {cameras: cameras file (frames[]: frame_id, file, width, height, intrinsic_matrix, camera_to_world_opencv,
...), correspondences: [{point, xyz, observations: [{frame, uv}]}] (the evidence/video.json format), frames?: [N],
intrinsics?: {fx, fy?, cx, cy}, held_out?: [point], evidence_frames?: evidence/video.json frames (frame identity, as
the shared camera-estimates reader takes it), out?: path of a new cameras file (the input with the fitted frames'
poses replaced, every other field kept; written only when a frame is solved)}.
Projection is the pinhole of CAM-01 (scene_tools/lib.project; tests/unit/test_camera_fit.py checks they agree).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SCHEMA = 'ars.camera-fit.v1'
MIN_POINTS = 3          # 6 pose numbers need at least 3 points (2 equations each)
SUGGESTED_POINTS = 6    # advice text only
Z_MIN = 1e-3            # metres in front of the camera the optimiser keeps points
RESIDUAL_ROWS = 40      # residual rows returned per frame (worst first)
FLAT = 0.05             # point spread ratio below which the points count as near one plane (s2/s0) or line (s1/s0)
RANK = 1e-4             # Jacobian singular value ratio below which a pose direction is not determined


def project(K, c2w, pts):
    """World points (N,3) -> pixels (N,2) and camera depth (N,); depth <= 0 is behind the camera (pixels non-finite)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    pc = (pts - c2w[:3, 3]) @ c2w[:3, :3]
    z = pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = pc[:, :2] / z[:, None]
    return uv @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2], z


def _rotation(rotvec):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(rotvec).as_matrix()


def _pose(c2w0, p):
    """The initial camera_to_world turned by rotvec p[:3] in the camera frame and moved by p[3:] (world metres)."""
    out = np.array(c2w0, dtype=float, copy=True)
    out[:3, :3] = c2w0[:3, :3] @ _rotation(p[:3])
    out[:3, 3] = c2w0[:3, 3] + p[3:]
    return out


def _pixels(K, c2w0, xyz, p):
    c2w = _pose(c2w0, p)
    pc = (xyz - c2w[:3, 3]) @ c2w[:3, :3]
    z = pc[:, 2]
    return (pc[:, :2] / np.maximum(z, Z_MIN)[:, None]) @ K[:2, :2].T + K[:2, 2], z


def _residual(K, c2w0, xyz, uv):
    def fn(p):
        pix, z = _pixels(K, c2w0, xyz, p)
        behind = 1e3 * np.maximum(0.0, Z_MIN - z)  # pushes points in front; zero for points in front
        return np.concatenate([(pix - uv).ravel(), behind])
    return fn


def _orthonormal(M):
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    return R if np.linalg.det(R) > 0 else U @ np.diag([1, 1, -1]) @ Vt


def _c2w(R_w2c, t_w2c):
    out = np.eye(4)
    out[:3, :3] = R_w2c.T
    out[:3, 3] = -R_w2c.T @ t_w2c
    return out


def _normalized(K, uv):
    return (uv - K[:2, 2]) @ np.linalg.inv(K[:2, :2]).T


def dlt_pose(K, xyz, uv):
    """Camera_to_world from 6+ non-coplanar points (linear, known K), or None."""
    if len(xyz) < 6:
        return None
    x = _normalized(K, uv)
    rows = []
    for (X, Y, Z), (u, v) in zip(xyz, x):
        P = [X, Y, Z, 1.0]
        rows.append([*P, 0, 0, 0, 0, *(-u * np.array(P))])
        rows.append([0, 0, 0, 0, *P, *(-v * np.array(P))])
    _, s, Vt = np.linalg.svd(np.asarray(rows))
    P = Vt[-1].reshape(3, 4)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    scale = np.cbrt(np.linalg.det(P[:, :3]))
    if not np.isfinite(scale) or abs(scale) < 1e-12:
        return None
    R = _orthonormal(P[:, :3] / scale)
    return _c2w(R, P[:, 3] / scale)


def plane_pose(K, xyz, uv):
    """Camera_to_world from 4+ points on (or near) one plane via its homography, or None."""
    if len(xyz) < 4:
        return None
    centre = xyz.mean(axis=0)
    _, _, Vt = np.linalg.svd(xyz - centre)
    B = np.stack([Vt[0], Vt[1], np.cross(Vt[0], Vt[1])], axis=1)  # plane axes e1, e2 and normal, as columns
    ab = (xyz - centre) @ B[:, :2]
    x = _normalized(K, uv)
    rows = []
    for (a, b), (u, v) in zip(ab, x):
        rows.append([a, b, 1, 0, 0, 0, -u * a, -u * b, -u])
        rows.append([0, 0, 0, a, b, 1, -v * a, -v * b, -v])
    H = np.linalg.svd(np.asarray(rows))[2][-1].reshape(3, 3)
    norm = (np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1])) / 2
    if norm < 1e-12:
        return None
    H = H / norm
    if H[2, 2] < 0:  # the plane centre in front of the camera
        H = -H
    r1, r2 = H[:, 0], H[:, 1]
    Rp = _orthonormal(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    R = Rp @ B.T
    return _c2w(R, H[:, 2] - R @ centre)


def _angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def _refine(K, c2w0, xyz, uv, max_nfev=400):
    from scipy.optimize import least_squares
    fit = least_squares(_residual(K, c2w0, xyz, uv), np.zeros(6), x_scale='jac', max_nfev=max_nfev)
    return _pose(c2w0, fit.x)


def _errors(K, c2w, xyz, uv):
    """Pixel error per point; NaN for a point on or behind the camera plane (no pixel)."""
    pix, z = project(K, c2w, xyz)
    err = np.linalg.norm(pix - uv, axis=1)
    err[~(z > 0) | ~np.isfinite(err)] = np.nan
    return err, pix, z


def _px(value):
    return round(float(value), 2) if value is not None and np.isfinite(value) else None


def _stats(err, z):
    """median/max px over the points in front of the camera (None when there are none) and how many are behind."""
    if not len(err):
        return None
    seen = err[np.isfinite(err)]
    return dict(median_px=_px(np.median(seen)) if len(seen) else None, max_px=_px(np.max(seen)) if len(seen) else None,
                behind=int(np.count_nonzero(~(z > 0))))


def _held_median(err, held):
    seen = err[held][np.isfinite(err[held])]
    return {'held_out_median_px': _px(np.median(seen)) if len(seen) else None} if held.any() else {}


def _jacobian(K, c2w, xyz, scale):
    """Pixel residual Jacobian at the pose c2w itself (p = 0), translation columns in units of `scale` metres, so the
    rotation (rad) and translation columns compare (a turn of 1 rad and a move of one median depth both shift pixels
    by about f)."""
    h, cols = 1e-6, []
    for i in range(6):
        step = np.zeros(6)
        step[i] = h
        diff = (_pixels(K, c2w, xyz, step)[0] - _pixels(K, c2w, xyz, -step)[0]).ravel() / (2 * h)
        cols.append(diff * (scale if i >= 3 else 1.0))
    return np.stack(cols, axis=1)


def _determined(K, c2w, xyz, uv, scale):
    """(pose singular value ratio s[-1]/s[0], 1-sigma uncertainty or None). The uncertainty is the Gauss-Newton
    covariance of the pixel residuals from the SVD of the Jacobian at the fitted pose; None when 3 points fit exactly
    (no residual degrees of freedom) or the pose is not determined (a direction with no pixel effect: s ratio < RANK)."""
    J = _jacobian(K, c2w, xyz, scale)
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    ratio = float(s[-1] / s[0]) if s[0] > 0 else 0.0
    dof = 2 * len(xyz) - 6
    if dof <= 0 or ratio < RANK:
        return ratio, None
    err, _, _ = _errors(K, c2w, xyz, uv)
    sigma2 = float(np.nansum(err ** 2) / dof)
    cov = sigma2 * (Vt.T / s ** 2) @ Vt
    return ratio, dict(rotation_deg=round(float(np.degrees(np.sqrt(max(np.trace(cov[:3, :3]), 0)))), 3),
                       translation_m=round(float(scale * np.sqrt(max(np.trace(cov[3:, 3:]), 0))), 4))


def fit_frame(K, c2w0, size, names, xyz, uv, held_out=()):
    """One frame: refine its camera_to_world from the points not in `held_out`; report on all of them. Returns (row,
    fitted camera_to_world or None when no pose was determined)."""
    xyz, uv = np.asarray(xyz, float).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2)
    held = np.array([name in held_out for name in names], dtype=bool)
    fit_xyz, fit_uv = xyz[~held], uv[~held]
    n = len(fit_xyz)
    width, height = size
    row = dict(points=len(names), fit_points=n, held_out_points=int(held.sum()))
    flags = []
    err0 = None
    if c2w0 is not None and len(names):
        err0, _, z0 = _errors(K, c2w0, xyz, uv)
        row['before'] = dict(_stats(err0[~held], z0[~held]) or {}, **_held_median(err0, held))
    planar = collinear = False
    if n:
        lo, hi = np.clip(fit_uv.min(0), 0, size), np.clip(fit_uv.max(0), 0, size)
        row['coverage_pct'] = round(float(np.prod(hi - lo) / (width * height) * 100), 1)
        spread = np.linalg.svd(fit_xyz - fit_xyz.mean(0), compute_uv=False) if n >= 3 else np.zeros(3)
        collinear = bool(n >= 3 and spread[0] > 0 and spread[1] / spread[0] < FLAT)
        planar = bool(not collinear and n >= 4 and spread[0] > 0 and spread[2] / spread[0] < FLAT)
    else:
        row['coverage_pct'] = 0.0
    if n < MIN_POINTS:
        flags.append(f'no pose fit: {n} fit point(s); {MIN_POINTS} is the minimum and {SUGGESTED_POINTS}+ well-spread '
                     'points at varied depths constrain a pose')
        row.update(solved=False, flags=flags)
        if c2w0 is not None and len(names):
            row['residuals'] = _residual_rows(K, c2w0, names, xyz, uv, held)
        return row, None
    starts = [('given', c2w0)] if c2w0 is not None else []
    starts += [('dlt', None if planar or collinear else dlt_pose(K, fit_xyz, fit_uv)),
               ('plane', None if collinear else plane_pose(K, fit_xyz, fit_uv))]
    results = []
    for label, start in starts:
        if start is None or not np.isfinite(start).all():
            continue
        c2w = _refine(K, start, fit_xyz, fit_uv)
        err, _, z = _errors(K, c2w, fit_xyz, fit_uv)
        front = bool((z > 0).all())
        results.append((front, float(np.sqrt(np.nanmean(err ** 2))) if front else math.inf, label, c2w))
    if not results:
        flags.append('no starting pose: give camera_to_world_opencv, or 6+ points off one plane (4+ on one plane)'
                     + ('; the points lie near one line, which fixes no pose' if collinear else ''))
        row.update(solved=False, flags=flags)
        return row, None
    results.sort(key=lambda r: (not r[0], r[1]))
    front, rms, label, c2w = results[0]
    err, pix, z = _errors(K, c2w, xyz, uv)
    depth = z[z > 0]
    scale = float(np.median(depth)) if depth.size else 1.0
    ratio, uncertainty = _determined(K, c2w, fit_xyz, fit_uv, scale)
    determined = ratio >= RANK
    row.update(solved=determined, start=label,
               after=dict(_stats(err[~held], z[~held]), **_held_median(err, held)))
    if held.any():
        row['held_out'] = [dict(point=names[i], before_px=_px(err0[i]) if err0 is not None else None,
                                after_px=_px(err[i])) for i in np.flatnonzero(held)]
    loo_by_point = {}
    if determined and n >= MIN_POINTS + 1:  # leave-one-out: each fit point predicted by a pose fitted without it
        loo = []
        for i in range(n):
            keep = np.arange(n) != i
            other = _refine(K, c2w, fit_xyz[keep], fit_uv[keep], max_nfev=100)
            loo.append(float(_errors(K, other, fit_xyz[i:i + 1], fit_uv[i:i + 1])[0][0]))
        seen = [v for v in loo if np.isfinite(v)]
        row['leave_one_out'] = dict(median_px=_px(np.median(seen)) if seen else None,
                                    max_px=_px(np.max(seen)) if seen else None)
        loo_by_point = dict(zip(np.flatnonzero(~held), loo))
    row['uncertainty'] = uncertainty
    row['depth_m'] = [round(float(depth.min()), 3), round(float(depth.max()), 3)] if len(depth) else None
    if c2w0 is not None:
        row['moved'] = dict(translation_m=round(float(np.linalg.norm(c2w[:3, 3] - c2w0[:3, 3])), 4),
                            rotation_deg=round(_angle_deg(c2w0[:3, :3], c2w[:3, :3]), 2))
    if determined:
        row['camera_to_world_opencv'] = [[round(float(v), 6) for v in r] for r in c2w]
    # Advice (plain observations; no verdict).
    if not determined:
        flags.append('pose not determined: some turn or move of the camera leaves every fit pixel in place'
                     + (' (the points lie near one line: the camera can roll about it)' if collinear else '')
                     + '; add points off that ' + ('line' if collinear else 'set') + ' (nothing written for this frame)')
    elif collinear:
        flags.append('points lie near one line: add points off it')
    if n < SUGGESTED_POINTS:
        flags.append(f'few points ({n}): {SUGGESTED_POINTS}+ well-spread points at varied depths constrain a pose')
    if row['coverage_pct'] < 15:
        flags.append(f"points cover {row['coverage_pct']}% of the image: spread them across it")
    if planar:
        flags.append('points lie near one plane: add off-plane points if the pose is unstable')
    if not front:
        flags.append(f"{row['after']['behind']} point(s) behind the camera in every fit: check xyz and the axes")
    if determined and uncertainty is None:
        flags.append('3 points fit exactly: no error estimate; add points')
    elif uncertainty and (uncertainty['rotation_deg'] > 2 or uncertainty['translation_m'] > 0.05 * scale):
        flags.append(f"unstable: about {uncertainty['rotation_deg']} deg and {uncertainty['translation_m']} m (1 sigma)")
    rivals = [r for r in results[1:] if r[0] == front and r[1] <= 2 * rms + 1 and (
        _angle_deg(r[3][:3, :3], c2w[:3, :3]) > 5 or np.linalg.norm(r[3][:3, 3] - c2w[:3, 3]) > 0.1 * scale)]
    if determined and rivals:
        other = rivals[0][3]
        flags.append(f"ambiguous: another pose fits about as well ({_angle_deg(other[:3, :3], c2w[:3, :3]):.1f} deg, "
                     f"{np.linalg.norm(other[:3, 3] - c2w[:3, 3]):.2f} m away); add points")
    loo_med, after_med = (row.get('leave_one_out') or {}).get('median_px'), row['after']['median_px']
    if loo_med is not None and after_med is not None and loo_med > 2 * after_med + 2:
        flags.append('leave-one-out error well above the fit error: the pose follows individual points; add points')
    row['flags'] = flags
    row['residuals'] = _residual_rows(K, c2w, names, xyz, uv, held, loo_by_point)
    return row, (c2w if determined else None)


def _residual_rows(K, c2w, names, xyz, uv, held, loo=None):
    """Per point, worst first (points behind the camera first: no pixel, error_px None)."""
    err, pix, z = _errors(K, c2w, xyz, uv)
    rows = [dict(point=names[i], uv=[round(float(v), 1) for v in uv[i]],
                 projected=[round(float(v), 1) for v in pix[i]] if np.isfinite(err[i]) else None,
                 error_px=_px(err[i]), depth_m=round(float(z[i]), 3), held_out=bool(held[i]),
                 **({'leave_one_out_px': _px(loo[i])} if loo and i in loo else {}))
            for i in range(len(names))]
    return sorted(rows, key=lambda r: -math.inf if r['error_px'] is None else -r['error_px'])[:RESIDUAL_ROWS]


def _matrix(value, n, what):
    M = np.asarray(value, dtype=float)
    if M.shape != (n, n) or not np.isfinite(M).all():
        raise ValueError(f'{what}: a finite {n}x{n} matrix')
    return M


def intrinsics_problem(value):
    """The first malformed field of {fx, fy?, cx, cy} (finite pixels, fx and fy > 0), or None."""
    if not isinstance(value, dict):
        return 'intrinsics: {fx, fy?, cx, cy} in pixels'
    for key in ('fx', 'fy', 'cx', 'cy'):
        v = value.get(key)
        if v is None and key == 'fy':
            continue
        if type(v) not in (int, float) or not math.isfinite(v) or (key in ('fx', 'fy') and v <= 0):
            return f'intrinsics.{key}: a finite number of pixels' + (' > 0' if key in ('fx', 'fy') else '')
    return None


def _intrinsics(value):
    problem = intrinsics_problem(value)
    if problem:
        raise ValueError(problem)
    fx = float(value['fx'])
    return np.array([[fx, 0, float(value['cx'])], [0, float(value.get('fy', fx)), float(value['cy'])], [0, 0, 1]])


def _row_camera(row, estimate, given_k):
    """(K or None, c2w or None) of one cameras-file row. Rows the shared reader accepted come from it; a row it leaves out
    (a null matrix) keeps the matrix it has, checked here, so a known K fits a frame that has no pose yet."""
    if estimate:
        K, c2w0 = np.asarray(estimate['K']), np.asarray(estimate['c2w'])
    else:
        K = _matrix(row['intrinsic_matrix'], 3, 'intrinsic_matrix') if row.get('intrinsic_matrix') is not None else None
        c2w0 = None
        if row.get('camera_to_world_opencv') is not None:
            c2w0 = _matrix(row['camera_to_world_opencv'], 4, 'camera_to_world_opencv')
            R = c2w0[:3, :3]
            if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) <= 0:
                raise ValueError('camera_to_world_opencv rotation is not a rotation')
        if K is not None and (K[0, 0] <= 0 or K[1, 1] <= 0):
            raise ValueError('intrinsic_matrix fx and fy must be positive')
    return (given_k if given_k is not None else K), c2w0


def fit(request):
    """The request of the module docstring -> the ars.camera-fit.v1 result (and the out file when a frame is solved).
    Raises ValueError (or OSError) for a cameras file or request it cannot use."""
    from ars.base.contracts.render.camera_estimates import read_estimates
    path = Path(request['cameras'])
    # The reader CAM-01 and compare_frames [N, "estimated"] share: the same files are accepted and refused here.
    estimates = read_estimates(path, request.get('evidence_frames') or ())
    data = json.loads(path.read_text(encoding='utf-8'))
    rows = {r['frame_id']: r for r in data['frames'] if isinstance(r, dict)}  # also rows without an estimate yet
    given_k = _intrinsics(request['intrinsics']) if request.get('intrinsics') else None
    held_out = set(request.get('held_out') or ())
    by_frame = {}
    for index, point in enumerate(request.get('correspondences') or []):
        name = str(point.get('point', f'p{index}'))
        for obs in point['observations']:
            by_frame.setdefault(int(obs['frame']), []).append((name, point['xyz'], obs['uv']))
    frames = [int(f) for f in request['frames']] if request.get('frames') else sorted(by_frame)
    missing = [f for f in frames if f not in rows]
    if missing:
        raise ValueError(f'no camera row for frames {missing} in {path.name} (frame_ids {sorted(rows)[:20]})')
    out_rows, fitted = [], {}
    for number in frames:
        row = rows[number]
        try:
            width, height = row.get('width'), row.get('height')
            if type(width) is not int or type(height) is not int or width < 1 or height < 1:
                raise ValueError('width and height must be positive integers')
            K, c2w0 = _row_camera(row, estimates.get(number), given_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'frame {number} camera row: {exc}') from None
        if K is None:
            out_rows.append(dict(frame=number, solved=False, flags=['no intrinsics: give intrinsics {fx, cx, cy}']))
            continue
        obs = by_frame.get(number, [])
        result, c2w = fit_frame(K, c2w0, (width, height), [o[0] for o in obs], [o[1] for o in obs],
                                [o[2] for o in obs], held_out)
        out_rows.append(dict(frame=number, **result))
        if c2w is not None:
            fitted[number] = (c2w, K)
    result = dict(schema=SCHEMA, cameras=dict(path=str(path), sha256=_sha256(path)), frames=out_rows)
    if request.get('out'):
        result['out'] = None  # no frame solved: nothing written
        if fitted:
            target = Path(request['out'])
            for item in data['frames']:
                if isinstance(item, dict) and item.get('frame_id') in fitted:
                    c2w, K = fitted[item['frame_id']]
                    item['camera_to_world_opencv'] = [[float(v) for v in r] for r in c2w]
                    if given_k is not None or item.get('intrinsic_matrix') is None:
                        item['intrinsic_matrix'] = K.tolist()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(data, indent=1, allow_nan=False) + '\n', encoding='utf-8')
            result['out'] = dict(path=str(target), sha256=_sha256(target), frames=sorted(fitted))
    json.dumps(result, allow_nan=False)  # every number finite (None where there is none)
    return result


def _sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
