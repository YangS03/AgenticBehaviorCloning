"""Crease, fold-line, layer-count, flatness, alignment and outline probes for thin sheets (pure numpy), and `Crease`, the
libuipc extension (backends/uipc/extension.py) that applies scored creases and publishes these readouts.

Signed dihedral angles follow the sheet rest-normal (+Z in local XY) convention:
  theta > 0: valley fold (adjacent +normal faces fold towards each other);
  theta < 0: mountain fold (adjacent -normal faces fold towards each other);
  theta = 0: flat.
"""
from __future__ import annotations

import math
import numpy as np

from ars.world.physics.backends.uipc.extension import UipcExtension


def hinge_topology(faces: np.ndarray) -> np.ndarray:
    """Interior edge hinges as int64 [m, 4] rows (e0, e1, opp0, opp1): triangle 0 is (e0, e1, opp0) and triangle 1 is
    (e1, e0, opp1), both CCW in the sheet's rest plane so their normals agree (+Z) when flat."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    directed: dict[tuple[int, int], int] = {}
    for a, b, c in faces:
        a, b, c = int(a), int(b), int(c)
        directed[(a, b)] = c
        directed[(b, c)] = a
        directed[(c, a)] = b
    rows = []
    for (u, v), opp0 in directed.items():
        if u < v and (v, u) in directed:
            rows.append((u, v, opp0, directed[(v, u)]))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 4)


def dihedral_angles(vertices: np.ndarray, hinges: np.ndarray) -> np.ndarray:
    """Signed bend angle theta [rad] in [-pi, pi] for each interior hinge (+ valley, - mountain, 0 flat)."""
    if len(hinges) == 0:
        return np.zeros(0, dtype=np.float64)
    p = np.asarray(vertices, dtype=np.float64)
    p0, p1 = p[hinges[:, 0]], p[hinges[:, 1]]
    opp0, opp1 = p[hinges[:, 2]], p[hinges[:, 3]]
    e = p1 - p0
    e_len = np.linalg.norm(e, axis=1, keepdims=True)
    e_hat = np.divide(e, e_len, out=np.zeros_like(e), where=e_len > 1e-12)
    n0 = np.cross(e, opp0 - p0)
    n1 = np.cross(-e, opp1 - p1)
    n0_len = np.linalg.norm(n0, axis=1, keepdims=True)
    n1_len = np.linalg.norm(n1, axis=1, keepdims=True)
    valid = (e_len[:, 0] > 1e-12) & (n0_len[:, 0] > 1e-12) & (n1_len[:, 0] > 1e-12)
    n0 = np.divide(n0, n0_len, out=np.zeros_like(n0), where=n0_len > 1e-12)
    n1 = np.divide(n1, n1_len, out=np.zeros_like(n1), where=n1_len > 1e-12)
    cos_t = np.clip(np.einsum('ij,ij->i', n0, n1), -1., 1.)
    sin_t = -np.einsum('ij,ij->i', np.cross(n0, n1), e_hat)
    theta = np.arctan2(sin_t, cos_t)
    theta[~valid] = 0.
    return theta


def apply_scored_creases(rest_uv: np.ndarray, edge_topo: np.ndarray, base_stiffness: float,
                         base_yield: float | None, creases, *, align_cos: float = .85):
    """Per-edge (stiffness, yield) arrays after applying ScoredCrease lines in local rest XY [m].

    An edge matches a ScoredCrease when its midpoint lies within width/2 of the segment and its direction satisfies
    |cos(angle)| >= align_cos (default ~32 deg)."""
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    edges = np.asarray(edge_topo, dtype=np.int64).reshape(-1, 2)
    stiffness = np.full(len(edges), float(base_stiffness), dtype=np.float64)
    yields = None if base_yield is None else np.full(len(edges), float(base_yield), dtype=np.float64)
    if not creases or len(edges) == 0:
        return stiffness, yields
    p0, p1 = uv[edges[:, 0]], uv[edges[:, 1]]
    mid = .5 * (p0 + p1)
    ev = p1 - p0
    el = np.linalg.norm(ev, axis=1, keepdims=True)
    ehat = np.divide(ev, el, out=np.zeros_like(ev), where=el > 1e-12)
    for crease in creases:
        a = np.asarray(crease.start, dtype=np.float64)
        b = np.asarray(crease.end, dtype=np.float64)
        ab = b - a
        seg_len = float(np.linalg.norm(ab))
        if seg_len <= 1e-12:
            continue
        dir_c = ab / seg_len
        rel = mid - a
        proj = np.clip(rel @ dir_c, 0., seg_len)
        closest = a + proj[:, None] * dir_c[None, :]
        dist = np.linalg.norm(mid - closest, axis=1)
        aligned = np.abs(ehat @ dir_c) >= align_cos
        mask = (dist <= .5 * crease.width) & aligned
        stiffness[mask] = np.minimum(stiffness[mask], float(base_stiffness) * float(crease.stiffness_scale))
        if yields is not None and crease.yield_angle is not None:
            yields[mask] = np.minimum(yields[mask], float(crease.yield_angle))
    return stiffness, yields


def _panel_fold_angle(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray,
                      origin: np.ndarray, direction: np.ndarray, along_range: tuple[float, float],
                      band: float, strip: float) -> float | None:
    """Unsigned panel-to-panel fold angle [0, pi] across a crease line (origin, direction) in rest XY.

    Evaluated per slice along the crease and combined by median so subsequent crossing folds (e.g. a quarter fold
    flipping half of the first crease upside down) never cancel opposing normals."""
    v = np.asarray(vertices, dtype=np.float64)
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    f = np.asarray(faces, dtype=np.int64)
    tri_uv = uv[f].mean(axis=1)
    rel = tri_uv - origin[None, :]
    n_line = np.array([-direction[1], direction[0]], dtype=np.float64)
    along = rel @ direction
    perp = rel @ n_line
    a_lo, a_hi = along_range
    in_span = (along >= a_lo) & (along <= a_hi)
    left_mask = in_span & (perp > band) & (perp <= band + strip)
    right_mask = in_span & (perp < -band) & (perp >= -(band + strip))
    if not (np.any(left_mask) and np.any(right_mask)):
        return None
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n_bins = max(1, min(8, int(round((a_hi - a_lo) / max(strip * .75, 1e-4)))))
    edges = np.linspace(a_lo, a_hi, n_bins + 1)
    angles = []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        in_bin = (along >= lo) & (along <= hi if k == n_bins - 1 else along < hi)
        lm = left_mask & in_bin
        rm = right_mask & in_bin
        if not (np.any(lm) and np.any(rm)):
            continue
        nl = normals[lm].sum(axis=0)
        nr = normals[rm].sum(axis=0)
        ll, lr = float(np.linalg.norm(nl)), float(np.linalg.norm(nr))
        if ll > 1e-12 and lr > 1e-12:
            cos_a = float(np.clip(np.dot(nl / ll, nr / lr), -1., 1.))
            angles.append(math.acos(cos_a))
    if not angles:
        return None
    return float(np.median(angles))


def _barycentric_eval(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray,
                      query_uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D world positions at 2D rest_uv query points via barycentric interpolation on (rest_uv, faces)."""
    v = np.asarray(vertices, dtype=np.float64)
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    f = np.asarray(faces, dtype=np.int64)
    q = np.asarray(query_uv, dtype=np.float64).reshape(-1, 2)
    out = np.zeros((len(q), 3), dtype=np.float64)
    valid = np.zeros(len(q), dtype=bool)
    if len(q) == 0 or len(f) == 0:
        return out, valid
    a = uv[f[:, 0]]
    b = uv[f[:, 1]]
    c = uv[f[:, 2]]
    v0 = b - a
    v1 = c - a
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok_tri = np.abs(det) > 1e-14
    a, v0, v1, det, f_ok = a[ok_tri], v0[ok_tri], v1[ok_tri], det[ok_tri], f[ok_tri]
    inv_det = 1.0 / det
    va, vb, vc = v[f_ok[:, 0]], v[f_ok[:, 1]], v[f_ok[:, 2]]
    eps = 1e-7
    for idx, pt in enumerate(q):
        rel = pt[None, :] - a
        u = (rel[:, 0] * v1[:, 1] - rel[:, 1] * v1[:, 0]) * inv_det
        w = (v0[:, 0] * rel[:, 1] - v0[:, 1] * rel[:, 0]) * inv_det
        s = 1.0 - u - w
        hits = np.flatnonzero((u >= -eps) & (w >= -eps) & (s >= -eps))
        if len(hits):
            ti = int(hits[0])
            out[idx] = s[ti] * va[ti] + u[ti] * vb[ti] + w[ti] * vc[ti]
            valid[idx] = True
    return out, valid


def rest_uv_samples(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray, n: int = 7) -> dict:
    """Compact n x n rest-UV grid (default n=7: hits 0, 1/6, 1/3, 1/2, 2/3, 5/6, 1 exactly) of world 3D points."""
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    if len(uv) == 0:
        return dict(n=0, u=[0., 0.], v=[0., 0.], xyz=[])
    u0, v0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    u1, v1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    us = np.linspace(u0, u1, n)
    vs = np.linspace(v0, v1, n)
    gu, gv = np.meshgrid(us, vs, indexing='ij')
    pts = np.column_stack((gu.ravel(), gv.ravel()))
    xyz, valid = _barycentric_eval(vertices, uv, faces, pts)
    rows = [[round(float(c), 5) for c in xyz[i]] if valid[i] else None for i in range(len(pts))]
    return dict(n=int(n), u=[round(u0, 6), round(u1, 6)], v=[round(v0, 6), round(v1, 6)], xyz=rows)


def edge_alignment_across_line(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray,
                               origin: np.ndarray, direction: np.ndarray) -> tuple[float, float]:
    """Max and mean 3D Euclidean distance [m] between sheet boundary vertices and their reflections across (origin, direction)."""
    v = np.asarray(vertices, dtype=np.float64)
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0:
        return 0., 0.
    counts: dict[tuple[int, int], int] = {}
    for a, b, c in f:
        for p, q in ((a, b), (b, c), (c, a)):
            key = (int(min(p, q)), int(max(p, q)))
            counts[key] = counts.get(key, 0) + 1
    bverts = sorted({i for (u, w), cnt in counts.items() if cnt == 1 for i in (u, w)})
    if not bverts:
        return 0., 0.
    o = np.asarray(origin, dtype=np.float64)[:2]
    d = np.asarray(direction, dtype=np.float64)[:2]
    dn = float(np.linalg.norm(d))
    if dn <= 1e-12:
        return 0., 0.
    d = d / dn
    n_line = np.array([-d[1], d[0]], dtype=np.float64)
    diag = float(np.linalg.norm(np.ptp(uv, axis=0)))
    bv = np.asarray(bverts, dtype=np.int64)
    p_uv = uv[bv]
    perp = (p_uv - o[None, :]) @ n_line
    keep = np.abs(perp) >= .05 * diag
    if not np.any(keep):
        return diag, diag
    bv, p_uv, perp = bv[keep], p_uv[keep], perp[keep]
    ref_uv = p_uv - 2.0 * perp[:, None] * n_line[None, :]
    ref_xyz, valid = _barycentric_eval(v, uv, f, ref_uv)
    if not np.any(valid):
        return diag, diag
    dists = np.linalg.norm(v[bv[valid]] - ref_xyz[valid], axis=1)
    return float(dists.max()), float(dists.mean())


def detect_creases(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray, hinges: np.ndarray, *,
                   threshold_rad: float = .35, min_span_frac: float = .22) -> list[dict]:
    """Detect crease lines in rest XY and world 3D, sorted by |angle_rad| descending.

    Separates valley (+theta) and mountain (-theta) creases and clusters aligned creased edges into lines so crossing
    folds (e.g. quarter fold) are reported as distinct creases without cancelling."""
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    v = np.asarray(vertices, dtype=np.float64)
    if len(hinges) == 0:
        return []
    theta = dihedral_angles(v, hinges)
    active = np.flatnonzero(np.abs(theta) >= threshold_rad)
    if len(active) == 0:
        return []

    e0, e1 = hinges[:, 0], hinges[:, 1]
    rest_vec = uv[e1] - uv[e0]
    rest_len = np.linalg.norm(rest_vec, axis=1)
    mean_edge = float(rest_len.mean()) if len(rest_len) else .01
    uv_span = np.ptp(uv, axis=0)
    min_span = max(2. * mean_edge, float(min_span_frac) * float(min(uv_span[0], uv_span[1])))
    band = max(1.5 * mean_edge, .012)
    strip = max(2.5 * mean_edge, .025)

    mids_uv = .5 * (uv[e0] + uv[e1])
    mids_w = .5 * (v[e0] + v[e1])
    dirs_uv = np.divide(rest_vec, rest_len[:, None], out=np.zeros_like(rest_vec), where=rest_len[:, None] > 1e-12)
    weights = np.abs(theta) * rest_len

    creases = []
    remaining = set(int(i) for i in active)
    while remaining:
        seed = max(remaining, key=lambda idx: weights[idx])
        sign_val = 1 if theta[seed] > 0 else -1
        cand = np.array([i for i in remaining if (theta[i] > 0) == (sign_val > 0)], dtype=np.int64)
        o = mids_uv[seed].copy()
        d = dirs_uv[seed].copy()
        for _ in range(2):
            rel = mids_uv[cand] - o[None, :]
            perp = np.abs(rel[:, 0] * (-d[1]) + rel[:, 1] * d[0])
            aligned = np.abs(dirs_uv[cand] @ d) >= .65
            sel = cand[(perp <= band) & aligned]
            if len(sel) == 0:
                break
            w = weights[sel]
            o = (mids_uv[sel] * w[:, None]).sum(axis=0) / w.sum()
            pts = mids_uv[sel] - o[None, :]
            cov = (pts * w[:, None]).T @ pts
            vals, vecs = np.linalg.eigh(cov)
            if vals[-1] > 1e-10:
                d_new = vecs[:, -1]
                d = d_new / np.linalg.norm(d_new)
            else:
                ed = dirs_uv[sel] * np.sign((dirs_uv[sel] @ d)[:, None] + 1e-12)
                mean_d = (ed * w[:, None]).sum(axis=0)
                if np.linalg.norm(mean_d) > 1e-12:
                    d = mean_d / np.linalg.norm(mean_d)
        rel = mids_uv[cand] - o[None, :]
        perp_all = np.abs(rel[:, 0] * (-d[1]) + rel[:, 1] * d[0])
        aligned = np.abs(dirs_uv[cand] @ d) >= .65
        sel = cand[(perp_all <= band) & aligned]
        if len(sel) == 0:
            remaining.discard(seed)
            continue
        for i in sel:
            remaining.discard(int(i))
        # Expand cluster to absorb adjacent parallel diagonals along the same crease band so they do not form duplicates.
        absorb = cand[(perp_all <= 1.2 * band) & (np.abs(dirs_uv[cand] @ d) >= .4)]
        for i in absorb:
            remaining.discard(int(i))

        # Keep edges carrying significant fraction of this crease's peak dihedral so weak unrelated ripples across
        # an intersecting fold do not drag the crease endpoints or skew its straightness fit.
        peak_theta = float(np.abs(theta[sel]).max())
        core = sel[np.abs(theta[sel]) >= max(float(threshold_rad), 0.35 * peak_theta)]
        if len(core):
            sel = core
            w = weights[sel]
            o = (mids_uv[sel] * w[:, None]).sum(axis=0) / w.sum()
            pts = mids_uv[sel] - o[None, :]
            cov = (pts * w[:, None]).T @ pts
            vals, vecs = np.linalg.eigh(cov)
            if vals[-1] > 1e-10:
                d_new = vecs[:, -1]
                d = d_new / np.linalg.norm(d_new)

        e_pts = np.concatenate((uv[e0[sel]], uv[e1[sel]]), axis=0)
        proj = (e_pts - o[None, :]) @ d
        a_lo, a_hi = float(proj.min()), float(proj.max())
        length = a_hi - a_lo
        if length < min_span:
            continue

        sheet_proj = (uv - o[None, :]) @ d
        sheet_span = float(sheet_proj.max() - sheet_proj.min())
        span_frac = float(min(1.0, length / max(sheet_span, 1e-12)))

        # Straightness in rest XY: perpendicular distance of creased edge midpoints to fitted line (o, d).
        n_uv = np.array([-d[1], d[0]], dtype=np.float64)
        perp_uv = np.abs((mids_uv[sel] - o[None, :]) @ n_uv)
        rest_straight_max = float(perp_uv.max()) if len(perp_uv) else 0.
        rest_straight_rms = float(np.sqrt(np.mean(perp_uv * perp_uv))) if len(perp_uv) else 0.
        rest_p0 = o + a_lo * d
        rest_p1 = o + a_hi * d

        # World-space crease line fit (weighted PCA of deformed edge midpoints).
        w = weights[sel]
        wo = (mids_w[sel] * w[:, None]).sum(axis=0) / w.sum()
        wpts = mids_w[sel] - wo[None, :]
        wcov = (wpts * w[:, None]).T @ wpts
        wvals, wvecs = np.linalg.eigh(wcov)
        if wvals[-1] > 1e-10:
            wd = wvecs[:, -1] / np.linalg.norm(wvecs[:, -1])
        else:
            we = v[e1[sel[0]]] - v[e0[sel[0]]]
            wd = we / max(float(np.linalg.norm(we)), 1e-12)
        wproj_v = wpts @ wd
        wperp = np.linalg.norm(wpts - wproj_v[:, None] * wd[None, :], axis=1)
        world_straight_max = float(wperp.max()) if len(wperp) else 0.
        world_p0 = wo + float(wproj_v.min()) * wd
        world_p1 = wo + float(wproj_v.max()) * wd

        edge_max = float(np.max(np.abs(theta[sel])))
        panel_ang = _panel_fold_angle(v, uv, faces, o, d, (a_lo, a_hi), band, strip)
        fold_ang = max(edge_max, panel_ang) if panel_ang is not None else edge_max
        align_max, align_mean = edge_alignment_across_line(v, uv, faces, o, d)
        creases.append(dict(
            sign='valley' if sign_val > 0 else 'mountain',
            angle_rad=round(float(sign_val * fold_ang), 4),
            angle_deg=round(float(math.degrees(sign_val * fold_ang)), 2),
            edge_max_angle_rad=round(edge_max, 4),
            rest_origin=[round(float(o[0]), 5), round(float(o[1]), 5)],
            rest_direction=[round(float(d[0]), 5), round(float(d[1]), 5)],
            rest_endpoints=[[round(float(rest_p0[0]), 5), round(float(rest_p0[1]), 5)],
                            [round(float(rest_p1[0]), 5), round(float(rest_p1[1]), 5)]],
            world_origin=[round(float(wo[0]), 5), round(float(wo[1]), 5), round(float(wo[2]), 5)],
            world_direction=[round(float(wd[0]), 5), round(float(wd[1]), 5), round(float(wd[2]), 5)],
            world_endpoints=[[round(float(c), 5) for c in world_p0], [round(float(c), 5) for c in world_p1]],
            length_m=round(length, 5),
            span_frac=round(span_frac, 4),
            straightness_m=round(rest_straight_max, 5),
            straightness_rms_m=round(rest_straight_rms, 5),
            world_straightness_m=round(world_straight_max, 5),
            edge_alignment_m=round(align_max, 5),
            edge_alignment_mean_m=round(align_mean, 5),
        ))

    creases.sort(key=lambda c: abs(c['angle_rad']), reverse=True)
    return creases


def layer_counts(vertices: np.ndarray, faces: np.ndarray, *, cell: float | None = None,
                 query_xy: tuple[float, float] | None = None) -> tuple[int, int, float, int | None]:
    """Vertical overlap layer counts in world XY via exact triangle rasterisation.

    Returns `(median_layers, peak_layers, projected_area_m2, query_layers)` where `peak_layers` is the highest layer
    count covering at least 12% of the occupied footprint (filtering boundary/fold-tip slivers)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    xy = v[:, :2]
    if len(f) == 0:
        return 0, 0, 0., (0 if query_xy is not None else None)
    if cell is None:
        span = float(max(xy[:, 0].max() - xy[:, 0].min(), xy[:, 1].max() - xy[:, 1].min(), 1e-3))
        cell = min(.005, max(.0015, span / 48.))
    lo_all = xy.min(axis=0)
    hi_all = xy.max(axis=0)
    # Offset grid origin by an irrational fraction of cell so triangle edges never align with cell centres.
    origin = lo_all - np.array([.371 * cell, .61803 * cell])
    nx = max(1, int(math.ceil((hi_all[0] - origin[0]) / cell)) + 1)
    ny = max(1, int(math.ceil((hi_all[1] - origin[1]) / cell)) + 1)
    grid = np.zeros((ny, nx), dtype=np.int32)
    q_count = 0 if query_xy is not None else None
    q_pt = np.asarray(query_xy, dtype=np.float64) if query_xy is not None else None

    for a_i, b_i, c_i in f:
        a, b, c = xy[a_i], xy[b_i], xy[c_i]
        det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(det) < 1e-10:
            continue
        if det < 0:
            b, c = c, b
            det = -det
        if q_pt is not None:
            e0 = (b[0] - a[0]) * (q_pt[1] - a[1]) - (b[1] - a[1]) * (q_pt[0] - a[0])
            e1 = (c[0] - b[0]) * (q_pt[1] - b[1]) - (c[1] - b[1]) * (q_pt[0] - b[0])
            e2 = (a[0] - c[0]) * (q_pt[1] - c[1]) - (a[1] - c[1]) * (q_pt[0] - c[0])
            if e0 >= 0. and e1 >= 0. and e2 >= 0.:
                q_count += 1
        lo = np.maximum(0, np.floor((np.minimum(np.minimum(a, b), c) - origin) / cell).astype(int))
        hi = np.minimum([nx, ny], np.ceil((np.maximum(np.maximum(a, b), c) - origin) / cell).astype(int) + 1)
        if lo[0] >= hi[0] or lo[1] >= hi[1]:
            continue
        xs = origin[0] + (np.arange(lo[0], hi[0]) + .5) * cell
        ys = origin[1] + (np.arange(lo[1], hi[1]) + .5) * cell
        gx, gy = np.meshgrid(xs, ys)
        inside = (
            ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0]) >= 0.)
            & ((c[0] - b[0]) * (gy - b[1]) - (c[1] - b[1]) * (gx - b[0]) >= 0.)
            & ((a[0] - c[0]) * (gy - c[1]) - (a[1] - c[1]) * (gx - c[0]) >= 0.)
        )
        grid[lo[1]:hi[1], lo[0]:hi[0]] += inside.astype(np.int32)

    occ = grid[grid > 0]
    if len(occ) == 0:
        return 0, 0, 0., q_count
    area = float(len(occ) * cell * cell)
    median_l = int(round(float(np.median(occ))))
    vals, cnts = np.unique(occ, return_counts=True)
    robust = vals[cnts >= max(1, int(math.ceil(.12 * len(occ))))]
    peak_l = int(robust.max()) if len(robust) else int(vals.max())
    return median_l, peak_l, area, q_count


def sheet_flatness(vertices: np.ndarray) -> tuple[float, float, float]:
    """Out-of-plane flatness metrics [m]: (height_span_z, plane_thickness, plane_rms)."""
    v = np.asarray(vertices, dtype=np.float64)
    if len(v) < 3:
        return 0., 0., 0.
    height_span = float(v[:, 2].max() - v[:, 2].min())
    centered = v - v.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    proj = centered @ normal
    thickness = float(proj.max() - proj.min())
    rms = float(np.sqrt(np.mean(proj * proj)))
    return height_span, thickness, rms


def panel_flatness(vertices: np.ndarray, rest_uv: np.ndarray, faces: np.ndarray, creases: list[dict],
                   mean_edge: float) -> tuple[int, float, float]:
    """Per-panel flatness across clean full-span creases: `(panel_count, max_thickness_m, max_rms_m)`.

    Only full-span straight creases (`span_frac >= 0.65`, `straightness_m <= max(0.015, 2.5*edge)`, up to 4) split
    panels, so crumpled wrinkles cannot disguise themselves as tiny flat facets."""
    v = np.asarray(vertices, dtype=np.float64)
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    f = np.asarray(faces, dtype=np.int64)
    if len(f) == 0 or len(v) < 3:
        return 0, 0., 0.
    str_lim = max(.015, 2.5 * mean_edge)
    straight = [c for c in creases if c.get('straightness_m', 1.) <= str_lim]
    clean = [c for c in straight if c.get('span_frac', 0.) >= .65]
    # Intersecting folds (e.g. quarter across half) flip sign across the earlier crease into two collinear halves.
    partials = [c for c in straight if .25 <= c.get('span_frac', 0.) < .65]
    used: set[int] = set()
    for i, a in enumerate(partials):
        if i in used:
            continue
        da = np.asarray(a['rest_direction'], dtype=np.float64)
        oa = np.asarray(a['rest_origin'], dtype=np.float64)
        na = np.array([-da[1], da[0]], dtype=np.float64)
        for j in range(i + 1, len(partials)):
            if j in used or partials[j].get('sign') == a.get('sign'):
                continue
            b = partials[j]
            db = np.asarray(b['rest_direction'], dtype=np.float64)
            ob = np.asarray(b['rest_origin'], dtype=np.float64)
            if abs(float(da @ db)) < math.cos(math.radians(15.)):
                continue
            if abs(float((ob - oa) @ na)) > max(.015, 2. * mean_edge):
                continue
            if float(a.get('span_frac', 0.)) + float(b.get('span_frac', 0.)) >= .65:
                clean.append(dict(rest_origin=((oa + ob) * .5).tolist(), rest_direction=da.tolist()))
                used.update((i, j))
                break
    clean = clean[:4]
    if not clean:
        _, thick, rms = sheet_flatness(v)
        return 1, thick, rms

    tri_uv = uv[f].mean(axis=1)
    tri_area = 0.5 * np.abs(
        (uv[f[:, 1], 0] - uv[f[:, 0], 0]) * (uv[f[:, 2], 1] - uv[f[:, 0], 1])
        - (uv[f[:, 1], 1] - uv[f[:, 0], 1]) * (uv[f[:, 2], 0] - uv[f[:, 0], 0])
    )
    total_area = float(tri_area.sum())
    band = 1.5 * mean_edge
    keep = np.ones(len(f), dtype=bool)
    codes = np.zeros(len(f), dtype=np.int32)
    for bit, c in enumerate(clean):
        o = np.asarray(c['rest_origin'], dtype=np.float64)
        d = np.asarray(c['rest_direction'], dtype=np.float64)
        n = np.array([-d[1], d[0]], dtype=np.float64)
        perp = (tri_uv - o[None, :]) @ n
        keep &= np.abs(perp) >= band
        codes |= ((perp >= 0.).astype(np.int32) << bit)

    max_thick, max_rms, count = 0., 0., 0
    for code in np.unique(codes[keep]):
        mask = keep & (codes == code)
        if float(tri_area[mask].sum()) < .05 * total_area:
            continue
        pts = v[np.unique(f[mask])]
        if len(pts) < 3:
            continue
        _, thick, rms = sheet_flatness(pts)
        max_thick = max(max_thick, thick)
        max_rms = max(max_rms, rms)
        count += 1
    if count == 0:
        _, thick, rms = sheet_flatness(v)
        return 1, thick, rms
    return count, max_thick, max_rms


def outline_2d(vertices: np.ndarray, proj_area: float) -> tuple[float, float, float, float]:
    """Minimum-area 2D OBB in world XY: `(long_side_m, short_side_m, rectangularity, aspect)`."""
    xy = np.asarray(vertices, dtype=np.float64)[:, :2]
    if len(xy) < 3:
        return 0., 0., 0., 1.
    # Andrew's monotone chain 2D convex hull.
    pts = np.unique(np.round(xy, 7), axis=0)
    if len(pts) < 3:
        span = np.ptp(xy, axis=0)
        lo, hi = float(min(span)), float(max(span))
        return hi, lo, 0., hi / max(lo, 1e-12)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        span = np.ptp(xy, axis=0)
        lo, hi = float(min(span)), float(max(span))
        return hi, lo, 0., hi / max(lo, 1e-12)

    best_area = float('inf')
    best_sides = (0., 0.)
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        el = float(math.hypot(e[0], e[1]))
        if el <= 1e-12:
            continue
        ux, uy = e[0] / el, e[1] / el
        px = hull[:, 0] * ux + hull[:, 1] * uy
        py = -hull[:, 0] * uy + hull[:, 1] * ux
        sx = float(px.max() - px.min())
        sy = float(py.max() - py.min())
        area = sx * sy
        if area < best_area:
            best_area = area
            best_sides = (max(sx, sy), min(sx, sy))
    long_s, short_s = best_sides
    rect = min(1., float(proj_area) / max(best_area, 1e-12))
    aspect = long_s / max(short_s, 1e-12)
    return long_s, short_s, rect, aspect


def sheet_readout(vertices: np.ndarray, rest_uv: np.ndarray, rest_world: np.ndarray, faces: np.ndarray,
                  hinges: np.ndarray, *, cell: float | None = None, threshold_rad: float = .35) -> dict:
    """Compact, strictly-finite JSON readout of a thin sheet for snapshot(), ars_cloth_state and Goal evaluation."""
    v = np.asarray(vertices, dtype=np.float64)
    rw = np.asarray(rest_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    l0 = np.linalg.norm(rw[edges[:, 0]] - rw[edges[:, 1]], axis=1)
    l1 = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    max_stretch = float(np.max(np.abs(l1 / np.maximum(l0, 1e-12) - 1.))) if len(edges) else 0.
    mean_edge = float(l0.mean()) if len(l0) else .01
    rest_area = float(np.linalg.norm(np.cross(rw[f[:, 1]] - rw[f[:, 0]], rw[f[:, 2]] - rw[f[:, 0]]), axis=1).sum() * .5)
    creases = detect_creases(v, rest_uv, f, hinges, threshold_rad=threshold_rad)
    median_l, peak_l, proj_area, _ = layer_counts(v, f, cell=cell)
    height_span, thickness, plane_rms = sheet_flatness(v)
    p_count, p_thick, p_rms = panel_flatness(v, rest_uv, f, creases, mean_edge)
    long_s, short_s, rect, aspect = outline_2d(v, proj_area)
    samples = rest_uv_samples(v, rest_uv, f, n=7)
    uv = np.asarray(rest_uv, dtype=np.float64)[:, :2]
    diag = float(np.linalg.norm(np.ptp(uv, axis=0))) if len(uv) else 1.
    return dict(
        creases=creases,
        crease_count=len(creases),
        valley_count=sum(1 for c in creases if c['sign'] == 'valley'),
        mountain_count=sum(1 for c in creases if c['sign'] == 'mountain'),
        max_crease_angle_rad=round(max((abs(c['angle_rad']) for c in creases), default=0.), 4),
        layer_count=int(median_l),
        layer_count_max=int(peak_l),
        coverage=round(proj_area / max(rest_area, 1e-12), 4),
        flatness_m=round(thickness, 5),
        height_span_m=round(height_span, 5),
        plane_rms_m=round(plane_rms, 5),
        panel_count=int(p_count),
        panel_flatness_m=round(p_thick, 5),
        panel_rms_m=round(p_rms, 5),
        outline_extents_m=[round(long_s, 5), round(short_s, 5)],
        outline_rectangularity=round(rect, 4),
        outline_aspect=round(aspect, 4),
        rest_samples=samples,
        max_stretch=round(max_stretch, 5),
        diagonal_m=round(diag, 5),
        centroid=[round(float(c), 5) for c in v.mean(axis=0)],
        bbox=dict(min=[round(float(c), 5) for c in v.min(axis=0)], max=[round(float(c), 5) for c in v.max(axis=0)]),
        height=dict(min=round(float(v[:, 2].min()), 5), mean=round(float(v[:, 2].mean()), 5),
                    max=round(float(v[:, 2].max()), 5)),
    )


class Crease(UipcExtension):
    """Scored creases and the thin-sheet readouts (snapshot()['cloth_uipc']['sheets'], sheet_state, layer_count_at) of
    the libuipc cloths: the origami extension of backends/uipc/extension.py. `hinges`: interior edge hinges per cloth
    (None where the cloth has no rest UV: disks, bags)."""
    name = 'crease'

    def __init__(self, effect):
        self.effect = effect
        self.hinges = []
        self._sheet_cache = {}

    def fabrics_ready(self):
        e = self.effect
        self.hinges = [None if uv is None else hinge_topology(f.faces) for uv, f in zip(e.cloth_rest_uv, e.fabrics)]

    def shell_material(self, i, cloth, mesh, fabric):
        """Scored creases (cloth.creases) on a bending cloth: weaker and earlier-yielding hinges along their lines."""
        creases = getattr(cloth, 'creases', ())
        if cloth.bending > 0 and creases:
            from uipc import view
            pb = getattr(cloth, 'plastic_bending', None)
            topo = np.asarray(mesh.edges().topo().view(), dtype=np.int64).reshape(-1, 2)
            base_y = None if pb is None else (pb.yield_angle if pb.mode == 'strain' else pb.yield_stress)
            stiff, yld = apply_scored_creases(self.effect.cloth_rest_uv[i], topo, cloth.bending, base_y, creases)
            view(mesh.edges().find('bending_stiffness'))[:] = stiff
            if yld is not None and mesh.edges().find('bending_yield_threshold') is not None:
                view(mesh.edges().find('bending_yield_threshold'))[:] = yld

    def snapshot(self, result):
        e = self.effect
        result['cloth_uipc']['sheets'] = {n: self.sheet_state(n) for i, n in enumerate(e.cloth_names)
                                          if i < len(self.hinges) and self.hinges[i] is not None
                                          and not e.topology_changes}
        return result

    def sheet_state(self, name):
        e = self.effect
        i, verts = e.cloth_names.index(name), e.cloth_positions(name)
        key = (int(e.world.frame()), verts.tobytes())
        if self._sheet_cache.get(name, (None,))[0] == key:
            return self._sheet_cache[name][1]
        out = sheet_readout(verts, e.cloth_rest_uv[i], e.cloth_rest[i], e.fabrics[i].base_faces, self.hinges[i])
        self._sheet_cache[name] = (key, out)
        return out

    def layer_count_at(self, name, xy):
        e = self.effect
        i = e.cloth_names.index(name)
        return int(layer_counts(e.cloth_positions(name), e.fabrics[i].base_faces, query_xy=xy)[3] or 0)
