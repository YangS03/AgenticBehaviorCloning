"""Geometry measurement, opening-preservation probes, and piece sealing for collision fidelity."""
import math
import os
import time

from ars.world.assets.collision.convex_cache import available_cores

# Target: 2 mm is below the 1-5 mm gaps that made a library mug float visibly between gripper pads; the 1 %
# term keeps large furniture (a 2 m wardrobe: 20 mm) within the 64-piece collider limit.
SCHEMA = 'ars.collision-fidelity.v1'
TARGET_MIN_M = 0.002
TARGET_DIAGONAL_FRACTION = 0.01
SPACING_M = 0.002          # COL-02 sampling (checks/mj.py sample_geoms)
PROBE_M = 1e-5             # COL-02 surface_probe_m (agent_workflows_verified/rubric/thresholds.json)
MAX_SAMPLES = 20_000       # query points per side; large objects are sampled coarser
REFERENCE_DIVISOR = 4      # reference samples: spacing / 4 (16x the query points)
TIME_CAP_S = 90.0          # nominal wall time cap (load-aware extension under heavy host contention)
HULLS_TIME_FRACTION = 0.1  # `hulls` (pricing part pairs) gets this share of the time cap, then yields
LADDER_ROOM = 5.0          # a later CoACD run starts only with this many times the first CoACD run's seconds left
MIN_PIECE_VOLUME_M3 = 1e-9  # slivers below 1 mm^3 are dropped: MuJoCo refuses a mesh with too small a volume
STRATEGIES = ('hulls', 'shell grid', 'spatial refinement', 'coacd', 'coacd finer', 'coacd finest')
SAGITTA = 1.               # shell grid: a sector chord may sit this fraction of the goal inside the inner wall
OPENING_SEAL_THRESHOLD = 0.25  # fraction of clear open-cavity witness points blocked -> fit seals opening
SMALL_PROP_DIAG_M = 0.08   # small clutter (e.g. 6 cm mushrooms): capped piece budget to avoid contact blow-up
MEDIUM_PROP_DIAG_M = 0.14
def _kd_workers():
    cores = available_cores()
    cap = 2 if os.environ.get('OMP_NUM_THREADS') == '1' else 4
    return min(cap, max(1, cores // 2))

_KD_WORKERS = _kd_workers()



def target(mesh):
    """Deviation the fit loop aims for, metres."""
    import numpy as np
    return max(TARGET_MIN_M, TARGET_DIAGONAL_FRACTION * float(np.linalg.norm(mesh.extents)))


def shell_hull(points):
    """Convex hull of points; a flat set gets 0.1 mm of thickness so MuJoCo can collide it."""
    import numpy as np
    import trimesh
    points = np.asarray(points, dtype=float)
    centre = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - centre, full_matrices=False)
    if singular[-1] < 1e-8 * max(1.0, singular[0]):
        offset = axes[-1] * .00005
        points = np.vstack((points + offset, points - offset))
    return trimesh.convex.convex_hull(points)


def _sample(mesh, spacing, seed, max_samples=MAX_SAMPLES):
    import trimesh
    area = float(mesh.area)
    if area <= 0 or len(mesh.faces) == 0:
        import numpy as np
        return np.zeros((0, 3)), np.zeros((0, 3))
    count = int(min(max_samples, max(8, math.ceil(area / spacing ** 2))))
    points, face = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return points, mesh.face_normals[face]


def _planes(piece):
    import numpy as np
    normals = piece.face_normals
    return normals, np.einsum('ij,ij->i', normals, piece.triangles[:, 0])


class VisualReference:
    """Reusable visual surface sampling and cKDTree built once per fit() and shared across all strategies and seal()."""

    def __init__(self, visual, seed=0, max_samples=MAX_SAMPLES):
        from scipy.spatial import cKDTree
        self.visual = visual
        self.area = float(visual.area)
        self.max_samples = max_samples
        self.seed = seed
        self.spacing = max(SPACING_M, math.sqrt(max(self.area, 1e-12) / max_samples))
        fine, every = self.spacing / REFERENCE_DIVISOR, REFERENCE_DIVISOR ** 2
        dense = max_samples * every
        self.reference_v, _ = _sample(visual, fine, seed, dense)
        self.every = every
        self.query_v = self.reference_v[::every]
        self.tree_v = cKDTree(self.reference_v) if len(self.reference_v) else None
        # Coarse subset for fast intermediate refine() iterations (final round always checks full resolution).
        self.coarse_ref_v = self.reference_v[::4]
        self.coarse_query_v = self.query_v[::4]
        self.coarse_tree_v = cKDTree(self.coarse_ref_v) if len(self.coarse_ref_v) else None


def deviation(visual, pieces, probe=PROBE_M, seed=0, max_samples=MAX_SAMPLES, *, visual_ref=None, coarse=False):
    """COL-02 between a visual mesh and convex pieces (same frame): dict(max_m, mean_m, piece_m) where piece_m[k] is
    the worst error attributed to piece k (its own exposed samples, and the visual samples it is nearest to). Query
    points every 2 mm (coarser when a surface would need more than `max_samples`) are measured against reference
    samples REFERENCE_DIVISOR times denser, so a perfect fit reads about 1 mm instead of the 3-4 mm that two
    independent 2 mm samplings give (checks/mj.py COL-02)."""
    import numpy as np
    from scipy.spatial import cKDTree
    if not pieces:
        return dict(max_m=math.inf, mean_m=math.inf, piece_m=[], samples=[0, 0])
    pieces_area = sum(float(p.area) for p in pieces)
    vis_area = visual_ref.area if visual_ref is not None else float(visual.area)
    if coarse:
        eff_max = min(max_samples, 4_000)
        ref_div = 2
    else:
        eff_max = max_samples
        ref_div = REFERENCE_DIVISOR
    spacing = max(SPACING_M, math.sqrt(max(vis_area, pieces_area, 1e-12) / eff_max))
    fine, every = spacing / ref_div, ref_div ** 2
    dense = eff_max * every

    from ars.world.assets.collision.convex import inside_convex
    # Reuse VisualReference whenever compatible (a denser visual reference tree is strictly more accurate).
    if coarse and visual_ref is not None and visual_ref.coarse_tree_v is not None:
        query_v = visual_ref.coarse_query_v
        tree_v = visual_ref.coarse_tree_v
    elif (not coarse and visual_ref is not None and visual_ref.tree_v is not None
          and visual_ref.seed == seed and visual_ref.max_samples == max_samples):
        query_v = visual_ref.query_v
        tree_v = visual_ref.tree_v
    else:
        reference_v, _ = _sample(visual, fine, seed, dense)
        query_v = reference_v[::every]
        tree_v = cKDTree(reference_v) if len(reference_v) else None

    pts, owners = [], []
    planes = [_planes(p) for p in pieces]
    lows = np.array([p.bounds[0] for p in pieces])
    highs = np.array([p.bounds[1] for p in pieces])
    per_piece_max = max(64, 12_000 // max(1, len(pieces))) if coarse else dense
    for k, piece in enumerate(pieces):
        points, normals = _sample(piece, fine, seed + 1 + k, per_piece_max)
        if not len(points):
            continue
        outside = points + probe * normals
        keep = np.ones(len(points), dtype=bool)
        omin, omax = outside.min(0), outside.max(0)
        near = np.flatnonzero((lows <= omax).all(1) & (highs >= omin).all(1))
        for g in near:
            if g == k:
                continue
            normals_g, offsets_g = planes[g]
            box = keep & (outside >= lows[g]).all(1) & (outside <= highs[g]).all(1)
            idx = np.flatnonzero(box)
            if len(idx):
                keep[idx] = ~inside_convex(outside[idx], normals_g, offsets_g, 1e-9)
        kept = points[keep]
        if len(kept):
            pts.append(kept)
            owners.append(np.full(len(kept), k, dtype=np.int32))
    reference_c = np.concatenate(pts) if pts else np.zeros((0, 3))
    owner_c = np.concatenate(owners) if owners else np.zeros(0, dtype=np.int32)
    query_c, owner = reference_c[::every], owner_c[::every]
    if not len(query_c) or not len(query_v) or tree_v is None:
        return dict(max_m=math.inf, mean_m=math.inf, piece_m=[math.inf] * len(pieces), samples=[len(query_v), len(query_c)])
    to_collision, nearest = cKDTree(reference_c).query(query_v, workers=_kd_workers())
    to_visual, _ = tree_v.query(query_c, workers=_kd_workers())
    piece_err = np.zeros(len(pieces))
    np.maximum.at(piece_err, owner, to_visual)
    np.maximum.at(piece_err, owner_c[nearest], to_collision)
    both = np.concatenate((to_collision, to_visual))
    return dict(max_m=float(both.max()), mean_m=float(both.mean()), piece_m=piece_err.tolist(),
                samples=[len(query_v), len(query_c)])


# ---------- opening & containment preservation probes ----------
def _ray_grid_hits_axis(verts, faces, axis_k, gu, gv):
    """For axis-aligned rays along `axis_k` through grid `(gu[iu], gv[iv])`, return `(tmin, tmax)` of all visual
    triangle hits per ray (inf/-inf when a ray misses the mesh). Pure vectorized numpy, deterministic."""
    import numpy as np
    u, v = [j for j in range(3) if j != axis_k]
    nu, nv = len(gu), len(gv)
    du = (gu[-1] - gu[0]) / max(nu - 1, 1)
    dv = (gv[-1] - gv[0]) / max(nv - 1, 1)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    u0, u1, u2 = v0[:, u], v1[:, u], v2[:, u]
    w0, w1, w2 = v0[:, v], v1[:, v], v2[:, v]
    k0, k1, k2 = v0[:, axis_k], v1[:, axis_k], v2[:, axis_k]
    denom = (u1 - u0) * (w2 - w0) - (u2 - u0) * (w1 - w0)
    valid = np.abs(denom) > 1e-12
    u0, u1, u2 = u0[valid], u1[valid], u2[valid]
    w0, w1, w2 = w0[valid], w1[valid], w2[valid]
    k0, k1, k2 = k0[valid], k1[valid], k2[valid]
    inv_d = 1.0 / denom[valid]

    tmin = np.full((nu, nv), np.inf)
    tmax = np.full((nu, nv), -np.inf)
    if not len(u0):
        return tmin, tmax

    tu_min = np.minimum(np.minimum(u0, u1), u2)
    tu_max = np.maximum(np.maximum(u0, u1), u2)
    tv_min = np.minimum(np.minimum(w0, w1), w2)
    tv_max = np.maximum(np.maximum(w0, w1), w2)
    iu0 = np.clip(np.ceil((tu_min - gu[0]) / du - 1e-9).astype(np.int32), 0, nu)
    iu1 = np.clip(np.floor((tu_max - gu[0]) / du + 1e-9).astype(np.int32) + 1, 0, nu)
    iv0 = np.clip(np.ceil((tv_min - gv[0]) / dv - 1e-9).astype(np.int32), 0, nv)
    iv1 = np.clip(np.floor((tv_max - gv[0]) / dv + 1e-9).astype(np.int32) + 1, 0, nv)
    active = np.flatnonzero((iu1 > iu0) & (iv1 > iv0))
    if not len(active):
        return tmin, tmax

    for iu in range(nu):
        ru = gu[iu]
        mu = active[(iu0[active] <= iu) & (iu < iu1[active])]
        if not len(mu):
            continue
        for iv in range(nv):
            rv = gv[iv]
            m = mu[(iv0[mu] <= iv) & (iv < iv1[mu])]
            if not len(m):
                continue
            a = ((u1[m] - ru) * (w2[m] - rv) - (u2[m] - ru) * (w1[m] - rv)) * inv_d[m]
            b = ((u2[m] - ru) * (w0[m] - rv) - (u0[m] - ru) * (w2[m] - rv)) * inv_d[m]
            c = 1.0 - a - b
            hit = (a >= -1e-7) & (b >= -1e-7) & (c >= -1e-7)
            if hit.any():
                ks = a[hit] * k0[m][hit] + b[hit] * k1[m][hit] + c[hit] * k2[m][hit]
                tmin[iu, iv] = float(ks.min())
                tmax[iu, iv] = float(ks.max())
    return tmin, tmax


def build_opening_probes(visual, goal, visual_ref=None, grid=14):
    """Deterministic witness points strictly inside open cavities and line-of-sight openings of `visual`
    (bowls, mugs, tubs, baskets, shelves, chair clearances). Any collider piece intruding on these points seals or
    shrinks an opening. Returns an (N, 3) float64 array (empty when the mesh has no clear openings)."""
    import numpy as np
    if len(visual.faces) == 0:
        return np.zeros((0, 3))
    hull = visual.convex_hull
    hn, ho = _planes(hull)
    lo, hi = visual.bounds
    ext = hi - lo
    if float(ext.min()) < 1e-4:
        return np.zeros((0, 3))
    verts = np.asarray(visual.vertices, dtype=np.float64)
    faces = np.asarray(visual.faces, dtype=np.int64)
    min_depth = max(2.5 * goal, 0.010)
    margin = max(1.1 * goal, 0.003)
    clearance = max(1.2 * goal, 0.004)
    candidates = []

    for k in range(3):
        if ext[k] < min_depth + 2 * margin:
            continue
        u, v = [j for j in range(3) if j != k]
        gu = np.linspace(lo[u] + 0.08 * ext[u], hi[u] - 0.08 * ext[u], grid)
        gv = np.linspace(lo[v] + 0.08 * ext[v], hi[v] - 0.08 * ext[v], grid)
        tmin, tmax = _ray_grid_hits_axis(verts, faces, k, gu, gv)
        uu, vv = np.meshgrid(gu, gv, indexing='ij')
        base = np.zeros((uu.size, 3))
        base[:, u] = uu.ravel()
        base[:, v] = vv.ravel()
        rhs = ho[None, :] - base @ hn.T
        nk = hn[:, k]
        pos = nk > 1e-9
        neg = nk < -1e-9
        zero = ~(pos | neg)
        valid_ray = (rhs[:, zero] >= -1e-9).all(1) if zero.any() else np.ones(len(base), dtype=bool)
        h_hi = np.min(rhs[:, pos] / nk[pos][None, :], axis=1) if pos.any() else np.full(len(base), hi[k])
        h_lo = np.max(rhs[:, neg] / nk[neg][None, :], axis=1) if neg.any() else np.full(len(base), lo[k])
        valid_ray &= (h_hi > h_lo + min_depth)
        tmin_f = tmin.ravel()
        tmax_f = tmax.ravel()
        for r in np.flatnonzero(valid_ray):
            hl, hh = float(h_lo[r]), float(h_hi[r])
            if not np.isfinite(tmin_f[r]):
                if hh - hl >= min_depth + 2 * margin:
                    for frac in (0.25, 0.5, 0.75):
                        pt = base[r].copy()
                        pt[k] = hl + margin + frac * (hh - hl - 2 * margin)
                        candidates.append(pt)
            else:
                d_lo = float(tmin_f[r]) - hl
                if d_lo >= min_depth:
                    a, b = hl + margin, float(tmin_f[r]) - margin
                    if b > a:
                        for frac in (0.25, 0.5, 0.75):
                            pt = base[r].copy()
                            pt[k] = a + frac * (b - a)
                            candidates.append(pt)
                d_hi = hh - float(tmax_f[r])
                if d_hi >= min_depth:
                    a, b = float(tmax_f[r]) + margin, hh - margin
                    if b > a:
                        for frac in (0.25, 0.5, 0.75):
                            pt = base[r].copy()
                            pt[k] = a + frac * (b - a)
                            candidates.append(pt)
    if not candidates:
        return np.zeros((0, 3))
    pts = np.asarray(candidates, dtype=np.float64)
    tree = visual_ref.coarse_tree_v if (visual_ref is not None and visual_ref.coarse_tree_v is not None) else None
    if tree is None:
        from scipy.spatial import cKDTree
        sv, _ = _sample(visual, max(SPACING_M, goal * 0.5), 0, 20_000)
        tree = cKDTree(sv) if len(sv) else None
    if tree is not None:
        dists, _ = tree.query(pts, workers=_kd_workers())
        pts = pts[dists >= clearance]
    return pts


def check_openings(pieces, probes, margin=1e-4, *, reason=None):
    """Test whether any convex piece intrudes into the open-cavity witness points `probes`.
    Distinguishes verified open cavities (status='open', tested=True) from sealed ones (status='sealed')
    and untested meshes without enough witness points (status='untested', tested=False)."""
    import numpy as np
    n = len(probes) if probes is not None else 0
    if n < 4 or not pieces:
        why = reason or ('not_probed' if probes is None else ('no_pieces' if not pieces else 'no_witnesses'))
        return dict(status='untested', tested=False, reason=why, probes=int(n),
                    blocked=0, blocked_fraction=0.0, sealed=False)
    blocked = np.zeros(n, dtype=bool)
    for piece in pieces:
        low, high = piece.bounds
        near = np.flatnonzero(~blocked & (probes >= low).all(1) & (probes <= high).all(1))
        if not len(near):
            continue
        normals, offsets = _planes(piece)
        from ars.world.assets.collision.convex import inside_convex
        inside = inside_convex(probes[near], normals, offsets, -margin)
        if inside.any():
            blocked[near[inside]] = True
            if blocked.all():
                break
    cnt = int(blocked.sum())
    frac = cnt / n
    is_sealed = bool(frac > OPENING_SEAL_THRESHOLD)
    return dict(status=('sealed' if is_sealed else 'open'), tested=True, probes=int(n),
                blocked=cnt, blocked_fraction=round(frac, 4), sealed=is_sealed)


def seal(visual, pieces, goal, probe=PROBE_M, seed=0, *, visual_ref=None, opening_probes=None, deadline=None):
    """convex.merge of `pieces` (one hull where a thin floor or wall was cut into touching pieces, so nothing pressed
    into it is pushed out through a shared inner face), joining two pieces only while the joint hull's exposed surface
    stays within `goal` of the visual surface and does not seal any open-cavity probe."""
    import numpy as np
    from scipy.spatial import cKDTree
    from ars.world.assets.collision.convex import inside_convex, merge
    if len(pieces) < 2:
        return list(pieces)
    if visual_ref is not None and visual_ref.tree_v is not None:
        reference = visual_ref.tree_v
        coarse_ref = visual_ref.coarse_tree_v
    else:
        reference = cKDTree(_sample(visual, SPACING_M / REFERENCE_DIVISOR, seed, MAX_SAMPLES * REFERENCE_DIVISOR ** 2)[0])
        coarse_ref = reference
    planes = [_planes(p) for p in pieces]
    lows, highs = np.array([p.bounds[0] for p in pieces]), np.array([p.bounds[1] for p in pieces])
    has_probes = opening_probes is not None and len(opening_probes) >= 4

    def keep(hull):
        if deadline is not None and time.monotonic() > deadline:
            return False
        if has_probes:
            hlow, hhigh = hull.bounds
            near_p = np.flatnonzero((opening_probes >= hlow).all(1) & (opening_probes <= hhigh).all(1))
            if len(near_p):
                hn, ho = _planes(hull)
                if inside_convex(opening_probes[near_p], hn, ho, -1e-4).any():
                    return False
        c_pts, c_nrm = _sample(hull, max(SPACING_M * 3, goal), seed + 1, 250)
        if len(c_pts):
            c_out = c_pts + probe * c_nrm
            c_exp = np.ones(len(c_pts), dtype=bool)
            for (ng, og), lo, hi in zip(planes, lows, highs):
                idx = np.flatnonzero(c_exp & (c_out >= lo).all(1) & (c_out <= hi).all(1))
                if len(idx):
                    c_exp[idx] = ~inside_convex(c_out[idx], ng, og, 1e-9)
            if c_exp.any() and float(coarse_ref.query(c_out[c_exp])[0].max()) > goal * 1.15:
                return False
        points, normals = _sample(hull, SPACING_M, seed + 1, max_samples=2_000)
        if not len(points):
            return True
        outside = points + probe * normals
        exposed = np.ones(len(points), dtype=bool)
        omin, omax = outside.min(0), outside.max(0)
        near = np.flatnonzero((lows <= omax).all(1) & (highs >= omin).all(1))
        for g in near:
            normals_g, offsets_g = planes[g]
            idx = np.flatnonzero(exposed & (outside >= lows[g]).all(1) & (outside <= highs[g]).all(1))
            if len(idx):
                exposed[idx] = ~inside_convex(outside[idx], normals_g, offsets_g, 1e-9)
        return not exposed.any() or float(reference.query(outside[exposed], workers=_kd_workers())[0].max()) <= goal
    return merge(pieces, keep=keep, deadline=deadline)


# ---------- refinement: surface patches clipped into cells, one hull per cell ----------

def _is_better_result(n_new, dev_new, sealed_new, n_old, dev_old, sealed_old, goal):
    """Candidate ranking: openings first, then parsimony when both meet `goal`, else strictly lower deviation."""
    if sealed_new != sealed_old:
        return not sealed_new
    if dev_new <= goal and dev_old <= goal:
        if n_new != n_old:
            return n_new < n_old
        return dev_new < dev_old
    if dev_new != dev_old:
        return dev_new < dev_old
    return n_new < n_old


def _is_worse_than_reference(new_n, new_dev, new_sealed, ref_n, ref_dev, ref_sealed, goal):
    """Strict never-worse test of a FINAL post-seal fit against a reference (stand-in hull or baseline_pieces).
    Returns True when the final fit must be rejected in favour of the reference.
    Policy: an open fit always beats a sealed fit; when BOTH fits meet `goal`, fewer pieces is intentionally preferred
    for faster simulation (deviation breaks equal-piece ties); when the reference misses `goal`, any higher deviation is
    rejected."""
    if new_sealed and not ref_sealed:
        return True
    if not new_sealed and ref_sealed:
        return False
    if ref_dev <= goal:
        if new_dev > goal:
            return True
        if new_n > ref_n:
            return True
        return new_n == ref_n and new_dev > ref_dev
    return new_dev > ref_dev

