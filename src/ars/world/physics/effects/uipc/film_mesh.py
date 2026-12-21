"""Parametric adhered-film and soft-substrate mesh builders (pure NumPy, no solver imports).

Generates watertight manifold triangle meshes for thin adhered films (`rectangle`, `disk`, `polygon`), optional
unbonded pull tabs lifted at an approachable angle, adhesion/anchor masks, and zero-gap coincident tear seams
(splitting into two pieces with matched boundary vertices so `CohesiveSeam` bonds them without initial gap).
"""
from dataclasses import dataclass
import math

import numpy as np

from ars.base.contracts.world_frame import rotation_matrix


@dataclass(frozen=True)
class FilmMesh:
    """World-frame film geometry and per-vertex adhesion/tear metadata."""
    pieces: tuple          # tuple of (vertices [N_p, 3], faces [M_p, 3]) per tear piece (1 normally, 2 with tear_line)
    vertices: np.ndarray   # concatenated [N, 3] world vertices
    faces: np.ndarray      # concatenated [M, 3] faces indexed into `vertices`
    normals: np.ndarray    # [N, 3] world outward normals (+Z in film local frame)
    areas: np.ndarray      # [N] vertex tributary areas [m^2]
    bonded_mask: np.ndarray  # [N] bool: initially bonded to host surface
    anchor_mask: np.ndarray  # [N] bool: permanently anchored edge vertices
    tab_mask: np.ndarray     # [N] bool: unbonded pull-tab vertices
    seam_pairs: np.ndarray   # [K, 2] int32 coincident vertex index pairs across tear_line
    seam_lengths: np.ndarray  # [K] float64 tributary seam lengths [m]
    uvs: np.ndarray = None    # [N, 2] float64 normalized planar UVs in [0, 1] over film body


def _vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    tri_area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    areas = np.zeros(len(vertices), dtype=np.float64)
    for col in range(3):
        np.add.at(areas, faces[:, col], tri_area / 3.0)
    return areas


def _rect_mesh(size: tuple, cells: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lx, ly = float(size[0]), float(size[1])
    nx, ny = int(cells[0]), int(cells[1])
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j
            b = (i + 1) * (ny + 1) + j
            c = a + 1
            d = b + 1
            if (i + j) % 2 == 0:
                faces.append((a, b, d))
                faces.append((a, d, c))
            else:
                faces.append((a, b, c))
                faces.append((b, d, c))
    dist_edge = np.minimum(0.5 * lx - np.abs(verts[:, 0]), 0.5 * ly - np.abs(verts[:, 1]))
    return verts, np.asarray(faces, dtype=np.int32), np.maximum(dist_edge, 0.0)


def _disk_mesh(radius: float, cells: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_max = float(radius)
    nr = max(3, int(cells[0]))
    nt = max(12, int(cells[1]))
    verts = [[0.0, 0.0, 0.0]]
    rings = []
    for ir in range(1, nr + 1):
        r = r_max * (ir / nr)
        ring = []
        for it in range(nt):
            theta = 2.0 * math.pi * it / nt
            ring.append(len(verts))
            verts.append([r * math.cos(theta), r * math.sin(theta), 0.0])
        rings.append(ring)
    faces = []
    # Center fan to ring 0.
    r0 = rings[0]
    for it in range(nt):
        faces.append((0, r0[it], r0[(it + 1) % nt]))
    for ir in range(nr - 1):
        inner, outer = rings[ir], rings[ir + 1]
        for it in range(nt):
            in0, in1 = inner[it], inner[(it + 1) % nt]
            out0, out1 = outer[it], outer[(it + 1) % nt]
            faces.append((in0, out0, out1))
            faces.append((in0, out1, in1))
    verts = np.asarray(verts, dtype=np.float64)
    rad = np.linalg.norm(verts[:, :2], axis=1)
    return verts, np.asarray(faces, dtype=np.int32), np.maximum(r_max - rad, 0.0)


def _point_in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    n = len(poly)
    inside = np.zeros(len(pts), dtype=bool)
    x, y = pts[:, 0], pts[:, 1]
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / ((y2 - y1) + 1e-18) + x1)
        inside ^= cond
    return inside


def _dist_to_poly_edges(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    best = np.full(len(pts), np.inf, dtype=np.float64)
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-18:
            d = np.linalg.norm(pts - a, axis=1)
        else:
            t = np.clip(np.einsum('ij,j->i', pts - a, ab) / denom, 0.0, 1.0)
            proj = a + t[:, None] * ab
            d = np.linalg.norm(pts - proj, axis=1)
        best = np.minimum(best, d)
    return best


def _ray_poly_radius(centroid: np.ndarray, dx: float, dy: float, poly: np.ndarray) -> float | None:
    """Distance along unit ray (dx, dy) from `centroid` to the nearest polygon edge intersection."""
    best = None
    n = len(poly)
    for i in range(n):
        a = poly[i] - centroid
        b = poly[(i + 1) % n] - centroid
        ex, ey = b[0] - a[0], b[1] - a[1]
        det = dx * (-ey) - dy * (-ex)
        if abs(det) < 1e-12:
            continue
        t = (a[0] * (-ey) - a[1] * (-ex)) / det
        s = (dx * a[1] - dy * a[0]) / det
        if t >= -1e-9 and -1e-6 <= s <= 1.0 + 1e-6:
            if best is None or t < best:
                best = max(t, 0.0)
    return best


def _poly_mesh(outline: tuple, cells: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth boundary-fitted Cartesian grid for star-shaped/convex polygons (e.g. squircle lids); clipped fallback."""
    poly = np.asarray(outline, dtype=np.float64)
    nx, ny = max(4, int(cells[0])), max(4, int(cells[1]))
    cent = poly.mean(axis=0)
    if _point_in_poly(cent[None, :], poly)[0]:
        us = np.linspace(-1.0, 1.0, nx + 1)
        vs = np.linspace(-1.0, 1.0, ny + 1)
        gu, gv = np.meshgrid(us, vs, indexing='ij')
        uf, vf = gu.ravel(), gv.ravel()
        verts = np.zeros((uf.size, 3), dtype=np.float64)
        ok = True
        for idx, (u, v) in enumerate(zip(uf, vf)):
            s = max(abs(u), abs(v))
            if s < 1e-12:
                verts[idx, :2] = cent
                continue
            r_uv = math.hypot(u, v)
            rad = _ray_poly_radius(cent, u / r_uv, v / r_uv, poly)
            if rad is None:
                ok = False
                break
            verts[idx, 0] = cent[0] + s * rad * (u / r_uv)
            verts[idx, 1] = cent[1] + s * rad * (v / r_uv)
        if ok:
            faces = []
            for i in range(nx):
                for j in range(ny):
                    a = i * (ny + 1) + j
                    b = (i + 1) * (ny + 1) + j
                    c = a + 1
                    d = b + 1
                    if (i + j) % 2 == 0:
                        faces.append((a, b, d))
                        faces.append((a, d, c))
                    else:
                        faces.append((a, b, c))
                        faces.append((b, d, c))
            faces = np.asarray(faces, dtype=np.int32)
            # Ensure positive +Z winding
            e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
            e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
            if float(np.cross(e1, e2)[:, 2].mean()) < 0:
                faces = faces[:, ::-1].copy()
            return verts, faces, _dist_to_poly_edges(verts[:, :2], poly)

    lo, hi = poly.min(axis=0), poly.max(axis=0)
    xs = np.linspace(lo[0], hi[0], nx + 1)
    ys = np.linspace(lo[1], hi[1], ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    faces = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j
            b = (i + 1) * (ny + 1) + j
            c = a + 1
            d = b + 1
            for tri in ((a, b, d), (a, d, c)):
                tc = grid[list(tri), :2].mean(axis=0, keepdims=True)
                if _point_in_poly(tc, poly)[0]:
                    faces.append(tri)
    if not faces:
        verts = np.vstack([np.array([[cent[0], cent[1], 0.0]]),
                           np.column_stack([poly, np.zeros(len(poly))])])
        faces = [(0, i + 1, (i + 1) % len(poly) + 1) for i in range(len(poly))]
        return verts, np.asarray(faces, dtype=np.int32), _dist_to_poly_edges(verts[:, :2], poly)
    faces = np.asarray(faces, dtype=np.int32)
    used = np.unique(faces)
    remap = np.full(len(grid), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    verts = grid[used]
    faces = remap[faces]
    return verts, faces, _dist_to_poly_edges(verts[:, :2], poly)


def _boundary_edges(faces: np.ndarray) -> list[tuple[int, int]]:
    """Directed boundary edges (u -> v) whose reverse does not appear in any triangle."""
    directed = {}
    for tri in faces:
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            key = (min(u, v), max(u, v))
            directed.setdefault(key, []).append((u, v))
    return [edges[0] for edges in directed.values() if len(edges) == 1]


def _attach_tab(verts: np.ndarray, faces: np.ndarray, dist_edge: np.ndarray,
                tab, row_spacing=.008) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extrude a clean manifold pull tab from the matching boundary edge segment, tilted upward."""
    dirs = {
        '+x': np.array([1.0, 0.0]), '-x': np.array([-1.0, 0.0]),
        '+y': np.array([0.0, 1.0]), '-y': np.array([0.0, -1.0]),
        'corner_pp': np.array([1.0, 1.0]) / math.sqrt(2.0),
        'corner_pm': np.array([1.0, -1.0]) / math.sqrt(2.0),
        'corner_mp': np.array([-1.0, 1.0]) / math.sqrt(2.0),
        'corner_mm': np.array([-1.0, -1.0]) / math.sqrt(2.0),
    }
    out_dir = dirs[tab.side]
    tang_dir = np.array([-out_dir[1], out_dir[0]])

    bedges = _boundary_edges(faces)
    # Pick boundary edges whose outward normal aligns with out_dir.
    candidates = []
    for u, v in bedges:
        duv = verts[v, :2] - verts[u, :2]
        elen = float(np.linalg.norm(duv))
        if elen < 1e-12:
            continue
        # Outward normal for CCW triangle boundary edge u->v is (dy, -dx)/len.
        enrm = np.array([duv[1], -duv[0]]) / elen
        dot_n = float(np.dot(enrm, out_dir))
        if dot_n > 0.35:
            mid = 0.5 * (verts[u, :2] + verts[v, :2])
            candidates.append((u, v, float(np.dot(mid, tang_dir)), float(np.dot(mid, out_dir))))
    if not candidates:
        # Fallback: pick top edges by projection along out_dir.
        scored = []
        for u, v in bedges:
            mid = 0.5 * (verts[u, :2] + verts[v, :2])
            scored.append((float(np.dot(mid, out_dir)), u, v, float(np.dot(mid, tang_dir))))
        scored.sort(reverse=True)
        top_p = scored[0][0]
        candidates = [(u, v, t, p) for p, u, v, t in scored if p >= top_p - 0.015]

    # Keep only the outermost band along out_dir and select a contiguous chain near position_frac of width tab.width.
    max_p = max(c[3] for c in candidates)
    outer = [c for c in candidates if c[3] >= max_p - max(0.012, 0.5 * tab.width)]
    ts = [c[2] for c in outer]
    t_lo, t_hi = min(ts), max(ts)
    t_center = t_lo + tab.position_frac * (t_hi - t_lo)
    picked = [c for c in outer if abs(c[2] - t_center) <= 0.5 * tab.width]
    if not picked:
        picked = [min(outer, key=lambda c: abs(c[2] - t_center))]

    # Chain picked directed edges into contiguous ordered vertex sequence.
    nxt = {u: v for u, v, _, _ in picked}
    prev_set = set(nxt.values())
    starts = [u for u in nxt if u not in prev_set]
    chain = []
    if starts:
        best_chain = []
        for st in starts:
            cur = [st]
            while cur[-1] in nxt and nxt[cur[-1]] not in cur:
                cur.append(nxt[cur[-1]])
            if len(cur) > len(best_chain):
                best_chain = cur
        chain = best_chain
    else:
        u0 = picked[0][0]
        chain = [u0, nxt[u0]]

    # Extrude n_rows rows outward from `chain` along (cos(ang)*out_dir, sin(ang)*+Z).
    ang = math.radians(float(tab.lift_angle_deg))
    n_rows = max(2, int(round(tab.length / row_spacing)))
    step_vec = np.array([math.cos(ang) * out_dir[0], math.cos(ang) * out_dir[1], math.sin(ang)]) * (tab.length / n_rows)

    new_verts = list(verts)
    new_faces = list(faces)
    new_dist = list(dist_edge)
    tab_flags = [False] * len(verts)

    prev_row = list(chain)
    for r in range(1, n_rows + 1):
        row = []
        for idx in chain:
            base = verts[idx]
            p = base + step_vec * r
            row.append(len(new_verts))
            new_verts.append(p)
            new_dist.append(-float(r) * (tab.length / n_rows))
            tab_flags.append(True)
        for k in range(len(chain) - 1):
            # Boundary edge prev_row[k] -> prev_row[k+1] has interior on its left; new outward quad keeps CCW +Z normal.
            a, b = prev_row[k], prev_row[k + 1]
            c, d = row[k], row[k + 1]
            new_faces.append((a, c, d))
            new_faces.append((a, d, b))
        prev_row = row

    return (np.asarray(new_verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int32),
            np.asarray(new_dist, dtype=np.float64), np.asarray(tab_flags, dtype=bool))


def _split_tear_line(verts: np.ndarray, faces: np.ndarray, dist_edge: np.ndarray,
                     bonded: np.ndarray, anchor: np.ndarray, tab_mask: np.ndarray,
                     tear_line) -> tuple[tuple, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split mesh triangles into two pieces along tear_line with 0.000 mm coincident boundary vertex pairs."""
    cents = verts[faces].mean(axis=1)
    if tear_line.kind == 'rim':
        tri_dist = dist_edge[faces].mean(axis=1)
        is_piece1 = (tri_dist <= tear_line.offset_m) & ~np.any(tab_mask[faces], axis=1)
        # Keep a clean bridge connecting the pull tab into the main inner sheet (piece 0) so pulling the tab
        # propagates a continuous tear around the rim instead of detaching only the tab root.
        if np.any(tab_mask):
            tab_pts = verts[tab_mask, :2]
            tab_root = tab_pts[np.argmin(np.linalg.norm(tab_pts, axis=1))]
            bridge_r = max(tear_line.offset_m * 1.6, 0.014)
            near_tab = np.linalg.norm(cents[:, :2] - tab_root[None, :], axis=1) <= bridge_r
            is_piece1 &= ~near_tab
    else:
        # 'line': split across local x = offset_m - centroid_x (shifted chord across the sheet).
        x_cut = float(tear_line.offset_m)
        is_piece1 = cents[:, 0] < -x_cut

    if not np.any(is_piece1) or np.all(is_piece1):
        # Degenerate split: keep single piece without seam.
        return (((verts, faces),), verts, faces, bonded, anchor, tab_mask,
                np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float64))

    f0 = faces[~is_piece1]
    f1 = faces[is_piece1]
    v0_idx = np.unique(f0)
    v1_idx = np.unique(f1)
    shared = np.intersect1d(v0_idx, v1_idx)

    map0 = np.full(len(verts), -1, dtype=np.int32)
    map0[v0_idx] = np.arange(len(v0_idx), dtype=np.int32)
    p0_v = verts[v0_idx].copy()
    p0_f = map0[f0]

    offset = len(v0_idx)
    map1 = np.full(len(verts), -1, dtype=np.int32)
    map1[v1_idx] = np.arange(len(v1_idx), dtype=np.int32)
    p1_v = verts[v1_idx].copy()
    p1_f = map1[f1]

    # Build coincident seam vertex pairs + tributary seam edge lengths along shared boundary edges.
    edges0 = set()
    for tri in f0:
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            edges0.add((min(u, v), max(u, v)))
    shared_edges = set()
    for tri in f1:
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            e = (min(u, v), max(u, v))
            if e in edges0:
                shared_edges.add(e)

    v_len = {}
    for u, v in shared_edges:
        length = float(np.linalg.norm(verts[v] - verts[u]))
        v_len[u] = v_len.get(u, 0.0) + 0.5 * length
        v_len[v] = v_len.get(v, 0.0) + 0.5 * length

    pairs = []
    lengths = []
    for orig in shared:
        if int(orig) in v_len:
            pairs.append((int(map0[orig]), int(offset + map1[orig])))
            lengths.append(v_len[int(orig)])

    all_v = np.vstack([p0_v, p1_v])
    all_f = np.vstack([p0_f, p1_f + offset])
    b0 = bonded[v0_idx].copy()
    if tear_line.kind == 'rim':
        # Piece 0 is the inner peel-off sheet; only the rim ring (piece 1) stays bonded outside the tear seam.
        shared_set = set(int(x) for x in shared)
        for loc_i, orig_i in enumerate(v0_idx):
            if int(orig_i) in shared_set or dist_edge[orig_i] <= tear_line.offset_m + 1e-6:
                b0[loc_i] = False
    all_bonded = np.concatenate([b0, bonded[v1_idx]])
    all_anchor = np.concatenate([anchor[v0_idx], anchor[v1_idx]])
    all_tab = np.concatenate([tab_mask[v0_idx], tab_mask[v1_idx]])
    pieces = ((p0_v, p0_f), (p1_v, p1_f))
    return (pieces, all_v, all_f, all_bonded, all_anchor, all_tab,
            np.asarray(pairs, dtype=np.int32).reshape(-1, 2), np.asarray(lengths, dtype=np.float64))


def build_film_mesh(film, *, default_clearance: float = 0.0) -> FilmMesh:
    """Build world-frame adhered-film geometry and adhesion/tear masks from a `UipcFilm` contract."""
    if film.shape == 'rectangle':
        verts, faces, dist_edge = _rect_mesh(film.size, film.cells)
    elif film.shape == 'disk':
        verts, faces, dist_edge = _disk_mesh(film.radius, film.cells)
    else:
        verts, faces, dist_edge = _poly_mesh(film.outline, film.cells)
    body_lo = verts[:, :2].min(axis=0)
    body_hi = verts[:, :2].max(axis=0)
    body_span = np.maximum(body_hi - body_lo, 1e-6)

    if film.tab is not None:
        spacing = .008
        if film.rebond and film.shape == 'rectangle':
            axis = 1 if film.tab.side in ('-y', '+y') else 0
            spacing = film.size[axis] / film.cells[axis]
        verts, faces, dist_edge, tab_mask = _attach_tab(verts, faces, dist_edge, film.tab, spacing)
    else:
        tab_mask = np.zeros(len(verts), dtype=bool)

    if film.adhesion_zone == 'rim':
        bonded = (~tab_mask) & (dist_edge <= film.rim_width + 1e-6)
    else:
        bonded = ~tab_mask

    anchor = np.zeros(len(verts), dtype=bool)
    if film.anchor_edge is not None:
        non_tab = ~tab_mask
        xs, ys = verts[:, 0], verts[:, 1]
        tol = 1e-3
        if film.anchor_edge == '+x':
            anchor = non_tab & (xs >= xs[non_tab].max() - tol)
        elif film.anchor_edge == '-x':
            anchor = non_tab & (xs <= xs[non_tab].min() + tol)
        elif film.anchor_edge == '+y':
            anchor = non_tab & (ys >= ys[non_tab].max() - tol)
        elif film.anchor_edge == '-y':
            anchor = non_tab & (ys <= ys[non_tab].min() + tol)
        bonded |= anchor

    if film.tear_line is not None:
        pieces_loc, all_v_loc, all_f, bonded, anchor, tab_mask, seam_pairs, seam_lengths = _split_tear_line(
            verts, faces, dist_edge, bonded, anchor, tab_mask, film.tear_line)
    else:
        pieces_loc = ((verts, faces),)
        all_v_loc = verts
        all_f = faces
        seam_pairs = np.zeros((0, 2), dtype=np.int32)
        seam_lengths = np.zeros((0,), dtype=np.float64)

    rot = np.asarray(rotation_matrix(film.quaternion), dtype=np.float64)
    pos = np.asarray(film.position, dtype=np.float64)
    outward = rot @ np.array([0.0, 0.0, 1.0])
    clear = float(default_clearance if film.clearance is None else film.clearance)
    shift = pos + outward * clear

    pieces = tuple((pv @ rot.T + shift, pf.copy()) for pv, pf in pieces_loc)
    all_v = all_v_loc @ rot.T + shift
    normals = np.broadcast_to(outward[None, :], (len(all_v), 3)).copy()
    areas = _vertex_areas(all_v, all_f)
    uv_raw = (all_v_loc[:, :2] - body_lo[None, :]) / body_span[None, :]
    uvs = np.column_stack([np.clip(uv_raw[:, 0], 0.004, 0.996), np.clip(1.0 - uv_raw[:, 1], 0.004, 0.996)])
    return FilmMesh(pieces=pieces, vertices=all_v, faces=all_f, normals=normals, areas=areas,
                    bonded_mask=bonded, anchor_mask=anchor, tab_mask=tab_mask,
                    seam_pairs=seam_pairs, seam_lengths=seam_lengths, uvs=uvs)


def build_soft_substrate_mesh(sub) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Regular hex->5-tet tetrahedral mesh for a `UipcSoftSubstrate`.

    Returns `(vertices [N, 3], tets [T, 4], surface_faces [F, 3], bottom_indices [B])` in world frame.
    """
    lx, ly, lz = [float(v) for v in sub.size]
    nx, ny, nz = [int(v) for v in sub.cells]
    xs = np.linspace(-0.5 * lx, 0.5 * lx, nx + 1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, ny + 1)
    zs = np.linspace(-0.5 * lz, 0.5 * lz, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    verts_loc = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def vid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k); v100 = vid(i + 1, j, k)
                v010 = vid(i, j + 1, k); v110 = vid(i + 1, j + 1, k)
                v001 = vid(i, j, k + 1); v101 = vid(i + 1, j, k + 1)
                v011 = vid(i, j + 1, k + 1); v111 = vid(i + 1, j + 1, k + 1)
                # 5-tet Kuhn/alternating decomposition (conforms across shared faces).
                if (i + j + k) % 2 == 0:
                    cell = [(v000, v100, v110, v101), (v000, v110, v010, v011),
                            (v000, v011, v001, v101), (v110, v111, v011, v101),
                            (v000, v110, v011, v101)]
                else:
                    cell = [(v000, v100, v010, v001), (v100, v110, v010, v111),
                            (v100, v101, v001, v111), (v010, v011, v001, v111),
                            (v100, v010, v001, v111)]
                for a, b, c, d in cell:
                    det = float(np.linalg.det(np.array([verts_loc[b] - verts_loc[a],
                                                        verts_loc[c] - verts_loc[a],
                                                        verts_loc[d] - verts_loc[a]])))
                    tets.append((a, b, c, d) if det > 0 else (a, b, d, c))

    # Extract outer boundary faces (for rendering).
    face_counts = {}
    for a, b, c, d in tets:
        for tri in ((a, c, b), (a, b, d), (b, c, d), (c, a, d)):
            key = tuple(sorted(tri))
            face_counts.setdefault(key, []).append(tri)
    surf_faces = np.asarray([tris[0] for tris in face_counts.values() if len(tris) == 1], dtype=np.int32)
    bottom = np.flatnonzero(verts_loc[:, 2] <= -0.5 * lz + 1e-9).astype(np.int32)

    rot = np.asarray(rotation_matrix(sub.quaternion), dtype=np.float64)
    pos = np.asarray(sub.position, dtype=np.float64)
    verts = verts_loc @ rot.T + pos
    return verts, np.asarray(tets, dtype=np.int32), surf_faces, bottom
