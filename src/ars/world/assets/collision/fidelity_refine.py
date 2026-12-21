"""Geometric refinement strategies (shell grid and planar spatial refinement) for collision fidelity."""
import concurrent.futures
import math
import os
import time

from ars.world.assets.collision.convex_cache import available_cores
from ars.world.assets.collision.fidelity_geom import (
    MIN_PIECE_VOLUME_M3,
    SAGITTA,
    SMALL_PROP_DIAG_M,
    SPACING_M,
    _is_better_result,
    _sample,
    VisualReference,
    check_openings,
    deviation,
    shell_hull,
)


def _refine_workers():
    cores = available_cores()
    cap = 2 if os.environ.get('OMP_NUM_THREADS') == '1' else 4
    return min(cap, max(1, cores // 2))


def _clip(patch, normal, origin):
    """The part of `patch` on the +normal side of the plane (faces cut exactly at it)."""
    import trimesh
    vertices, faces = trimesh.intersections.slice_faces_plane(patch.vertices, patch.faces, plane_normal=normal,
                                                              plane_origin=origin)[:2]
    return trimesh.Trimesh(vertices, faces, process=False) if len(faces) else None


def _halves(patch, normal, origin):
    import numpy as np
    normal = np.asarray(normal, dtype=float)
    return [_clip(patch, normal, origin), _clip(patch, -normal, origin)]


def _excess(patch):
    """How far the hull of a surface patch reaches beyond the patch (hull samples to patch samples), metres."""
    import numpy as np
    import trimesh
    from scipy.spatial import cKDTree
    hull = shell_hull(patch.vertices)
    surface = np.vstack((trimesh.sample.sample_surface(patch, 1500, seed=0)[0],
                         patch.vertices[::max(1, len(patch.vertices) // 1500)]))
    return float(cKDTree(surface).query(trimesh.sample.sample_surface(hull, 400, seed=1)[0])[0].max())


def _levels(patch, axis, lo, hi, count=3):
    """Cut heights along `axis` just on the open side of the largest flat faces facing it (above a vessel floor, below
    a shelf's underside), heaviest first, inside (lo, hi)."""
    import numpy as np
    flat = np.abs(patch.face_normals @ axis) > .9
    if not flat.any():
        return []
    heights = patch.triangles_center[flat] @ axis
    signed = patch.area_faces[flat] * np.sign(patch.face_normals[flat] @ axis)
    levels = {}
    for b, w, h in zip(np.round(heights / 5e-4), signed, heights):
        row = levels.setdefault(b, [0., 0., h])
        row[0] += abs(w)
        row[1] += w
    margin = 1e-3
    out = [h + math.copysign(2e-4, side) for _, side, h in sorted(levels.values(), key=lambda x: -x[0])[:count]]
    return [h for h in out if lo + margin < h < hi - margin]


def _fast_loose_groups(patch):
    """Loose connected components of `patch` via trimesh.split (cached once per cell in `_cartesian_candidates` so
    all three axes reuse the split without diverging from exact trimesh submesh ordering)."""
    if len(patch.faces) < 2 or len(patch.faces) >= 200_000:
        return []
    groups = patch.split(only_watertight=False, repair=False)
    return groups if 2 <= len(groups) <= 2000 else []


def _groups(patch, order_axis_of, cached_groups=None):
    """Two halves of a patch's loose groups (sorted along the axis `order_axis_of(group centres)` picks), or None."""
    import numpy as np
    import trimesh
    groups = _fast_loose_groups(patch) if cached_groups is None else cached_groups
    if len(groups) < 2:
        return None
    keys = order_axis_of(groups)
    order = np.argsort(keys, kind='stable')
    gaps = np.diff(np.asarray(keys)[order])
    cut = int(np.argmax(gaps)) + 1
    return [trimesh.util.concatenate([groups[i] for i in part]) for part in (order[:cut], order[cut:])]


def _cartesian_candidates(cell):
    """Loose groups apart; each axis halved at the middle and beside its flat faces."""
    import numpy as np
    patch = cell['patch']
    out = []
    groups = _fast_loose_groups(patch)
    if len(groups) >= 2:
        centres = [g.bounds.mean(axis=0) for g in groups]
        for k in range(3):
            apart = _groups(patch, lambda _, k=k, c=centres: [pt[k] for pt in c], cached_groups=groups)
            if apart:
                out.append([dict(patch=h) for h in apart])
    for k in range(3):
        axis = np.eye(3)[k]
        lo, hi = patch.bounds[:, k]
        if hi - lo < 1e-4:
            continue
        for h in [(lo + hi) / 2, *_levels(patch, axis, lo, hi)]:
            out.append([dict(patch=p) for p in _halves(patch, axis, axis * h)])
    return out


def vessel_axis(mesh):
    """(centre, axis, vessel score): for straight-walled shapes (max wall_frac >= 0.45: mugs, buckets, tubs,
    ranges, benches) uses the axis with the highest perpendicular wall-area fraction; for curved hemispherical bowls
    (max wall_frac < 0.45) falls back to radial-normal axial symmetry."""
    import numpy as np
    normals, areas, centres = mesh.face_normals, mesh.area_faces, mesh.triangles_center
    total_area = max(float(areas.sum()), 1e-12)
    wall_fracs = [float(areas[np.abs(normals[:, k]) < .3].sum() / total_area) for k in range(3)]
    max_wf = max(wall_fracs)
    if max_wf >= 0.45:
        k = int(np.argmax(wall_fracs))
        axis = np.eye(3)[k]
        plane = [j for j in range(3) if j != k]
        wall = np.abs(normals[:, k]) < .3
        centre = mesh.bounds.mean(axis=0)
        if wall.any():
            n2 = normals[wall][:, plane]
            n2_norm = np.linalg.norm(n2, axis=1, keepdims=True)
            valid = n2_norm[:, 0] > 1e-6
            if valid.any():
                n2 = n2[valid] / n2_norm[valid]
                p2 = centres[wall][valid][:, plane]
                w = areas[wall][valid]
                projector = np.eye(2)[None] - n2[:, :, None] * n2[:, None, :]
                lhs = np.einsum('n,nij->ij', w, projector)
                rhs = np.einsum('n,nij,nj->i', w, projector, p2)
                if np.linalg.cond(lhs) < 1e6:
                    centre[plane] = np.linalg.solve(lhs, rhs)
        return centre, axis, max_wf

    # Curved/hemispherical vessel fallback (e.g. mixing bowl where walls slope > 17 deg so wall_frac < 0.45).
    best = None
    for k in range(3):
        axis = np.eye(3)[k]
        plane = [j for j in range(3) if j != k]
        side = np.abs(normals[:, k]) < .92
        side_frac = float(areas[side].sum() / total_area)
        if side_frac < 0.12:
            continue
        n2 = normals[side][:, plane]
        n2_norm = np.linalg.norm(n2, axis=1, keepdims=True)
        valid = n2_norm[:, 0] > 1e-6
        if not valid.any():
            continue
        n2 = n2[valid] / n2_norm[valid]
        p2 = centres[side][valid][:, plane]
        w = areas[side][valid]
        projector = np.eye(2)[None] - n2[:, :, None] * n2[:, None, :]
        lhs = np.einsum('n,nij->ij', w, projector)
        rhs = np.einsum('n,nij,nj->i', w, projector, p2)
        centre = mesh.bounds.mean(axis=0)
        if np.linalg.cond(lhs) < 1e6:
            centre[plane] = np.linalg.solve(lhs, rhs)
        r2 = p2 - centre[plane]
        r2_norm = np.linalg.norm(r2, axis=1)
        nz = r2_norm > 1e-4
        if not nz.any():
            continue
        cos_rad = np.abs(np.einsum('ij,ij->i', r2[nz] / r2_norm[nz, None], n2[nz]))
        rad_score = float(np.sum(w[nz] * (cos_rad ** 2)) / max(float(w[nz].sum()), 1e-12))
        ext_uv = sorted(float(x) for x in mesh.extents[plane])
        aspect = ext_uv[0] / max(ext_uv[1], 1e-9)
        score = rad_score * (0.5 + 0.5 * aspect) * (0.4 + 0.6 * max(wall_fracs[k], side_frac * 0.8))
        if best is None or score > best[0]:
            best = (score, centre, axis, max(wall_fracs[k], rad_score * side_frac))
    if best is None:
        return mesh.bounds.mean(axis=0), np.array([0., 0., 1.]), 0.0
    return best[1], best[2], best[3]


def _is_vessel_candidate(mesh, opening_probes=None):
    """Whether cylindrical `shell grid` is a productive strategy for `mesh`: runs on hollow cavities/vessels/enclosures
    and high-wall-fraction non-clutter shapes, skipping tiny solid props and thin flat tools."""
    import numpy as np
    centre, axis, vscore = vessel_axis(mesh)
    k = int(np.argmax(axis))
    plane = [j for j in range(3) if j != k]
    ext_uv = sorted(float(x) for x in mesh.extents[plane])
    aspect = ext_uv[0] / max(ext_uv[1], 1e-9)
    has_cavity = opening_probes is not None and len(opening_probes) >= 4
    if has_cavity:
        return vscore >= 0.45
    diag = float(np.linalg.norm(mesh.extents))
    return diag >= SMALL_PROP_DIAG_M and vscore >= 0.70 and aspect >= 0.55


def _cylinder_candidates(centre, axis):
    """Cells of a vessel: radially separate loose groups apart; angular sector halved; height band halved."""
    import numpy as np
    k = int(np.argmax(axis))
    u, v = [np.eye(3)[j] for j in range(3) if j != k]

    def radius_of(points):
        rel = points - centre
        return np.linalg.norm(np.stack((rel @ u, rel @ v), 1), axis=1)

    def candidates(cell):
        patch, (a, b), (lo, hi) = cell['patch'], cell['theta'], cell['z']
        out = []
        apart = _groups(patch, lambda groups: [float(np.median(radius_of(g.vertices))) for g in groups])
        if apart:
            out.append([dict({k: v for k, v in cell.items() if k != 'hull'}, patch=h) for h in apart])
        if b - a > 1e-3 and not cell.get('intact_cap'):
            mid = (a + b) / 2
            normal = -math.sin(mid) * u + math.cos(mid) * v
            above, below = _halves(patch, normal, centre)
            out.append([dict({k: v for k, v in cell.items() if k != 'hull'}, patch=below, theta=(a, mid)), dict({k: v for k, v in cell.items() if k != 'hull'}, patch=above, theta=(mid, b))])
        base = centre @ axis
        for h in [(lo + hi) / 2, *_levels(patch, axis, lo, hi)]:
            upper, lower = _halves(patch, axis, centre + axis * (h - base))
            out.append([dict({k: v for k, v in cell.items() if k != 'hull'}, patch=lower, z=(lo, h), intact_cap=False),
                        dict({k: v for k, v in cell.items() if k != 'hull'}, patch=upper, z=(h, hi), intact_cap=False)])
        if b - a < math.pi / 2:
            mid = (a + b) / 2
            outward = math.cos(mid) * u + math.sin(mid) * v
            reach = patch.vertices @ outward
            near, far = float(reach.min()), float(reach.max())
            for h in [(near + far) / 2, *_levels(patch, outward, near, far)]:
                out.append([p and dict({k: v for k, v in cell.items() if k != 'hull'}, patch=p, intact_cap=False) for p in _halves(patch, outward, outward * h)])
        return out
    return candidates


def _best_split(cell, candidates, deadline=None):
    """The candidate split whose worse half reaches least beyond its patch."""
    best = None
    for parts in candidates(cell):
        if deadline is not None and time.monotonic() > deadline:
            break
        parts = [p for p in parts if p and p['patch'] is not None and len(p['patch'].faces)]
        if len(parts) < 2:
            continue
        try:
            score = max(_excess(p['patch']) for p in parts)
        except Exception:
            continue
        if best is None or score < best[0]:
            best = (score, parts)
    return best[1] if best else []


def _merge_cells(cells, limit, deadline=None):
    """Join touching cells whose joint hull stays within `limit` of their surface, cheapest first."""
    import numpy as np
    import trimesh
    if len(cells) < 2:
        return list(cells), 0
    lows = np.array([c['patch'].bounds[0] for c in cells])
    highs = np.array([c['patch'].bounds[1] for c in cells])
    pairs = []
    for i in range(len(cells)):
        if deadline is not None and time.monotonic() > deadline:
            break
        touch = np.flatnonzero((lows[i + 1:] <= highs[i] + 1e-6).all(1) & (highs[i + 1:] >= lows[i] - 1e-6).all(1)) + i + 1
        for j in touch:
            if deadline is not None and time.monotonic() > deadline:
                break
            joined = trimesh.util.concatenate([cells[i]['patch'], cells[j]['patch']])
            try:
                cost = _excess(joined)
            except Exception:
                continue
            if cost <= limit:
                pairs.append((cost, i, j, joined))
    used, merged = set(), []
    for cost, i, j, joined in sorted(pairs, key=lambda p: p[0]):
        if i in used or j in used:
            continue
        used.update((i, j))
        cell = dict(cells[i], patch=joined)
        cell.pop('hull', None)
        for key in ('theta', 'z'):
            if key in cell:
                cell[key] = (min(cells[i][key][0], cells[j][key][0]), max(cells[i][key][1], cells[j][key][1]))
        merged.append(cell)
    return [c for k, c in enumerate(cells) if k not in used] + merged, len(merged)


def refine(mesh, cells, split, budget, goal, deadline, history, *, visual_ref=None, opening_probes=None):
    """Split the cells whose hull misses the visual surface by more than `goal` (worst first) until every cell fits,
    the pieces reach `budget` or the deadline passes. Evaluates full-resolution COL-02 (accelerated by VisualReference,
    progressive plane pruning, and cached hulls) on every round so intermediate optima are never missed."""
    best, best_open, merged_once = None, None, False
    workers = _refine_workers()
    def _hull_of(cell):
        h = cell.get('hull')
        if h is None:
            h = shell_hull(cell['patch'].vertices)
            cell['hull'] = h
        return h

    while True:
        pieces = [_hull_of(c) for c in cells]
        measured = deviation(mesh, pieces, visual_ref=visual_ref, coarse=False)
        op = check_openings(pieces, opening_probes)
        history.append(dict(pieces=len(pieces), deviation_m=measured['max_m'], mean_m=measured['mean_m']))
        if best is None or _is_better_result(len(pieces), measured['max_m'], op['sealed'],
                                             len(best[0]), best[1]['max_m'], best_open['sealed'], goal):
            best = (pieces, measured)
            best_open = op
        if (measured['max_m'] <= goal and not op['sealed']) or time.monotonic() > deadline:
            return best

        order = sorted(range(len(cells)), key=lambda i: -measured['piece_m'][i])
        room = budget - len(cells)
        worst = measured['piece_m'][order[0]]
        to_split = []
        for i in order:
            if len(to_split) >= max(1, room) or room <= 0:
                break
            if measured['piece_m'][i] <= max(goal, .9 * worst):
                break
            to_split.append(i)

        replaced = {}
        if to_split:
            if workers > 1 and len(to_split) >= 2:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(to_split))) as pool:
                    futs = [(i, pool.submit(_best_split, cells[i], split, deadline)) for i in to_split]
                    for i, fut in futs:
                        parts = fut.result()
                        if len(parts) >= 2 and len(parts) - 1 <= room:
                            replaced[i] = parts
                            room -= len(parts) - 1
            else:
                for i in to_split:
                    if time.monotonic() > deadline:
                        break
                    parts = _best_split(cells[i], split, deadline)
                    if len(parts) < 2:
                        continue
                    if len(parts) - 1 > room:
                        break
                    replaced[i] = parts
                    room -= len(parts) - 1

        if not replaced:
            if merged_once or len(cells) < budget or time.monotonic() > deadline:
                return best
            keep = [c for k, c in enumerate(cells) if measured['piece_m'][k] >= .5 * worst]
            rest = [c for k, c in enumerate(cells) if measured['piece_m'][k] < .5 * worst]
            rest, freed = _merge_cells(rest, .5 * goal, deadline=deadline)
            merged_once = True
            if not freed:
                return best
            cells = keep + rest
            continue
        merged_once = False
        cells = [p for i, c in enumerate(cells) for p in replaced.get(i, [c])]


def shell_grid(mesh, budget, goal, deadline, history, *, visual_ref=None, opening_probes=None):
    """Vessel cells: keeps a thin flat floor intact as ONE solid convex piece on true hollow vessels (preventing
    thin-floor wedge leaks), slices hollow walls into angular sectors sized for the sagitta target, and refines."""
    import numpy as np
    from ars.world.assets.collision.convex import decimate
    work = decimate(mesh, max_faces=20_000) if len(mesh.faces) > 35_000 else mesh
    centre, axis, _ = vessel_axis(work)
    k = int(np.argmax(axis))
    u, v = [np.eye(3)[j] for j in range(3) if j != k]
    z = work.vertices @ axis
    lo, hi = float(z.min()), float(z.max())
    height = hi - lo

    base_cells = []
    wall_mesh = work
    wall_lo, wall_hi = lo, hi
    base_z = float(centre @ axis)
    floor_cut = None
    has_cavity = opening_probes is not None and len(opening_probes) >= 4
    if has_cavity and height >= 4 * goal:
        ref_pts = (visual_ref.coarse_ref_v if (visual_ref is not None and len(visual_ref.coarse_ref_v) >= 2000)
                   else _sample(work, max(SPACING_M, goal), 0, 12_000)[0])
        if len(ref_pts) >= 32:
            pz = ref_pts @ axis
            pr = np.hypot((ref_pts - centre) @ u, (ref_pts - centre) @ v)
            r_out = float(np.percentile(pr, 90))
            if r_out >= 3 * goal:
                nbins = 40
                edges = np.linspace(lo, hi, nbins + 1)
                rmin = np.full(nbins, np.inf)
                for b_idx in range(nbins):
                    bm = (pz >= edges[b_idx]) & (pz <= edges[b_idx + 1])
                    if bm.any():
                        rmin[b_idx] = float(np.percentile(pr[bm], 2))
                hollow = rmin >= 0.35 * r_out
                max_cap_bin = max(2, int(0.30 * nbins))
                if not hollow[0] and hollow[max_cap_bin:].all():
                    solid_lo = np.flatnonzero(~hollow[:max_cap_bin])
                    last_solid = int(solid_lo[-1])
                    core = pz[(pr < 0.35 * r_out) & (pz <= edges[last_solid + 1])]
                    if len(core):
                        fh = float(np.percentile(core, 99.5)) + 0.0005
                        if lo + 0.001 < fh < lo + 0.30 * height:
                            floor_cut = (fh, 'lo')
                elif not hollow[-1] and hollow[:nbins - max_cap_bin].all():
                    solid_hi = np.flatnonzero(~hollow[nbins - max_cap_bin:]) + (nbins - max_cap_bin)
                    first_solid = int(solid_hi[0])
                    core = pz[(pr < 0.35 * r_out) & (pz >= edges[first_solid])]
                    if len(core):
                        ch = float(np.percentile(core, 0.5)) - 0.0005
                        if hi - 0.30 * height < ch < hi - 0.001:
                            floor_cut = (ch, 'hi')
    if floor_cut is not None:
        cut_h, side = floor_cut
        upper, lower = _halves(work, axis, centre + axis * (cut_h - base_z))
        cap, rest = (lower, upper) if side == 'lo' else (upper, lower)
        if cap is not None and len(cap.faces) and rest is not None and len(rest.faces):
            try:
                cap_hull = shell_hull(cap.vertices)
                cap_open = check_openings([cap_hull], opening_probes)
                if _excess(cap) <= max(1.5 * goal, 0.005) and not cap_open['sealed'] and cap_open['blocked'] == 0:
                    cap_z = (lo, cut_h) if side == 'lo' else (cut_h, hi)
                    base_cells.append(dict(patch=cap, theta=(-math.pi, math.pi), z=cap_z, intact_cap=True))
                    wall_mesh = rest
                    if side == 'lo':
                        wall_lo = cut_h
                    else:
                        wall_hi = cut_h
            except Exception:
                pass

    wall = np.abs(wall_mesh.face_normals @ axis) < .45
    rel = (wall_mesh.triangles_center[wall] if wall.any() else wall_mesh.vertices) - centre
    radius = float(np.percentile(np.linalg.norm(np.stack((rel @ u, rel @ v), 1), axis=1), 25)) if len(rel) else 0.
    sectors = 4
    if radius > goal:
        sectors = math.ceil(math.pi / math.acos(max(-1., 1 - SAGITTA * goal / radius)))
    max_init = max(4, min(16, (budget - len(base_cells)) // 2))
    sectors = int(min(max(sectors, 4), max_init))

    cells = list(base_cells)
    step = 2 * math.pi / sectors
    for s in range(sectors):
        a, b = -math.pi + s * step, -math.pi + (s + 1) * step
        sector = _clip(wall_mesh, -math.sin(a) * u + math.cos(a) * v, centre)
        sector = sector and _clip(sector, math.sin(b) * u - math.cos(b) * v, centre)
        if sector is not None and len(sector.faces):
            cells.append(dict(patch=sector, theta=(a, b), z=(wall_lo, wall_hi)))
    if not cells or len(cells) > budget:
        cells = [dict(patch=work, theta=(-math.pi, math.pi), z=(lo, hi))]
    return refine(mesh, cells, _cylinder_candidates(centre, axis), budget, goal, deadline, history,
                  visual_ref=visual_ref, opening_probes=opening_probes)


def spatial(mesh, budget, goal, deadline, history, *, visual_ref=None, opening_probes=None):
    from ars.world.assets.collision.convex import decimate
    work = decimate(mesh, max_faces=20_000) if len(mesh.faces) > 35_000 else mesh
    return refine(mesh, [dict(patch=work)], _cartesian_candidates, budget, goal, deadline, history,
                  visual_ref=visual_ref, opening_probes=opening_probes)
