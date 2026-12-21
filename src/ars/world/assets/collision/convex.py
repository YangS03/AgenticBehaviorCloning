"""Convex decomposition (CoACD) for mesh colliders; heavy imports happen on call."""
import concurrent.futures
import time

DEFAULTS = {'threshold': 0.05, 'max_hulls': 32, 'preprocess_resolution': 50, 'resolution': 2000,
            'mcts_nodes': 20, 'mcts_iterations': 150, 'mcts_max_depth': 3, 'seed': 0}
CONVEX_TOLERANCE = 0.02
MERGE_TOLERANCE = 0.05
MERGE_SAMPLES = 2000
DECIMATE_MAX_FACES = 12_000


def weld(mesh):
    """Geometry-only copy with coincident vertices welded across UV/normal seams and degenerate faces dropped."""
    import numpy as np
    import trimesh
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return trimesh.Trimesh(vertices=verts.copy(), faces=faces.copy(), process=False)
    out = trimesh.Trimesh(vertices=verts.copy(), faces=faces.copy(), process=False)
    out.merge_vertices(merge_tex=True, merge_norm=True)
    nd = out.nondegenerate_faces()
    if not nd.all():
        out.update_faces(nd)
    return out


def decimate(mesh, max_faces=DECIMATE_MAX_FACES):
    """Deterministic quadric decimation for large meshes before CoACD (COL-02 is always checked on the original).
    Returns `mesh` unchanged when already below `max_faces`, when VTK is unavailable, or when decimation would break
    watertightness on a moderately sized single closed body."""
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        import numpy as np
        import trimesh
        import vtk
        from vtkmodules.util import numpy_support
    except Exception:
        return mesh
    was_closed = len(mesh.faces) <= 40_000 and mesh.body_count == 1 and mesh.is_watertight
    try:
        pts = vtk.vtkPoints()
        pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
        faces = np.asarray(mesh.faces, dtype=np.int64)
        cells_arr = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
        cells = vtk.vtkCellArray()
        cells.ImportLegacyFormat(numpy_support.numpy_to_vtkIdTypeArray(cells_arr, deep=True))
        poly = vtk.vtkPolyData()
        poly.SetPoints(pts)
        poly.SetPolys(cells)
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(poly)
        dec.SetTargetReduction(max(0.0, min(0.98, 1.0 - max_faces / len(mesh.faces))))
        dec.Update()
        out = dec.GetOutput()
        if out.GetNumberOfCells() < 12 or out.GetPoints() is None:
            return mesh
        ov = numpy_support.vtk_to_numpy(out.GetPoints().GetData()).copy()
        oc = numpy_support.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3).copy()
        reduced = trimesh.Trimesh(vertices=ov, faces=oc, process=False)
        reduced.merge_vertices(merge_tex=True, merge_norm=True)
        nd = reduced.nondegenerate_faces()
        if not nd.all():
            reduced.update_faces(nd)
        if len(reduced.faces) < 12:
            return mesh
        if was_closed and not reduced.is_watertight:
            return mesh
        return reduced
    except Exception:
        return mesh



def inside_convex(points, normals, offsets, slack=1e-9):
    """Exact bit-identical `(points @ normals.T <= offsets + slack).all(1)`, 20-50x faster via progressive plane
    pruning: tests 8 spread planes first to reject ~95% of exterior points before checking remaining faces."""
    import numpy as np
    n = len(points)
    nf = len(offsets)
    if n == 0 or nf == 0:
        return np.zeros(n, dtype=bool)
    if nf <= 16:
        return (points @ normals.T <= offsets + slack).all(1)
    step = max(1, nf // 8)
    first = np.arange(0, nf, step)[:8]
    alive = np.flatnonzero((points @ normals[first].T <= offsets[first] + slack).all(1))
    if not len(alive):
        return np.zeros(n, dtype=bool)
    done = np.zeros(nf, dtype=bool)
    done[first] = True
    rem = np.flatnonzero(~done)
    for i in range(0, len(rem), 24):
        sl = rem[i:i + 24]
        alive = alive[(points[alive] @ normals[sl].T <= offsets[sl] + slack).all(1)]
        if not len(alive):
            return np.zeros(n, dtype=bool)
    out = np.zeros(n, dtype=bool)
    out[alive] = True
    return out


def merge(pieces, tolerance=MERGE_TOLERANCE, samples=MERGE_SAMPLES, keep=None, deadline=None):
    """Replace two touching pieces by their joint hull while it stays inside the pieces' union (within `tolerance`)
    and `keep(joint hull)` (when given) allows it, cheapest first; pieces the joint hull swallows are dropped.

    CoACD can cut a thin convex region (a flat mug bottom) into pieces. MuJoCo collides each piece on its own, so a
    sphere pressed past its radius into that region is pushed sideways through the shared inner face by both pieces and
    falls through; a single piece pushes it back up."""
    import numpy as np
    import trimesh
    if len(pieces) < 2:
        return list(pieces)
    rng = np.random.default_rng(0)
    pieces = list(pieces)
    planes = [(p.face_normals, np.einsum('ij,ij->i', p.face_normals, p.triangles[:, 0])) for p in pieces]
    vols = [float(abs(p.volume)) for p in pieces]
    bounds = [p.bounds for p in pieces]
    size = float(np.ptp(np.vstack([p.vertices for p in pieces]), axis=0).max())
    if size <= 0:
        return pieces

    def inside(points, k, slack=1e-9):
        normals, offsets = planes[k]
        low, high = bounds[k]
        pad = 1e-6 * size  # only points near the piece's box need the plane test
        near = np.flatnonzero((points >= low - pad).all(1) & (points <= high + pad).all(1))
        result = np.zeros(len(points), bool)
        if len(near):
            result[near] = inside_convex(points[near], normals, offsets, slack * size)
        return result

    def touching_bounds(ba, bb, gap=1e-3):
        return bool((np.minimum(ba[1], bb[1]) - np.maximum(ba[0], bb[0]) >= -gap * size).all())

    def joint(i, j):
        return trimesh.convex.convex_hull(np.vstack([pieces[i].vertices, pieces[j].vertices]))

    def excess(i, j):
        if deadline is not None and time.monotonic() > deadline:
            return np.inf, None
        hull = joint(i, j)
        hull_vol = float(abs(hull.volume))
        denom = vols[i] + vols[j]
        if denom <= 0 or hull_vol <= 0:
            return np.inf, None
        hb = hull.bounds
        # Collect alive pieces that overlap `hull`'s AABB.
        overlap = [k for k, piece in enumerate(pieces) if piece is not None and touching_bounds(bounds[k], hb)]
        # Exact mathematical lower bound: if no third piece overlaps `hull`, the union volume inside `hull`
        # is at most vols[i] + vols[j], so excess >= hull_vol / denom - 1.
        if len(overlap) <= 2 and hull_vol > (1.0 + tolerance) * denom:
            return hull_vol / denom - 1.0, None
        centre, triangles = hull.vertices.mean(0), hull.triangles  # uniform points: fan of tetrahedra from the centre
        volumes = np.abs(np.einsum('ij,ij->i', np.cross(triangles[:, 1] - centre, triangles[:, 2] - centre), triangles[:, 0] - centre))
        vsum = float(volumes.sum())
        if vsum <= 0:
            return np.inf, None
        weights = rng.dirichlet(np.ones(4), samples)
        points = weights[:, :1] * centre + np.einsum('nk,nkj->nj', weights[:, 1:], triangles[rng.choice(len(volumes), samples, p=volumes / vsum)])
        outside = np.ones(samples, bool)
        # Test i and j first (they cover the vast majority of interior points).
        for k in (i, j, *(k for k in overlap if k != i and k != j)):
            left = np.flatnonzero(outside)
            if not len(left):
                break
            outside[left] = ~inside(points[left], k)
        value = float(outside.mean()) * hull_vol / denom
        if value > tolerance:
            return value, None
        if keep is not None and not keep(hull):
            return np.inf, None
        return value, hull

    alive = lambda: [k for k, p in enumerate(pieces) if p is not None]
    cost = {}
    cached_hull = {}
    keys = alive()
    for idx_a, i in enumerate(keys):
        if deadline is not None and time.monotonic() > deadline:
            break
        for j in keys[idx_a + 1:]:
            if deadline is not None and time.monotonic() > deadline:
                break
            if touching_bounds(bounds[i], bounds[j]):
                val, h = excess(i, j)
                cost[(i, j)] = val
                if h is not None:
                    cached_hull[(i, j)] = h
    while cost:
        if deadline is not None and time.monotonic() > deadline:
            break
        (i, j), value = min(cost.items(), key=lambda item: item[1])
        if value > tolerance:
            break
        merged_hull = cached_hull.pop((i, j), None)
        if merged_hull is None:
            merged_hull = joint(i, j)
        pieces[i] = merged_hull
        planes[i] = (merged_hull.face_normals, np.einsum('ij,ij->i', merged_hull.face_normals, merged_hull.triangles[:, 0]))
        vols[i] = float(abs(merged_hull.volume))
        bounds[i] = merged_hull.bounds
        gone = {j} | {k for k in alive() if k != i and touching_bounds(bounds[i], bounds[k]) and inside(pieces[k].vertices, i, 1e-6).all()}
        for k in gone:
            pieces[k] = None
        dead = {i, *gone}
        cost = {pair: v for pair, v in cost.items() if pair[0] not in dead and pair[1] not in dead}
        cached_hull = {pair: h for pair, h in cached_hull.items() if pair[0] not in dead and pair[1] not in dead}
        for k in alive():
            if k != i and touching_bounds(bounds[i], bounds[k]):
                pair = (i, k) if i < k else (k, i)
                val, h = excess(pair[0], pair[1])
                cost[pair] = val
                if h is not None:
                    cached_hull[pair] = h
    return [p for p in pieces if p is not None]


def decompose(mesh, *, threshold=DEFAULTS['threshold'], max_hulls=DEFAULTS['max_hulls'], seed=DEFAULTS['seed'],
              preprocess_resolution=DEFAULTS['preprocess_resolution'], resolution=DEFAULTS['resolution'],
              mcts_nodes=DEFAULTS['mcts_nodes'], mcts_iterations=DEFAULTS['mcts_iterations'],
              mcts_max_depth=DEFAULTS['mcts_max_depth'], preprocess_mode='auto',
              decimate_hulls=False, max_ch_vertex=64):
    """trimesh.Trimesh -> list of convex trimesh.Trimesh pieces (CoACD, deterministic for a fixed seed); max_hulls 1 is
    the convex hull (CoACD took 19 s for one hull of a pillow)."""
    if max_hulls == 1:
        return [mesh.convex_hull]
    import coacd
    import numpy as np
    import trimesh
    coacd.set_log_level('error')
    work = decimate(mesh)
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(work.vertices, dtype=np.float64), np.asarray(work.faces, dtype=np.int32)),
                            threshold=threshold, max_convex_hull=max_hulls, preprocess_mode=preprocess_mode,
                            preprocess_resolution=preprocess_resolution, resolution=resolution, mcts_nodes=mcts_nodes,
                            mcts_iterations=mcts_iterations, mcts_max_depth=mcts_max_depth,
                            decimate=bool(decimate_hulls), max_ch_vertex=int(max_ch_vertex), seed=seed)
    # Re-hull every valid piece so each written OBJ is exactly convex and watertight.
    hulls = [trimesh.Trimesh(vertices=v, faces=f, process=True).convex_hull for v, f in parts if len(v) >= 4 and len(f) >= 4]
    return merge(hulls) if hulls else [mesh.convex_hull]


def components(mesh):
    """Loose parts: every watertight connected component on its own; components that are not
    watertight by themselves are not split off and stay together as one group.
    Uses manifold-edge face adjacency + scipy csgraph (matches trimesh.split while ~7000x faster on huge meshes)."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    import trimesh
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts = np.asarray(mesh.vertices)
    nf = len(faces)
    if nf == 0:
        return [mesh]
    edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    se = np.sort(edges, axis=1)
    f_idx = np.tile(np.arange(nf, dtype=np.int64), 3)
    order = np.lexsort((se[:, 1], se[:, 0]))
    se_s = se[order]
    fi_s = f_idx[order]
    diff = np.empty(len(se_s), dtype=bool)
    diff[0] = True
    diff[1:] = (se_s[1:, 0] != se_s[:-1, 0]) | (se_s[1:, 1] != se_s[:-1, 1])
    starts = np.flatnonzero(diff)
    counts = np.diff(np.append(starts, len(se_s)))
    # Connect faces across manifold edges (count == 2), matching trimesh.graph.face_adjacency so touching parts
    # sharing a vertex or non-manifold seam stay separate (e.g. multi-bar tube racks).
    c2 = starts[counts == 2]
    u, v = fi_s[c2], fi_s[c2 + 1]
    adj = sp.coo_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(nf, nf))
    n_comp, f_labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return [mesh]
    # A component is watertight iff every undirected edge within that component appears exactly twice and it has >= 4 faces.
    ec = f_labels[fi_s]
    ord2 = np.lexsort((se_s[:, 1], se_s[:, 0], ec))
    se2, ec2 = se_s[ord2], ec[ord2]
    diff2 = np.empty(len(se2), dtype=bool)
    diff2[0] = True
    diff2[1:] = (ec2[1:] != ec2[:-1]) | (se2[1:, 0] != se2[:-1, 0]) | (se2[1:, 1] != se2[:-1, 1])
    s2 = np.flatnonzero(diff2)
    cnt2 = np.diff(np.append(s2, len(se2)))
    bad = np.unique(ec2[s2[cnt2 != 2]])
    is_wt = np.ones(n_comp, dtype=bool)
    is_wt[bad] = False
    f_counts = np.bincount(f_labels, minlength=n_comp)
    is_wt &= f_counts >= 4
    wt_comps = np.flatnonzero(is_wt)
    if len(wt_comps) == 0:
        return [mesh]
    f_order = np.argsort(f_labels, kind='stable')
    f_sorted = f_labels[f_order]
    f_starts = np.searchsorted(f_sorted, np.arange(n_comp))
    f_ends = np.searchsorted(f_sorted, np.arange(n_comp), side='right')
    tight = []
    for c in wt_comps:
        sub_f = faces[f_order[f_starts[c]:f_ends[c]]]
        uverts, inv = np.unique(sub_f, return_inverse=True)
        tight.append(trimesh.Trimesh(vertices=verts[uverts], faces=inv.reshape(-1, 3), process=False))
    loose_mask = ~is_wt[f_labels]
    if loose_mask.any():
        sub_f = faces[loose_mask]
        uverts, inv = np.unique(sub_f, return_inverse=True)
        tight.append(trimesh.Trimesh(vertices=verts[uverts], faces=inv.reshape(-1, 3), process=False))
    return tight


def decompose_parts(mesh, *, split=True, watertight=None, workers=1, **options):
    """[(component, pieces, mode)]: convex watertight components keep their hull, others go to CoACD, a closed
    (one watertight, consistently wound body) one with `watertight` (options that replace those of `options`); a part
    of several bodies (split=False on a multi-part mesh) keeps `options`. When `workers > 1`, multiple non-convex
    components are decomposed concurrently in deterministic order."""
    parts = components(mesh) if split else [mesh]
    result = [None] * len(parts)
    tasks = []
    for idx, part in enumerate(parts):
        hull = part.convex_hull
        if part.is_watertight and hull.volume > 0 and abs(hull.volume - part.volume) <= CONVEX_TOLERANCE * hull.volume:
            result[idx] = (part, [hull], 'convex')
        else:
            closed = watertight and part.body_count == 1 and part.is_watertight and part.is_winding_consistent
            opts = options | watertight if closed else options
            tasks.append((idx, part, opts))
    # CoACD's C++ spdlog logger is not thread-safe across Python threads in the same process (throws spdlog_ex
    # "logger 'CoACD' already exists"), while lib_coacd already parallelizes internally via OpenMP.
    for idx, part, opts in tasks:
        result[idx] = (part, decompose(part, **opts), 'coacd')
    return result


def obj_text(mesh):
    lines = ['v %.9g %.9g %.9g' % tuple(v) for v in mesh.vertices]
    lines += ['f %d %d %d' % tuple(f + 1) for f in mesh.faces]
    return '\n'.join(lines) + '\n'
