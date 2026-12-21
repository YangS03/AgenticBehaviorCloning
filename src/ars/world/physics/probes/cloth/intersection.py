"""Strict cloth triangle intersections with convex collision solids."""
from weakref import WeakKeyDictionary

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

_hulls = WeakKeyDictionary()


def _model_hulls(model):
    import newton
    import trimesh

    planes = []
    flags, kinds = model.shape_flags.numpy(), model.shape_type.numpy()
    scales, local = model.shape_scale.numpy(), model.shape_transform.numpy()
    bodies, worlds = model.shape_body.numpy(), model.shape_world.numpy()
    for s in np.flatnonzero(flags & int(newton.ShapeFlags.COLLIDE_PARTICLES)):
        if kinds[s] == int(newton.GeoType.BOX):
            normals = np.vstack((np.eye(3), -np.eye(3)))
            equations = np.column_stack((normals, -np.tile(scales[s], 2)))
            lo, hi = -scales[s], scales[s]
        elif kinds[s] in (int(newton.GeoType.CONVEX_MESH), int(newton.GeoType.MESH)):
            mesh = model.shape_source[s]
            vertices = np.asarray(mesh.vertices) * scales[s]
            if kinds[s] == int(newton.GeoType.MESH):
                surface = trimesh.Trimesh(vertices, np.asarray(mesh.indices).reshape(-1, 3))
                if not surface.is_volume or not surface.is_convex:
                    continue
            equations = ConvexHull(vertices).equations
            lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        else:
            continue
        planes.append((bodies[s], worlds[s], local[s], (lo + hi) / 2, (hi - lo) / 2, equations))
    return planes


def intersected_triangles(triangles, equations):
    """Return indices of triangles with a point strictly inside every hull plane."""
    distances = triangles @ equations[:, :3].T + equations[:, 3]
    candidates = np.flatnonzero(np.all(distances.min(axis=1) < 0., axis=1))
    hits = []
    for i in candidates:
        if np.any(np.all(distances[i] < 0., axis=1)):
            hits.append(i)
            continue
        polygon = triangles[i]
        for plane in equations[distances[i].max(axis=0) >= 0.]:
            signed = polygon @ plane[:3] + plane[3]
            inside = signed < 0.
            if not inside.any():
                break
            clipped = []
            for j, vertex in enumerate(polygon):
                if inside[j] != inside[j-1]:
                    t = signed[j-1] / (signed[j-1] - signed[j])
                    clipped.append(polygon[j-1] + t * (vertex - polygon[j-1]))
                if inside[j]:
                    clipped.append(vertex)
            polygon = np.asarray(clipped)
        else:
            if np.all(polygon.mean(axis=0) @ equations[:, :3].T + equations[:, 3] < 0.):
                hits.append(i)
    return np.asarray(hits, dtype=np.intp)


def cloth_hull_intersections(execution, points, faces, body_q):
    model = execution.model
    if model not in _hulls:
        _hulls[model] = _model_hulls(model)
    triangles = points[faces]
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    worlds = model.particle_world.numpy()[faces[:, 0]] if model.particle_count else np.zeros(len(faces), dtype=np.int32)
    hit = np.zeros(len(faces), dtype=bool)
    for body, world, local, center, extent, equations in _hulls[model]:
        pos, rot = local[:3], Rotation.from_quat(local[3:])
        if body >= 0:
            parent = Rotation.from_quat(body_q[body, 3:])
            pos = body_q[body, :3] + parent.apply(pos)
            rot = parent * rot
        mid = pos + rot.apply(center)
        half = np.abs(rot.as_matrix()) @ extent
        candidate = (hi > mid - half).all(axis=1) & (lo < mid + half).all(axis=1)
        idx = np.flatnonzero(candidate & ~hit & ((world < 0) | (worlds == world) | (worlds < 0)))
        if len(idx):
            local_triangles = (triangles[idx] - pos) @ rot.as_matrix()
            hit[idx[intersected_triangles(local_triangles, equations)]] = True
    return int(hit.sum())


def finger_hulls(model, suffixes):
    """(body, shape-local transform, shape-local box corners, hull planes) of every particle-colliding hull on the
    bodies whose label ends with one of `suffixes` (the fingers)."""
    if model not in _hulls:
        _hulls[model] = _model_hulls(model)
    hulls = []
    for b, _, local, center, extent, planes in _hulls[model]:
        if b >= 0 and str(model.body_label[b]).endswith(tuple(suffixes)):
            corners = center+extent*np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
            hulls.append((int(b), np.asarray(local), corners, np.asarray(planes)))
    return hulls


def _frame(transform):
    return np.asarray(transform[:3]), Rotation.from_quat(transform[3:7])


def _placed(body_q, hulls):
    placed = {}
    for b, local, corners, planes in hulls:
        p, r = _frame(body_q[b]); lp, lr = _frame(local)
        placed.setdefault(b, []).append((p, r, lp, lr, corners, planes))
    return placed


def _inside(x, shapes, probe):
    """Which points have every probe offset inside the union of the hulls."""
    inside = np.zeros((len(x), len(probe)), bool)
    for p, r, lp, lr, corners, planes in shapes:
        local = lr.inv().apply(r.inv().apply((x[:, None]+probe).reshape(-1, 3)-p)-lp)
        inside |= (np.max(local@planes[:, :3].T+planes[:, 3], axis=1) < 0.).reshape(inside.shape)
    return inside.all(axis=1)


def vertices_inside(points, body_q, hulls):
    """Cloth particles strictly inside a finger hull."""
    shapes = [s for v in _placed(body_q, hulls).values() for s in v]
    return int(_inside(points, shapes, np.zeros((1, 3))).sum()) if shapes else 0


def inside_depth(points, body_q, hulls):
    """Deepest cloth particle inside a finger hull: distance to the nearest hull face in metres, 0 when none is
    inside."""
    depth = 0.
    for p, r, lp, lr, corners, planes in (s for v in _placed(body_q, hulls).values() for s in v):
        local = lr.inv().apply(r.inv().apply(points - p) - lp)
        depth = max(depth, float(-np.max(local @ planes[:, :3].T + planes[:, 3], axis=1).min()))
    return depth


def pass_through(points, edges, body_q, hulls, depth):
    """Cloth edges that pass through a finger: the edge crosses the mid-plane of one of the finger's hulls (normal
    toward the other finger) at a point at least `depth` inside the finger in every axis direction, and one of its
    particles has come out behind the finger (finger material between it and the other finger). Cloth pressed into a
    finger's surface, wrapped around its tip or side, or an edge chord cutting across a ridge of the pad does not count
    (penetration below the visibility threshold is acceptable)."""
    placed = _placed(body_q, hulls)
    centre = {b: np.mean([p+r.apply(lp+lr.apply(c.mean(0))) for p, r, lp, lr, c, _ in v], axis=0) for b, v in placed.items()}
    probe = depth*np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])
    a, c, count = edges[:, 0], edges[:, 1], 0
    for b, shapes in placed.items():
        world = np.concatenate([p+r.apply(lp+lr.apply(cc)) for p, r, lp, lr, cc, _ in shapes])
        length = np.linalg.svd(world-world.mean(0))[2][0]  # the finger's long axis
        toward = sum(centre[o] for o in centre if o != b)-centre[b]
        u = toward-(toward@length)*length; u /= np.linalg.norm(u)  # closing direction, toward the other finger
        crossings, crossed = [], []
        for p, r, lp, lr, corners, planes in shapes:
            local = lr.inv().apply(r.inv().apply(points-p)-lp)  # cloth in the hull frame
            side = (local-corners.mean(0))@lr.inv().apply(r.inv().apply(u))
            k = np.flatnonzero(side[a]*side[c] < 0)
            w = side[a[k]]/(side[a[k]]-side[c[k]])
            crossings.append(points[a[k]]+w[:, None]*(points[c[k]]-points[a[k]])); crossed.append(k)
        x, k = np.concatenate(crossings), np.concatenate(crossed)
        k = np.unique(k[_inside(x, shapes, probe)]) if len(x) else k
        if not len(k):
            continue
        span = max(float(np.ptp(world@u)), depth)
        ahead = np.arange(depth/2, span, depth/2)  # samples from each particle toward the other finger
        ends = np.concatenate([points[a[k]], points[c[k]]])
        behind = _inside((ends[:, None]+ahead[:, None]*u).reshape(-1, 3), shapes, np.zeros((1, 3))).reshape(len(ends), -1).any(axis=1)
        count += int((behind[:len(k)] | behind[len(k):]).sum())
    return count
