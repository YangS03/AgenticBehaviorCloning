"""Cloth-face separation at a moving rigid boundary."""
from itertools import product

import numpy as np
import warp as wp
from newton import GeoType, ShapeFlags
wp.set_module_options({'max_unroll': 0, 'enable_backward': False})

@wp.func
def _test_axis(axis: wp.vec3, a: wp.mat33, b: wp.mat33, h: wp.mat33, gap: float, retained: float, best: wp.vec4):
    # Each candidate plane must separate the starting triangles in the rigid shape frame.
    size = wp.length(axis)
    if size > 1e-12:
        n = axis / size
        for sign in range(2):
            support = wp.max(0.0, wp.max(wp.dot(n, h[1]), wp.dot(n, h[2])))
            g0 = wp.min(wp.dot(n, a[0]), wp.min(wp.dot(n, a[1]), wp.dot(n, a[2]))) - support
            if g0 >= -2e-08:
                g1 = wp.min(wp.dot(n, b[0]), wp.min(wp.dot(n, b[1]), wp.dot(n, b[2]))) - support
                g1 -= wp.min(gap, retained * wp.max(g0, 0.0))
                if g1 > best[3]:
                    best = wp.vec4(n[0], n[1], n[2], g1)
            n = -n
    return best

@wp.func
def _apart(axis: wp.vec3, a: wp.mat33, b: wp.mat33, h: wp.mat33, gap: float):
    # The planes normal to axis put every start and end face point more than gap (the contact clearance) from the
    # rigid triangle, on one side.
    size = wp.length(axis)
    if size <= 1e-12:
        return False
    n = axis / size
    lo = wp.dot(n, a[0])
    hi = lo
    hl = wp.dot(n, h[0])
    hh = hl
    for i in range(3):
        lo = wp.min(lo, wp.min(wp.dot(n, a[i]), wp.dot(n, b[i])))
        hi = wp.max(hi, wp.max(wp.dot(n, a[i]), wp.dot(n, b[i])))
        hl = wp.min(hl, wp.dot(n, h[i]))
        hh = wp.max(hh, wp.dot(n, h[i]))
    return hi < hl - gap or lo > hh + gap

@wp.func
def _corner(a: wp.mat33, b: wp.mat33, k: int):
    if k < 3:
        return a[k]
    return b[k - 3]

@wp.func
def _swept_apart(a: wp.mat33, b: wp.mat33, h: wp.mat33, gap: float):
    # The face moving from a to b (rigid shape frame) stays inside the hull of its six start and end corners. When that
    # hull is separated from the rigid triangle (separating axes: the triangle normal, the hull face normals and the
    # hull x triangle edge directions) the face never reaches it, however far the shape moved (a parked or teleported
    # body), so no crossing may be inferred from the start plane alone.
    apart = _apart(wp.cross(h[1], h[2]), a, b, h, gap)
    for k in range(6):
        for l in range(k + 1, 6):
            d = _corner(a, b, l) - _corner(a, b, k)
            for j in range(3):
                if not apart:
                    apart = _apart(wp.cross(h[(j + 1) % 3] - h[j], d), a, b, h, gap)
            for m in range(l + 1, 6):
                if not apart:
                    apart = _apart(wp.cross(d, _corner(a, b, m) - _corner(a, b, k)), a, b, h, gap)
    return apart

@wp.func
def _separating_plane(a: wp.mat33, b: wp.mat33, h: wp.mat33, gap: float, retained: float):
    hn = wp.cross(h[1], h[2])
    best = _test_axis(hn, a, b, h, gap, retained, wp.vec4(0.0, 0.0, 0.0, -1.e12))
    for t in range(2):
        tri = a
        if t == 1:
            tri = b
        normal = wp.cross(tri[1] - tri[0], tri[2] - tri[0])
        best = _test_axis(normal, a, b, h, gap, retained, best)
        for i in range(3):
            if best[3] >= 0.0:
                break
            edge = tri[(i + 1) % 3] - tri[i]
            best = _test_axis(wp.cross(normal, edge), a, b, h, gap, retained, best)
            for j in range(3):
                other = h[(j + 1) % 3] - h[j]
                best = _test_axis(wp.cross(edge, other), a, b, h, gap, retained, best)
                best = _test_axis(wp.cross(hn, other), a, b, h, gap, retained, best)
    return best

@wp.kernel
def _surface_contacts(
    faces: wp.array2d[int], old: wp.array[wp.vec3], proposed: wp.array[wp.vec3],
    q0: wp.array[wp.transform], q1: wp.array[wp.transform], shape_ids: wp.array[int],
    bodies: wp.array[int], local: wp.array[wp.transform], scales: wp.array[wp.vec3],
    meshes: wp.array[wp.uint64], lower: wp.array[wp.vec3], upper: wp.array[wp.vec3],
    world: wp.array[int], particle_world: wp.array[int],
    radii: wp.array[float], margins: wp.array[float], retained: float,
    delta: wp.array[wp.vec3], counts: wp.array[int], which: int, peak: wp.array[float],
):
    f, j = wp.tid()
    s = shape_ids[j]
    if which >= 0 and which != s:
        return
    if world[s] >= 0 and particle_world[faces[f, 0]] >= 0 and (world[s] != particle_world[faces[f, 0]]):
        return
    body = bodies[s]
    start = local[s]
    end = start
    if body >= 0:
        start = wp.transform_multiply(q0[body], start)
        end = wp.transform_multiply(q1[body], end)
    start = wp.transform_inverse(start)
    inv = wp.transform_inverse(end)
    a = wp.mat33()
    b = wp.mat33()
    lo = wp.vec3(1.e12)
    hi = -lo
    for i in range(3):
        v = faces[f, i]
        a[i] = wp.transform_point(start, old[v])
        b[i] = wp.transform_point(inv, proposed[v])
        lo = wp.min(lo, wp.min(a[i], b[i]))
        hi = wp.max(hi, wp.max(a[i], b[i]))
    gap = margins[s] + wp.min(radii[faces[f,0]], wp.min(radii[faces[f,1]], radii[faces[f,2]]))
    lo -= wp.vec3(gap)
    hi += wp.vec3(gap)
    for k in range(3):
        if lo[k] > upper[j][k] or hi[k] < lower[j][k]:
            return
    scale = scales[s]
    mesh = wp.mesh_get(meshes[j])
    lower_query = wp.cw_div(lo, scale)
    upper_query = wp.cw_div(hi, scale)
    query = wp.mesh_query_aabb(meshes[j], wp.min(lower_query, upper_query), wp.max(lower_query, upper_query))
    for idx in query:
        h = wp.mat33()
        aa = wp.mat33()
        bb = wp.mat33()
        origin = wp.cw_mul(mesh.points[mesh.indices[3 * idx]], scale)
        for i in range(3):
            h[i] = wp.cw_mul(mesh.points[mesh.indices[3 * idx + i]], scale) - origin
            aa[i] = a[i] - origin
            bb[i] = b[i] - origin
        if _swept_apart(aa, bb, h, gap):
            continue
        sep = _separating_plane(aa, bb, h, gap, retained)
        if sep[3] >= 0.0 or sep[3] < -1.e10:
            continue
        n = wp.vec3(sep[0], sep[1], sep[2])
        support = wp.max(0.0, wp.max(wp.dot(n, h[1]), wp.dot(n, h[2])))
        initial = wp.min(wp.dot(n, aa[0]), wp.min(wp.dot(n, aa[1]), wp.dot(n, aa[2]))) - support
        support += wp.min(gap, retained * wp.max(initial, 0.0))
        direction = wp.transform_vector(end, n)
        wp.atomic_max(peak, s, -sep[3])
        if which < 0:
            continue
        for i in range(3):
            depth = support - wp.dot(n, bb[i])
            if depth > 0.0:
                v = faces[f, i]
                wp.atomic_add(delta, v, (depth + 2e-06) * direction)
                wp.atomic_add(counts, v, 1)

@wp.kernel
def _apply_correction(
    delta: wp.array[wp.vec3], counts: wp.array[int], inverse_mass: wp.array[float], x: wp.array[wp.vec3],
):
    i = wp.tid()
    if counts[i] > 0 and inverse_mass[i] > 0.0:
        x[i] += delta[i] / float(counts[i])

class RigidSurfaceContacts:
    """Rigid geometry and per-iteration scratch. No state carries between substeps."""

    def __init__(self, model):
        self.model = model
        ids = []
        ptr = []
        low = []
        high = []
        flags = model.shape_flags.numpy()
        types = model.shape_type.numpy()
        scales = model.shape_scale.numpy()
        cube = np.array(list(product((-1.0, 1.0), repeat=3)), dtype=np.float32)
        triangles = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], dtype=np.int32)
        box = wp.Mesh(wp.array(cube, dtype=wp.vec3, device=model.device), wp.array(triangles.ravel(), device=model.device))
        self.box_mesh = box
        native = model.shape_source_ptr.numpy()
        for s in np.flatnonzero(flags & int(ShapeFlags.COLLIDE_PARTICLES)):
            if types[s] == int(GeoType.BOX):
                mesh = box.id
                verts = cube
            elif types[s] in (int(GeoType.MESH), int(GeoType.CONVEX_MESH)):
                mesh = native[s]
                verts = np.asarray(model.shape_source[s].vertices)
            else:
                continue
            v = verts * scales[s]
            ids.append(s)
            ptr.append(mesh)
            low.append(v.min(axis=0))
            high.append(v.max(axis=0))
        self.ids = wp.array(ids, dtype=wp.int32, device=model.device)
        self.ptr = wp.array(ptr, dtype=wp.uint64, device=model.device)
        self.lo = wp.array(low, dtype=wp.vec3, device=model.device)
        self.hi = wp.array(high, dtype=wp.vec3, device=model.device)
        self.peak = wp.zeros(model.shape_count, device=model.device)
        self.faces = model.tri_indices.numpy()
        self.delta = wp.zeros(model.particle_count, dtype=wp.vec3, device=model.device)
        self.counts = wp.zeros(model.particle_count, dtype=int, device=model.device)
        self.trial = wp.empty_like(self.delta)
        self.before = wp.empty_like(self.delta)

    def _truncate(self, soft, start, trial, free):
        """Apply fold truncation in the frame of the surface correction to its reachable contact islands."""
        sc = soft._self_contact
        if sc is None or sc.truncation is None:
            return
        target = trial.numpy().copy()
        sc.truncate(self.before, trial)
        world = trial.numpy().copy()
        if np.array_equal(target, world) or not np.all(free):
            return
        motion = target - start
        drift = motion[np.argmax(np.einsum('ij,ij->i', motion, motion))]
        trial.assign(target - drift)
        sc.truncate(self.before, trial)
        # Apply the accepted relative displacement back in world coordinates.
        carried = target + (sc.motion_scale.numpy()[:, None] - 1.0) * (motion - drift)
        changed = np.flatnonzero(np.any(carried != world, axis=1))
        if not np.any(motion[changed]):
            trial.assign(world)
            return
        # Features from distinct islands cannot meet over either proposed displacement.
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tri = start[self.faces]
        diam = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max()
        reach = max(np.linalg.norm(carried - start, axis=1).max(), np.linalg.norm(world - start, axis=1).max())
        a, b = cKDTree(start[changed]).query_pairs(2.0 * (diam + reach), output_type='ndarray').T
        graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(changed),) * 2)
        _, labels = connected_components(graph, directed=False)
        use = changed[np.isin(labels, labels[np.any(motion[changed] != 0, axis=1)])]
        world[use] = carried[use]
        trial.assign(world)

    def correct(self, soft, old, new, dt):
        """Project the proposed cloth against relative rigid motion and return the opposite loads."""
        m = self.model
        if not len(self.ids):
            return None
        relaxation = soft._self_contact.truncation if soft._self_contact is not None else None
        args = [m.tri_indices, old.particle_q, new.particle_q, old.body_q, new.body_q, self.ids,
                m.shape_body, m.shape_transform, m.shape_scale, self.ptr, self.lo, self.hi,
                m.shape_world, m.particle_world, m.particle_radius, m.shape_margin,
                1.0 - relaxation if relaxation is not None else 0.15, self.delta, self.counts]
        shape_rows = []
        anchors = []
        loads = []
        original = None
        for _ in range(24):
            self.peak.zero_()
            wp.launch(_surface_contacts, (m.tri_count, len(self.ids)), [*args, -1, self.peak], device=m.device)
            peaks = self.peak.numpy()
            if not np.any(peaks):
                break
            # Resolve one shape at a time so every corrective impulse has a rigid owner.
            s = int(peaks.argmax())
            self.delta.zero_()
            self.counts.zero_()
            wp.launch(_surface_contacts, (m.tri_count, len(self.ids)), [*args, s, self.peak], device=m.device)
            wp.copy(self.before, new.particle_q)
            wp.copy(self.trial, new.particle_q)
            start = self.before.numpy()
            if original is None:
                original = start.copy()
                mass = m.particle_mass.numpy()
                free = m.particle_inv_mass.numpy() > 0.0
                if soft._held_particle_d is not None:
                    free &= soft._held_particle_d.numpy() == 0
            wp.launch(_apply_correction, m.particle_count, [self.delta, self.counts, m.particle_inv_mass, self.trial], device=m.device)
            if not np.all(free):
                target = self.trial.numpy()
                target[~free] = start[~free]
                self.trial.assign(target)
            self._truncate(soft, start, self.trial, free)
            end = self.trial.numpy()
            moved = np.any(end != start, axis=1)
            if not moved.any():
                break
            wp.copy(new.particle_q, self.trial)
            shape_rows.append(np.full(moved.sum(), s, dtype=np.int32))
            anchors.append(end[moved])
            loads.append(-mass[moved, None] * (end[moved] - start[moved]) / (dt * dt))
        if not loads:
            return None
        new.particle_qd.assign(new.particle_qd.numpy() + (new.particle_q.numpy() - original) / dt)
        return np.concatenate(shape_rows), np.concatenate(anchors), np.concatenate(loads)
