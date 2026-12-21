"""MuJoCo geom surfaces and the COL-02 sampled surface deviation; penetrating contacts and what holds each part (the
PHY-01 and PHY-11 measures, shared by the recon model checks and the delegated-line physics preview)."""


def is_collision(m, g):
    return bool(m.geom_contype[g] or m.geom_conaffinity[g])


def is_visual(m, g):
    return int(m.geom_group[g]) != 3


def pad_geoms(root, model, pads):
    """Declared backing geoms and the names of their separately modeled outer layers."""
    counts = {}
    for region in pads['regions']:
        selected = {geom for path in region['geoms'] for geom in root.iterfind(path)}
        for body in root.iter('body'):
            for offset, geom in enumerate(body.findall('geom')):
                if geom not in selected:
                    continue
                gid = int(model.body(body.get('name')).geomadr[0]) + offset
                if not is_collision(model, gid):
                    continue
                name = None
                if 'surface' in region:
                    index = counts.get(body, 0)
                    counts[body] = index + 1
                    name = f"{body.get('name')}/contact_pad_{index}"
                yield body, geom, gid, region, name


def pad_shape(body, surface):
    if isinstance(surface, str):
        geom = body.find(surface)
        attributes = ('mesh', 'pos', 'quat', 'euler', 'axisangle', 'xyaxes', 'zaxis', 'material')
        return {'type': 'mesh', **{k: geom.attrib[k] for k in attributes if k in geom.attrib}}
    return surface.copy()


def geom_local_mesh(m, g):
    """Vertices and faces of a geom in its own frame (primitives tessellated, meshes as authored)."""
    import numpy as np
    import trimesh
    from mujoco import mjtGeom as G
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_BOX:
        mesh = trimesh.creation.box(extents=2 * s)
    elif t == G.mjGEOM_SPHERE:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=s[0])
    elif t == G.mjGEOM_CYLINDER:
        mesh = trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=24)
    elif t == G.mjGEOM_CAPSULE:
        mesh = trimesh.creation.capsule(radius=s[0], height=2 * s[1], count=[24, 12])
    elif t == G.mjGEOM_ELLIPSOID:
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.apply_scale(s)
    elif t == G.mjGEOM_MESH:
        mid = m.geom_dataid[g]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        mesh = trimesh.Trimesh(m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy(), process=False)
    else:
        return None
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def geom_world_mesh(m, d, g):
    local = geom_local_mesh(m, g)
    if local is None:
        return None
    v, f = local
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g], f


def sample_geoms(m, d, geoms, spacing, seed=0):
    """Even-ish surface samples (points, normals, geom ids) over the given geoms in world frame."""
    import numpy as np
    import trimesh
    import re
    from zlib import crc32
    from mujoco import mjtGeom
    pts, nrm, ids = [], [], []
    for g in geoms:
        wm = geom_world_mesh(m, d, g)
        if wm is None:
            continue
        mesh = trimesh.Trimesh(*wm, process=False)
        count = max(8, int(np.ceil(mesh.area / spacing ** 2)))
        key = m.geom(g).name
        # Prepared material names contain the transient compiled geom index.
        if not key or re.search(r'ars_material_geom_[0-9]+$', key):
            mid = int(m.geom_dataid[g])
            shape = m.mesh(mid).name if m.geom_type[g] == mjtGeom.mjGEOM_MESH else str(m.geom_type[g])
            key = f'{m.body(m.geom_bodyid[g]).name}/{shape}'
        p, face = trimesh.sample.sample_surface(mesh, count, seed=seed + crc32(key.encode()))
        pts.append(p)
        nrm.append(mesh.face_normals[face])
        ids.append(np.full(len(p), g))
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(pts), np.concatenate(nrm), np.concatenate(ids)


def hull_equations(m, g):
    """Convex hull half-space equations for a mesh geom in its local frame."""
    from scipy.spatial import ConvexHull
    v, _ = geom_local_mesh(m, g)
    return ConvexHull(v).equations


def inside_geom(m, d, g, pts, *, hull_eq=None):
    """Boolean mask: points inside a collision geom (meshes as convex hulls, as MuJoCo collides them)."""
    import numpy as np
    local = (pts - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
    from mujoco import mjtGeom as G
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_BOX:
        return np.all(np.abs(local) <= s, axis=1)
    if t == G.mjGEOM_SPHERE:
        return np.linalg.norm(local, axis=1) <= s[0]
    if t == G.mjGEOM_CYLINDER:
        return (np.linalg.norm(local[:, :2], axis=1) <= s[0]) & (np.abs(local[:, 2]) <= s[1])
    if t == G.mjGEOM_CAPSULE:
        z = np.clip(local[:, 2], -s[1], s[1])
        return np.linalg.norm(local - np.stack([0 * z, 0 * z, z], 1), axis=1) <= s[0]
    if t == G.mjGEOM_ELLIPSOID:
        return np.sum((local / s) ** 2, axis=1) <= 1
    if t == G.mjGEOM_MESH:
        eq = hull_equations(m, g) if hull_eq is None else hull_eq
        return np.all(local @ eq[:, :3].T + eq[:, 3] <= 1e-9, axis=1)
    return np.zeros(len(pts), bool)


def exposed_samples(m, d, geoms, colliders, probe, *, hulls=None, with_owners=False):
    import numpy as np
    from mujoco import mjtGeom as G
    points, normals, owners = sample_geoms(m, d, sorted(geoms), 0.002)
    outside = points + probe * normals
    keep = np.ones(len(points), dtype=bool)
    cache = {} if hulls is None else hulls
    for g in colliders:
        # Bound the half-space tests before evaluating another convex hull.
        candidates = np.flatnonzero(keep & (owners != g) &
                                    (np.max(np.abs(outside - d.geom_xpos[g]), axis=1) <= m.geom_rbound[g]))
        if not len(candidates):
            continue
        hull_eq = None
        if int(m.geom_type[g]) == G.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            hull_eq = cache.get(mid)
            if hull_eq is None:
                hull_eq = cache[mid] = hull_equations(m, g)
        for start in range(0, len(candidates), 1024):
            batch = candidates[start:start + 1024]
            keep[batch] = ~inside_geom(m, d, g, outside[batch], hull_eq=hull_eq)
    return (points[keep], owners[keep]) if with_owners else points[keep]


def surface_deviation(pv, pc, *, reverse=None, with_sample=False):
    """Exact two-way maximum, refining only points whose neighbour upper bound can exceed it."""
    import numpy as np
    from scipy.spatial import cKDTree
    deviation = 0.0
    witness = None
    for side, (source, target) in enumerate(((pv, pc), (pc, pv) if reverse is None else reverse)):
        if not len(source):
            continue
        tree = cKDTree(target)
        # Seed a lower bound; every other sample is bounded or queried below.
        def update(indices):
            nonlocal deviation, witness
            distances = tree.query(source[indices])[0]
            i = int(np.argmax(distances))
            if witness is None or distances[i] > deviation:
                deviation, witness = float(distances[i]), (side, int(indices[i]))

        update(np.arange(0, len(source), max(1, len(source) // 256)))
        # Distances to a subset of actual target samples bound full-set nearest distances above.
        bounds = cKDTree(target[::max(1, len(target) // 8192)])
        upper = bounds.query(source)[0]
        if upper.max() <= deviation:
            continue
        update([int(np.argmax(upper))])
        candidates = np.flatnonzero(upper > deviation)
        candidates = candidates[np.argsort(upper[candidates])[::-1]]
        for start in range(0, len(candidates), 256):
            batch = candidates[start:start + 256]
            batch = batch[upper[batch] > deviation]
            if not len(batch):
                break
            update(batch)
    return (deviation, witness) if with_sample else deviation


def material_records(spec):
    """Effective MJCF material fields (MjSpec, defaults applied) as JSON values."""
    import numpy as np
    fields = ("name", "rgba", "specular", "shininess", "reflectance", "emission", "metallic", "roughness",
              "texrepeat", "texuniform", "textures")
    return [{key: np.asarray(getattr(mat, key)).tolist() for key in fields} for mat in spec.materials]


def penetrations(m, d):
    """Contacts with dist < 0 as (geom1, geom2, depth)."""
    return [(int(c.geom1), int(c.geom2), float(-c.dist)) for c in d.contact[:d.ncon] if c.dist < 0]


FREE_JOINT = 0  # MuJoCo mjJNT_FREE


def _rigid(m, body, members):
    """Bodies welded to `body` (no joint between them) inside one object."""
    while m.body_jntnum[body] == 0 and int(m.body_parentid[body]) in members:
        body = int(m.body_parentid[body])
    group, frontier = {body}, [body]
    while frontier:
        b = frontier.pop()
        for c in members:
            if c not in group and m.body_parentid[c] == b and m.body_jntnum[c] == 0:
                group.add(c)
                frontier.append(c)
    return group


SHOWN_GEOM_GROUPS = (0, 1, 2)  # what the final view draws, like MuJoCo's viewer (world/physics/core/render_export.py)


def _shown(m, bodies):
    """Geoms of the bodies the final view draws (group 0-2, alpha > 0), or all their geoms when it draws none."""
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies]
    return [g for g in geoms if m.geom_group[g] in SHOWN_GEOM_GROUPS and m.geom_rgba[g][3] > 0] or geoms


def _gap(m, d, parts, holders, cap):
    """Smallest signed distance between two geom sets (<= 0 touches or overlaps), capped at cap, and its geom pair."""
    import mujoco
    import numpy as np
    best, pair, fromto, unbounded = cap, None, np.zeros(6), (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_HFIELD))
    for a in parts:
        for b in holders:
            if (m.geom_type[a] not in unbounded and m.geom_type[b] not in unbounded and
                    np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b]) - m.geom_rbound[a] - m.geom_rbound[b] > best):
                continue
            dist = mujoco.mj_geomDistance(m, d, a, b, best, fromto)
            if dist < best:
                best, pair = float(dist), (a, b)
    return best, pair


def _attached(m, root, members):
    """Bodies of one object joined to `root` without a free joint (MuJoCo numbers parents before children)."""
    out = {root}
    for b in sorted(members):
        if b != root and int(m.body_parentid[b]) in out and not (m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == FREE_JOINT):
            out.add(b)
    return out


def floating_parts(m, d, objects, skip=(), cap=0.1):
    """Every part and what holds it, at the current state, as rows {part, held_by, gap_m, geoms}: each jointed body
    (hinge, slide, ball) with the bodies welded to it vs its parent's welded bodies; each object's root, with the parts
    jointed to it (an object may rest on a jointed part, e.g. a puzzle cube's core on its pieces), vs the ground, every
    other object and any robot. objects maps an object name to its body ids; objects in `skip` have no root row."""
    rows = []
    for name, bodies in objects.items():
        members = set(bodies)
        label = lambda b: f"{name}/{m.body(b).name.removeprefix(name + '/')}"
        for b in sorted(members):
            free = m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == FREE_JOINT
            if int(m.body_parentid[b]) in members:
                if m.body_jntnum[b] == 0 or free:
                    continue
                parts, holders = _shown(m, _rigid(m, b, members)), _shown(m, _rigid(m, int(m.body_parentid[b]), members))
                held_by = label(int(m.body_parentid[b]))
            elif name in skip:
                continue
            else:
                parts = _shown(m, _attached(m, b, members))
                holders = _shown(m, set(range(m.nbody)) - members)
                held_by = "ground or another object"
            if not parts or not holders:
                continue
            gap, pair = _gap(m, d, parts, holders, cap)
            rows.append({"part": label(b), "held_by": held_by, "gap_m": round(gap, 4),
                         "geoms": [m.geom(g).name for g in pair] if pair else None})
    return rows
