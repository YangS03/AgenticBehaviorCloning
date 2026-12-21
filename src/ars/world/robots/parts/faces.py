"""Mating faces read from the compiled model: flange and base frame resolution and the face sanity check.

A port frame is where two parts touch. A flange port (`provides mech.flange`) resolves, in this order:
(a) an explicit port `site`;
(b) the pack's own flange-face site (FLANGE_FACE_SITES) on the port body or below it, level `model`, when no geometry
    of its body reaches past it (a site the geometry contradicts is not the face);
(c) a body frame with an explicit offset that the port provenance cites (CITED levels);
(d) derived: the outermost face of the port body's geometry along its last joint axis, centred on that axis.
A body origin alone is never taken as a flange (it usually sits on the last joint axis inside the wrist).
An arm base port (`accepts mech.base_pattern`) without an explicit cited frame is derived: the bottom face of the
base body's geometry along the first joint axis, centred on that axis. `face_overreach` measures how far the face
body's geometry reaches past the mating plane within a radius; more than FACE_TOL_M means the frame is wrong.
`seat_interference` checks a mounted tool against the link it is bolted to: how deep the tool sinks into the link.
A face is a surface a tool can sit on: the derived flange face and both checks trace the shape with rays on a
SEAT_CELL_M grid and drop features narrower than a locating pin (PIN_M: pins, spigot rims, centring rings that enter
the mating part's recess). Geometry is the body's visual geoms (the part's shape) when it has any, else all its geoms
(collision primitives over-approximate the shape). A frame-only face body (a URDF tool0 or mount link, a model root
above the part's first link) is measured on the bodies rigidly welded to it (`face_bodies`); the frame stays its own."""
from copy import deepcopy
import itertools
import numpy as np
from scipy.spatial.transform import Rotation

FLANGE_FACE_SITES = ('attachment_site',)  # flange-face site convention of mujoco_menagerie arm models
CITED = ('measured', 'datasheet', 'designed')
FACE_TOL_M = 1e-3                         # geometry allowed past a mating plane (mesh tessellation)
CONTACT_SLAB_M = 0.002
PIN_M = 0.006                             # ISO 9409-1 locating pin d5 (content/robots/standards.json)
SEAT_CELL_M = 0.001
_DIRS = np.array([d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)], dtype=float)
_DIRS /= np.linalg.norm(_DIRS, axis=1)[:, None]
_RIM = np.array([[np.cos(a), np.sin(a), 0.] for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])


def kinematics(mj_model):
    import mujoco
    data = mujoco.MjData(mj_model)
    mujoco.mj_kinematics(mj_model, data)
    mujoco.mj_comPos(mj_model, data)
    return data


def shape_geoms(mj_model, body):
    geoms = np.flatnonzero(mj_model.geom_bodyid == body)
    visual = [int(g) for g in geoms if not mj_model.geom_contype[g] and not mj_model.geom_conaffinity[g]]
    return visual or [int(g) for g in geoms]


def face_bodies(mj_model, body):
    """The bodies whose geometry is the face of `body`: the body itself when it has geometry, else the bodies welded
    rigidly to it that have some (a frame-only body takes the shape of the link it is fixed to)."""
    if len(shape_geoms(mj_model, body)):
        return [body]
    weld = mj_model.body_weldid[body]
    return [b for b in range(1, mj_model.nbody) if mj_model.body_weldid[b] == weld and len(shape_geoms(mj_model, b))]


def face_points(mj_model, data, body):
    """`geom_points` of the `face_bodies` of `body`."""
    points = [geom_points(mj_model, data, b) for b in face_bodies(mj_model, body)]
    return np.vstack(points) if points else np.zeros((0, 3))


def geom_points(mj_model, data, body):
    """World points (at qpos0) on the surfaces of the body's shape geoms: mesh vertices, box corners, sampled primitives."""
    import mujoco
    T = mujoco.mjtGeom
    points = []
    for g in shape_geoms(mj_model, body):
        kind, size = int(mj_model.geom_type[g]), mj_model.geom_size[g]
        if kind == int(T.mjGEOM_MESH):
            mesh = mj_model.geom_dataid[g]
            local = mj_model.mesh_vert[mj_model.mesh_vertadr[mesh]:mj_model.mesh_vertadr[mesh] + mj_model.mesh_vertnum[mesh]]
        elif kind == int(T.mjGEOM_BOX):
            local = np.array(list(itertools.product(*[(-h, h) for h in size[:3]])))
        elif kind in (int(T.mjGEOM_SPHERE), int(T.mjGEOM_ELLIPSOID)):
            local = _DIRS * (size[0] if kind == int(T.mjGEOM_SPHERE) else size[:3])
        elif kind == int(T.mjGEOM_CYLINDER):
            local = np.vstack([_RIM * size[0] + [0, 0, h] for h in (-size[1], size[1])])
        elif kind == int(T.mjGEOM_CAPSULE):
            local = np.vstack([_DIRS * size[0] + [0, 0, h] for h in (-size[1], size[1])])
        else:
            continue
        points.append(data.geom_xpos[g] + np.asarray(local, dtype=float) @ data.geom_xmat[g].reshape(3, 3).T)
    return np.vstack(points) if points else np.zeros((0, 3))


def _basis(z, hint):
    z = z / np.linalg.norm(z)
    x = hint - hint.dot(z) * z
    if np.linalg.norm(x) < 1e-6:
        x = np.eye(3)[int(np.argmin(np.abs(z)))]
        x = x - x.dot(z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _in_body(mj_model, data, body, position, rotation):
    R = data.xmat[body].reshape(3, 3)
    return {'body': mj_model.body(body).name, 'position': [float(v) for v in R.T @ (position - data.xpos[body])],
            'quaternion': [float(v) for v in Rotation.from_matrix(R.T @ rotation).as_quat()]}


def _scalar_joints(mj_model):
    import mujoco
    kinds = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
    return [j for j in range(mj_model.njnt) if int(mj_model.jnt_type[j]) in kinds]


def _rays(mj_model, data, geoms, position, rotation, cells, z, sign):
    """Frame-Z height of the first surface of `geoms` met by a ray from (u, v, z) along sign * Z for each frame-XY
    cell (u, v); nan where the ray misses."""
    import mujoco
    mesh, direction = int(mujoco.mjtGeom.mjGEOM_MESH), sign * rotation[:, 2]
    hit = np.full(len(cells), np.inf)
    for i, (u, v) in enumerate(cells):
        start = position + rotation @ np.array([u, v, z])
        for g in geoms:
            t = (mujoco.mj_rayMesh(mj_model, data, g, start, direction) if int(mj_model.geom_type[g]) == mesh else
                 mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], mj_model.geom_size[g], start, direction,
                                    int(mj_model.geom_type[g])))
            if 0 <= t < hit[i]:
                hit[i] = t
    return np.where(np.isfinite(hit), z + sign * hit, np.nan)


def _grid(lo, hi):
    x, y = np.meshgrid(*(np.arange(lo[i], hi[i] + SEAT_CELL_M, SEAT_CELL_M) for i in range(2)), indexing='ij')
    return np.column_stack([x.ravel(), y.ravel()]), x.shape


def _pin_disk():
    k = int(round(PIN_M / 2 / SEAT_CELL_M))
    return np.add.outer(np.arange(-k, k + 1) ** 2, np.arange(-k, k + 1) ** 2) <= k * k


def _outer(mj_model, data, body, position, rotation, radius=np.inf):
    """Frame-Z height of the body's surface facing +Z that a part can sit on, within `radius` of the frame axis: the
    highest cell of the surface height map after a grey opening by a PIN_M disk. None without geometry there."""
    from scipy import ndimage
    local = (face_points(mj_model, data, body) - position) @ rotation
    if not len(local):
        return None
    lo, hi = np.maximum(local[:, :2].min(axis=0), -radius), np.minimum(local[:, :2].max(axis=0), radius)
    if np.any(hi < lo):
        return None
    cells, shape = _grid(lo, hi)
    geoms = [g for b in face_bodies(mj_model, body) for g in shape_geoms(mj_model, b)]
    height = _rays(mj_model, data, geoms, position, rotation, cells, local[:, 2].max() + 0.01, -1.)
    height[np.linalg.norm(cells, axis=1) > radius] = np.nan
    if np.isnan(height).all():
        return None
    low = float(np.nanmin(height)) - 1.
    opened = ndimage.grey_opening(np.nan_to_num(height, nan=low).reshape(shape), footprint=_pin_disk(), mode='constant', cval=low)
    return float(opened.max())


def derive_flange(mj_model, body_name, radius=None):
    """The outermost seating face (see `_outer`) of the body's geometry along the last joint axis that moves it, at
    the end away from the link that joint hangs on, centred on that axis."""
    data = kinematics(mj_model)
    body = mj_model.body(body_name).id
    owner = body
    while owner and not any(mj_model.jnt_bodyid[j] == owner for j in _scalar_joints(mj_model)):
        owner = int(mj_model.body_parentid[owner])
    joints = [j for j in _scalar_joints(mj_model) if mj_model.jnt_bodyid[j] == owner]
    points = face_points(mj_model, data, body)
    if not joints or not len(points):
        raise ValueError(f'flange body {body_name}: no joint axis or no geometry to derive the flange face from')
    axis, anchor = data.xaxis[joints[-1]].copy(), data.xanchor[joints[-1]].copy()
    # The face is the end of the body farther from the link the joint hangs on (its geometry centroid along the
    # axis; the joint anchor when that link has no geometry).
    parent = int(mj_model.body_weldid[mj_model.body_parentid[owner]])
    behind = [geom_points(mj_model, data, b) for b in range(1, mj_model.nbody) if parent and mj_model.body_weldid[b] == parent]
    behind = np.vstack(behind) if behind else np.zeros((0, 3))
    centre = float(((behind - anchor) @ axis).mean()) if len(behind) else 0.
    t = (points - anchor) @ axis
    z = (1. if t.max() - centre >= centre - t.min() else -1.) * axis
    rotation = _basis(z, data.xmat[body].reshape(3, 3)[:, 0])
    height = _outer(mj_model, data, body, anchor, rotation, np.inf if radius is None else radius)
    if height is None:
        raise ValueError(f'flange body {body_name}: no geometry within {radius} m of the joint axis')
    return _in_body(mj_model, data, body, anchor + height * z, rotation)


def derive_base(mj_model, hint=np.eye(3)):
    """The bottom face of the base body's geometry along the first joint axis, centred on that axis (+Z into the part).
    A part with several arm bases rigidly fixed under one body (a bimanual robot) gets one face: the lowest geometry
    of all its base bodies along their shared first-joint axis, centred on the mean of their first-joint anchors.
    A base with no geometry fixed to it (a frame-only mount link) takes the bottom of the first moving links."""
    data = kinematics(mj_model)
    joints = _scalar_joints(mj_model)
    if not joints:
        raise ValueError('base face: the model has no joint axis')
    depth = min(_depth(mj_model, mj_model.jnt_bodyid[j]) for j in joints)
    firsts = {}  # base body -> its first joint at the minimal depth
    for j in sorted(j for j in joints if _depth(mj_model, mj_model.jnt_bodyid[j]) == depth):
        moved = int(mj_model.jnt_bodyid[j])
        firsts.setdefault(int(mj_model.body_parentid[moved]) or moved, j)
    if len({int(mj_model.body_weldid[b]) for b in firsts}) != 1:
        firsts = dict([next(iter(firsts.items()))])  # bases that move relative to each other: the first one only
    base, first = next(iter(firsts.items()))
    axis = data.xaxis[first].copy()
    for j in firsts.values():
        if abs(float(data.xaxis[j] @ axis)) < np.cos(np.radians(1.)):
            raise ValueError(f'base face: first joint axes of {sorted(mj_model.body(b).name for b in firsts)} are not parallel')
    points = np.vstack([face_points(mj_model, data, b) for b in firsts])
    if not len(points):  # a frame-only mount (no geometry fixed to it): the first moving links sit on the mount face
        points = np.vstack([face_points(mj_model, data, int(mj_model.jnt_bodyid[j])) for j in firsts.values()])
    if not len(points):
        raise ValueError(f'base face: body {", ".join(mj_model.body(b).name for b in firsts)} has no geometry')
    anchor = data.xanchor[first].copy()
    moved = [int(mj_model.jnt_bodyid[j]) for j in firsts.values()]
    toward = (data.subtree_com[moved].mean(axis=0) - points.mean(axis=0)) @ axis
    z = axis if toward >= 0 else -axis
    centre = data.xanchor[list(firsts.values())].mean(axis=0)
    face = centre + (float(((points - anchor) @ z).min()) - float((centre - anchor) @ z)) * z
    return _in_body(mj_model, data, base, face, _basis(z, hint[:, 0]))


def _depth(mj_model, body):
    depth = 0
    while body:
        body, depth = int(mj_model.body_parentid[body]), depth + 1
    return depth


def _below(ir, site, body):
    node = next(s['bodyid'] for s in ir.sites if s['name'] == site)
    while node:
        if ir.bodies[node]['name'] == body:
            return True
        node = ir.bodies[node]['parentid']
    return False


def resolve(mj_model, ir, port, prefix='', radius=None):
    """(effective port, basis): the port with its mating frame resolved by the rules above. `prefix` is the instance
    prefix of the port's names inside a composite. The basis {rule, level, source, frame} goes into provenance."""
    provenance = port.get('provenance', {})
    level, source, frame = provenance.get('level', 'inferred'), provenance.get('source', ''), port.get('frame', {})
    tcp_sites = {f.get('site') for f in ir.semantics.get('tcp_frames', {}).values()}
    tcp_sites.add(ir.semantics.get('tcp', {}).get('site'))
    tcp_site = 'site' in frame and frame['site'] in tcp_sites
    if tcp_site:
        site = next(s for s in ir.sites if s['name'] == frame['site'])
        frame = {'body': ir.bodies[site['bodyid']]['name']}
    def resolved(new, rule, new_level, new_source):
        effective = deepcopy(port)
        effective['frame'] = new
        effective['provenance'] = {'source': f'{rule}: {new_source}', 'level': new_level}
        return effective, {'rule': rule, 'level': new_level, 'source': new_source, 'frame': new, 'declared': provenance}
    if port['direction'] == 'provides' and port['kind'] == 'mech.flange' and 'site' not in frame:
        sites = {s['name'] for s in ir.sites}
        for name in (prefix + n for n in FLANGE_FACE_SITES):
            if (name in sites and _below(ir, name, frame['body'])
                    and (mj_model is None or face_overreach(mj_model, {'site': name}, np.inf, provider=True) <= FACE_TOL_M)):
                return resolved({'site': name}, 'pack flange-face site', 'model', f'mj_model site {name} on or below {frame["body"]}')
        if ('position' in frame or 'quaternion' in frame) and level in CITED:
            return resolved(frame, 'cited offset', level, source)
        if mj_model is None:
            raise ValueError(f"port {port['id']}: deriving the flange face needs the compiled model")
        return resolved(derive_flange(mj_model, frame['body'], radius), 'derived flange face', 'derived',
                        f'outermost face of {frame["body"]} geometry along its last joint axis, centred on the axis')
    if port['direction'] == 'accepts' and port['kind'] == 'mech.base_pattern' and (tcp_site or not (frame and level in CITED)):
        if mj_model is None:
            raise ValueError(f"port {port['id']}: deriving the base face needs the compiled model")
        return resolved(derive_base(mj_model), 'derived base face', 'derived',
                        'bottom face of the base geometry along the first joint axis, centred on the axis')
    return port, {'rule': 'declared', 'level': level, 'source': source, 'frame': frame}


def _frame(mj_model, data, frame):
    """(body, world position, world rotation) of a port frame."""
    if 'site' in frame:
        site = mj_model.site(frame['site']).id
        return int(mj_model.site_bodyid[site]), data.site_xpos[site].copy(), data.site_xmat[site].reshape(3, 3).copy()
    body = mj_model.body(frame['body']).id if 'body' in frame else (1 if mj_model.nbody > 1 else 0)
    R = data.xmat[body].reshape(3, 3)
    return (body, data.xpos[body] + R @ np.asarray(frame.get('position', [0, 0, 0]), dtype=float),
            R @ Rotation.from_quat(frame.get('quaternion', [0, 0, 0, 1])).as_matrix())


def face_overreach(mj_model, frame, radius, *, provider):
    """Metres the face body's seating surface reaches past the mating plane (+Z beyond a provider face, -Z below an
    acceptor face) within `radius` of the face axis (see `_outer`); 0 when none."""
    data = kinematics(mj_model)
    body, position, rotation = _frame(mj_model, data, frame)
    height = _outer(mj_model, data, body, position, rotation if provider else rotation @ np.diag([1., -1., -1.]), radius)
    return 0. if height is None else max(height, 0.)


def seat_interference(mj_model, frame, tool):
    """Metres the part mounted at body `tool` sinks into the link carrying the flange `frame` (with the bodies welded
    to it), 0 when it does not. On a SEAT_CELL_M grid over the frame's XY plane, rays along the frame Z find the link's
    upper surface and the tool's lower surface; the depth is their overlap. Overlap regions narrower than PIN_M (a
    locating pin or spigot rim in its recess) are dropped by a morphological opening before taking the maximum."""
    return seat_contact(mj_model, frame, tool)[0]


def seat_contact(mj_model, frame, tool):
    """(`seat_interference` depth, name of the link geom whose upper surface is highest at the deepest cell, or None)."""
    from scipy import ndimage
    data = kinematics(mj_model)
    body, position, rotation = _frame(mj_model, data, frame)
    mounted = {mj_model.body(tool).id}
    for b in range(min(mounted) + 1, mj_model.nbody):
        if mj_model.body_parentid[b] in mounted:
            mounted.add(b)
    link = [b for b in range(1, mj_model.nbody) if mj_model.body_weldid[b] == mj_model.body_weldid[body] and b not in mounted]
    groups = sorted(mounted), link
    tool_pts, link_pts = ((np.vstack([geom_points(mj_model, data, b) for b in group]) - position) @ rotation for group in groups)
    if not len(tool_pts) or not len(link_pts):
        return 0., None
    tool_pts, link_pts = tool_pts[tool_pts[:, 2] < link_pts[:, 2].max()], link_pts[link_pts[:, 2] > tool_pts[:, 2].min()]
    if not len(tool_pts) or not len(link_pts):
        return 0., None
    lo = np.maximum(tool_pts[:, :2].min(axis=0), link_pts[:, :2].min(axis=0))
    hi = np.minimum(tool_pts[:, :2].max(axis=0), link_pts[:, :2].max(axis=0))
    if np.any(hi < lo):
        return 0., None
    cells, shape = _grid(lo, hi)
    geoms = [[g for b in group for g in shape_geoms(mj_model, b)] for group in groups]
    depth = (_rays(mj_model, data, geoms[1], position, rotation, cells, link_pts[:, 2].max() + 0.01, -1.)
             - _rays(mj_model, data, geoms[0], position, rotation, cells, tool_pts[:, 2].min() - 0.01, 1.)).reshape(shape)
    deep = ndimage.binary_opening(np.nan_to_num(depth, nan=-1.) > FACE_TOL_M, structure=_pin_disk())
    if not deep.any():
        return 0., None
    cell = np.flatnonzero(deep.ravel())[np.argmax(depth.ravel()[deep.ravel()])]
    top = link_pts[:, 2].max() + 0.01
    heights = [_rays(mj_model, data, [g], position, rotation, cells[cell:cell + 1], top, -1.)[0] for g in geoms[1]]
    g = geoms[1][int(np.nanargmax(heights))]
    name = mj_model.geom(g).name or f'{mj_model.body(int(mj_model.geom_bodyid[g])).name} geom {g}'
    return float(depth[deep].max()), name
