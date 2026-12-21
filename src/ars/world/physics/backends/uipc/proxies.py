"""Rigid colliders of the libuipc cloth effect: every mirrored collision shape is one stiff affine (ABD) body
built from the convex hull of the shape, driven toward its Newton body pose (world.physics.backends.uipc.cloth), or a static
libuipc half-plane for PLANE shapes."""
import warnings

import numpy as np

from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.world_frame import rotation_matrix

ABD_STIFFNESS = 1e8  # Pa: proxies are rigid at cloth loads


MIRRORABLE_SHAPES = frozenset({'BOX', 'MESH', 'CONVEX_MESH', 'SPHERE', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID', 'PLANE'})


def build_planes(scene, proxies, colliders, elements):
    from uipc.geometry import halfplane
    for proxy in proxies:
        plane = halfplane(proxy.point, proxy.normal)
        elements[proxy.collider].apply_to(plane)
        name = f'{colliders[proxy.collider].body}:{proxy.label}'
        scene.objects().create(name).geometries().create(plane)


def read_body(body):
    """Copy a libuipc affine body's transform and affine velocity into `body.T`, `body.vel`."""
    import uipc.builtin as builtin
    instances = body.slot.geometry().instances()
    body.T = np.asarray(instances.find(builtin.transform).view())[0].reshape(4, 4).copy()
    body.vel = np.asarray(instances.find(builtin.velocity).view())[0].reshape(4, 4).copy()


def convex_tets(points):
    """Tetrahedra of the convex hull of `points` fanned from its centroid: (vertices about the volume centroid,
    tets, volume, centroid, second moment ∫x xᵀ dV about the centroid)."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(np.asarray(points, dtype=np.float64))
    used = np.unique(hull.simplices)
    vertices = hull.points[used]
    remap = np.full(len(hull.points), -1)
    remap[used] = np.arange(len(used))
    inside = vertices.mean(axis=0)
    vertices = np.vstack([vertices, inside])
    centre = len(vertices) - 1
    tets = []
    for face in remap[hull.simplices]:
        a, b, c = vertices[face]
        if np.dot(np.cross(b - a, c - a), inside - a) < 0:
            face = face[[0, 2, 1]]
        tets.append((*face, centre))
    tets = np.asarray(tets, dtype=np.int32)
    corners = vertices[tets]
    volumes = np.abs(np.einsum('ij,ij->i', np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
                               corners[:, 3] - corners[:, 0])) / 6.
    centroid = (volumes[:, None] * corners.mean(axis=1)).sum(0) / volumes.sum()
    vertices = vertices - centroid
    corners = vertices[tets]
    total = corners.sum(axis=1)
    # Per tet: ∫x xᵀ dV = V/20 · (Σ vᵢvᵢᵀ + (Σ vᵢ)(Σ vᵢ)ᵀ).
    outer = np.einsum('tij,tik->tjk', corners, corners) + np.einsum('tj,tk->tjk', total, total)
    second = np.einsum('t,tjk->jk', volumes / 20., outer)
    return vertices, tets, float(volumes.sum()), centroid, second


def shape_points(model, index):
    """Surface points of a collision shape in its shape frame."""
    import newton
    from ars.world.assets.geometry.tessellate import tessellate
    kind = newton.GeoType(int(model.shape_type.numpy()[index])).name
    scale = model.shape_scale.numpy()[index]
    if kind == 'BOX':
        signs = np.array([[(i >> k) & 1 for k in range(3)] for i in range(8)], dtype=np.float64) * 2 - 1
        return signs * scale
    if kind in ('MESH', 'CONVEX_MESH'):
        return np.asarray(model.shape_source[index].vertices, dtype=np.float64) * scale
    if kind in ('SPHERE', 'CAPSULE', 'CYLINDER', 'CONE', 'ELLIPSOID'):
        return np.asarray(tessellate(kind, scale, segments=16)[0], dtype=np.float64)
    raise ValueError(f'cloth_uipc: shape type {kind} of {model.shape_label[index]} cannot be mirrored')


def welded_to_world(model, body):
    """True when `body` is the world or welded to it through fixed joints only."""
    import newton
    child, parent, kind = model.joint_child.numpy(), model.joint_parent.numpy(), model.joint_type.numpy()
    while body >= 0:
        joints = np.flatnonzero(child == body)
        if len(joints) != 1 or int(kind[joints[0]]) != int(newton.JointType.FIXED):
            return False
        body = int(parent[joints[0]])
    return True


class Proxy:
    """One collision shape mirrored as a libuipc affine body."""

    def __init__(self, body, shape, label, local, mass, second, fixed):
        self.body, self.shape, self.label = body, shape, label
        self.local = local        # 4x4: body frame -> proxy frame (shape transform, then the hull centroid)
        self.mass, self.second, self.fixed = mass, second, fixed
        self.slot = None


class PlaneProxy:
    """One static PLANE collision shape mirrored as a libuipc implicit half-plane."""

    def __init__(self, body, shape, label, collider, point, normal):
        self.body, self.shape, self.label = body, shape, label
        self.collider = collider
        self.point = point    # float64 (3, 1) world point on the plane
        self.normal = normal  # float64 (3, 1) unit world normal (+local Z)


def pose_matrix(pose):
    """4x4 of a Newton transform (p, q xyzw)."""
    out = np.eye(4)
    out[:3, :3] = rotation_matrix(pose[3:7])
    out[:3, 3] = pose[:3]
    return out


def _hoop_exclusions(config, scene_config, body_labels, shape_body, shape_labels):
    """Bodies and static shapes used as cloth hoops (clamped rims cannot also be rigid colliders)."""
    static_names = {s.name for s in scene_config.statics}
    hoop_bodies, hoop_shapes = set(), set()
    for cloth in config.cloths:
        if cloth.hoop is None:
            continue
        if cloth.hoop == 'world':
            hoop_bodies.add(-1)
        elif cloth.hoop in static_names:
            for s, label in enumerate(shape_labels):
                if shape_body[s] == -1 and label == cloth.hoop:
                    hoop_shapes.add(s)
        else:
            hoop_bodies.add(resolve(body_labels, cloth.hoop))
    return hoop_bodies, hoop_shapes


def proxy_layout(self, initial_q):
    import newton
    model, config = self.model, self.config
    shape_body = model.shape_body.numpy()
    shape_flags = model.shape_flags.numpy()
    shape_xform = model.shape_transform.numpy()
    shape_types = model.shape_type.numpy()
    body_labels, shape_labels = list(model.body_label), list(model.shape_label)
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    from ars.base.contracts.scene.cloth_uipc import UipcCollider
    # Explicit colliders, then (auto_colliders) every other body with a mirrorable collision shape.
    from dataclasses import replace
    roots = [c.name for c in self.scene_config.cuttables]
    colliders = []
    for c in config.colliders:
        if c.body in roots:
            bodies = [name for name in body_labels if name == c.body or name.startswith(c.body + '/')]
            colliders.extend(replace(c, body=name, shapes=()) for name in bodies)
        else:
            colliders.append(c)

    hoop_bodies, hoop_shapes = _hoop_exclusions(config, self.scene_config, body_labels, shape_body, shape_labels)
    implicit_ground = bool(self.scene_config.implicit_ground)

    def _is_implicit_ground(s):
        return (implicit_ground and shape_body[s] == -1 and shape_labels[s] == 'ground'
                and newton.GeoType(int(shape_types[s])).name == 'PLANE')

    def _candidate_shapes(body):
        return [s for s in range(model.shape_count)
                if shape_body[s] == body and (shape_flags[s] & collide)
                and s not in hoop_shapes and not _is_implicit_ground(s)]

    if config.auto_colliders:
        listed = {-1 if c.body == 'world' else resolve(body_labels, c.body) for c in colliders}
        for body in [-1, *range(model.body_count)]:
            if body in listed or body in hoop_bodies:
                continue
            if any(newton.GeoType(int(shape_types[s])).name in MIRRORABLE_SHAPES for s in _candidate_shapes(body)):
                colliders.append(UipcCollider(body='world' if body < 0 else body_labels[body],
                                              friction=config.collider_friction))
    self.colliders = tuple(colliders)
    self.proxies = []
    self.plane_proxies = []
    mirrored_shapes = set()
    for n, collider in enumerate(self.colliders):
        body = -1 if collider.body == 'world' else resolve(body_labels, collider.body)
        if collider.shapes:
            shapes = [resolve(shape_labels, name) for name in collider.shapes]
            if any(shape_body[s] != body for s in shapes):
                raise ValueError(f'cloth_uipc collider {collider.body}: a listed shape is not on this body')
        else:
            shapes = [s for s in _candidate_shapes(body)
                      if newton.GeoType(int(shape_types[s])).name in MIRRORABLE_SHAPES]
        if not shapes:
            raise ValueError(f'cloth_uipc collider {collider.body} has no collision shape')
        fixed = welded_to_world(model, body)
        for s in shapes:
            kind = newton.GeoType(int(shape_types[s])).name
            if kind == 'PLANE':
                if not fixed:
                    raise ValueError(f'cloth_uipc: plane collider {shape_labels[s]} must be fixed to world')
                base = np.eye(4) if body < 0 else pose_matrix(initial_q[body])
                transform = base @ pose_matrix(shape_xform[s])
                point = transform[:3, 3].astype(np.float64).reshape(3, 1)
                normal = transform[:3, 2].astype(np.float64)
                norm = float(np.linalg.norm(normal))
                if norm <= 0.:
                    raise ValueError(f'cloth_uipc: degenerate plane normal on {shape_labels[s]}')
                self.plane_proxies.append(PlaneProxy(body, s, shape_labels[s], n, point, (normal / norm).reshape(3, 1)))
                mirrored_shapes.add(s)
                continue
            vertices, tets, volume, centroid, second = convex_tets(shape_points(model, s))
            local = pose_matrix(shape_xform[s])
            local = local @ np.block([[np.eye(3), centroid[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
            mass = config.proxy_mass
            proxy = Proxy(body, s, shape_labels[s], local, mass, second * (mass / volume), fixed)
            proxy.collider, proxy.vertices, proxy.tets, proxy.volume = n, vertices, tets, volume
            proxy.extent = np.abs(vertices).max(0)
            proxy.T = self._pose(initial_q, proxy)
            proxy.vel = np.zeros((4, 4))
            proxy.aim = [proxy.T.copy()]
            self.proxies.append(proxy)
            mirrored_shapes.add(s)

    # Warn at build time whenever any colliding rigid body, robot link or world plane/static was left unmirrored.
    unmirrored = []
    for body in [-1, *range(model.body_count)]:
        if body in hoop_bodies:
            continue
        missed = [s for s in _candidate_shapes(body) if s not in mirrored_shapes]
        if not missed:
            continue
        if body < 0:
            unmirrored.extend(f'world:{shape_labels[s]}' for s in missed)
        else:
            unmirrored.append(body_labels[body])
    self.unmirrored_colliders = tuple(unmirrored)
    if self.unmirrored_colliders:
        warnings.warn(
            f'cloth_uipc: {len(self.unmirrored_colliders)} colliding body/shape(s) are not mirrored into libuipc '
            f'(cloth will pass through them): {", ".join(self.unmirrored_colliders)}',
            UserWarning,
            stacklevel=3,
        )

    # Hoops: the rim of a hooped cloth in the hoop body's frame.
    self.clamps = []
    for i, cloth in enumerate(config.cloths):
        if cloth.hoop is None:
            continue
        if cloth.hoop == 'world' or cloth.hoop in {s.name for s in self.scene_config.statics}:
            self.clamps.append(dict(cloth=i, body=-1, fixed=True, start=np.eye(4)))
            continue
        body = resolve(body_labels, cloth.hoop)
        pose = pose_matrix(initial_q[body])
        self.clamps.append(dict(cloth=i, body=body, fixed=welded_to_world(model, body), start=pose))
    self._update_clamps()
