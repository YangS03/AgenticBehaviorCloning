"""Shared collider geometry for contact projection and cavity sampling."""
import newton
import numpy as np
import warp as wp
from newton._src.geometry import kernels as nk

PLANE = wp.constant(int(newton.GeoType.PLANE))
BOX = wp.constant(int(newton.GeoType.BOX))
SPHERE = wp.constant(int(newton.GeoType.SPHERE))
CAPSULE = wp.constant(int(newton.GeoType.CAPSULE))
CYLINDER = wp.constant(int(newton.GeoType.CYLINDER))
CONE = wp.constant(int(newton.GeoType.CONE))
ELLIPSOID = wp.constant(int(newton.GeoType.ELLIPSOID))


@wp.func
def pbf_collision_radius(i: int, spacing: float):
    st = wp.rand_init(4321, i)
    return .5 * spacing * (1. + .1 * wp.randf(st))


@wp.struct
class Shapes:
    kind: wp.array(dtype=int)
    body: wp.array(dtype=int)
    local: wp.array(dtype=wp.transform)
    scale: wp.array(dtype=wp.vec3)
    mesh: wp.array(dtype=wp.uint64)
    lower: wp.array(dtype=wp.vec3)
    upper: wp.array(dtype=wp.vec3)


def colliders(model):
    shapes = Shapes()
    shapes.kind, shapes.body = model.shape_type, model.shape_body
    shapes.local, shapes.scale = model.shape_transform, model.shape_scale
    shapes.mesh = model.shape_source_ptr
    shapes.lower, shapes.upper = model.shape_collision_aabb_lower, model.shape_collision_aabb_upper
    indices = np.flatnonzero(model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_PARTICLES))
    types = model.shape_type.numpy()
    for index in indices:
        kind = newton.GeoType(types[index])
        if kind.name not in ('PLANE','BOX','SPHERE','CAPSULE','CYLINDER','CONE','ELLIPSOID','MESH','CONVEX_MESH'):
            raise ValueError(f'particles cannot collide with shape {model.shape_label[index]} of type {kind.name}')
    return shapes, indices


@wp.func
def distance_within(kind: int, scale: wp.vec3, mesh: wp.uint64, p: wp.vec3, max_dist: float):
    if kind == PLANE:
        return nk.sdf_plane(p, scale[0], scale[1]), nk.sdf_plane_grad(p, scale[0], scale[1])
    if kind == BOX:
        return nk.sdf_box(p, scale[0], scale[1], scale[2]), nk.sdf_box_grad(p, scale[0], scale[1], scale[2])
    if kind == SPHERE:
        return nk.sdf_sphere(p, scale[0]), nk.sdf_sphere_grad(p, scale[0])
    if kind == CAPSULE:
        return nk.sdf_capsule(p, scale[0], scale[1], 2), nk.sdf_capsule_grad(p, scale[0], scale[1], 2)
    if kind == CYLINDER:
        return nk.sdf_cylinder(p, scale[0], scale[1], 2, -1.0, scale[2]), nk.sdf_cylinder_grad(p, scale[0], scale[1], 2, -1.0, scale[2])
    if kind == CONE:
        return nk.sdf_cone(p, scale[0], scale[1], 2), nk.sdf_cone_grad(p, scale[0], scale[1], 2)
    if kind == ELLIPSOID:
        return nk.sdf_ellipsoid(p, scale), nk.sdf_ellipsoid_grad(p, scale)
    inv_scale = wp.cw_div(p, scale)
    s_min = wp.min(wp.min(wp.abs(scale[0]), wp.abs(scale[1])), wp.abs(scale[2]))
    mesh_max_d = max_dist / wp.max(s_min, 1.e-6)
    query = wp.mesh_query_point_sign_winding_number(mesh, inv_scale, mesh_max_d, 2.0, 0.5)
    if query.result:
        point = wp.cw_mul(wp.mesh_eval_position(mesh, query.face, query.u, query.v), scale)
        offset = p - point
        return query.sign * wp.length(offset), query.sign * wp.normalize(offset)
    return 1.e10, wp.vec3(0.)


@wp.func
def distance(kind: int, scale: wp.vec3, mesh: wp.uint64, p: wp.vec3):
    if kind == PLANE:
        return nk.sdf_plane(p, scale[0], scale[1]), nk.sdf_plane_grad(p, scale[0], scale[1])
    if kind == BOX:
        return nk.sdf_box(p, scale[0], scale[1], scale[2]), nk.sdf_box_grad(p, scale[0], scale[1], scale[2])
    if kind == SPHERE:
        return nk.sdf_sphere(p, scale[0]), nk.sdf_sphere_grad(p, scale[0])
    if kind == CAPSULE:
        return nk.sdf_capsule(p, scale[0], scale[1], 2), nk.sdf_capsule_grad(p, scale[0], scale[1], 2)
    if kind == CYLINDER:
        return nk.sdf_cylinder(p, scale[0], scale[1], 2, -1.0, scale[2]), nk.sdf_cylinder_grad(p, scale[0], scale[1], 2, -1.0, scale[2])
    if kind == CONE:
        return nk.sdf_cone(p, scale[0], scale[1], 2), nk.sdf_cone_grad(p, scale[0], scale[1], 2)
    if kind == ELLIPSOID:
        return nk.sdf_ellipsoid(p, scale), nk.sdf_ellipsoid_grad(p, scale)
    query = wp.mesh_query_point_sign_winding_number(mesh, wp.cw_div(p, scale), 1.e10, 2.0, 0.5)
    if query.result:
        point = wp.cw_mul(wp.mesh_eval_position(mesh, query.face, query.u, query.v), scale)
        offset = p - point
        return query.sign * wp.length(offset), query.sign * wp.normalize(offset)
    return 1.e10, wp.vec3(0.)


@wp.kernel
def seed_clearance(points: wp.array(dtype=wp.vec3), radius: float, shapes: Shapes,
                   ids: wp.array(dtype=int), poses: wp.array(dtype=wp.transform), blocked: wp.array(dtype=bool)):
    i = wp.tid()
    for k in range(ids.shape[0]):
        s = ids[k]
        pose = shapes.local[s]
        b = shapes.body[s]
        if b >= 0:
            pose = poses[b]*pose
        local = wp.transform_point(wp.transform_inverse(pose),points[i])
        d, grad = distance(shapes.kind[s],shapes.scale[s],shapes.mesh[s],local)
        if d < radius:
            blocked[i] = True
            break


@wp.func
def point_triangle_distance_sq(p: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3) -> float:
    """Exact squared Euclidean distance from point ``p`` to triangle ``(a, b, c)`` (Ericson)."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = wp.dot(ab, ap)
    d2 = wp.dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return wp.dot(ap, ap)
    bp = p - b
    d3 = wp.dot(ab, bp)
    d4 = wp.dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return wp.dot(bp, bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        d = p - (a + v * ab)
        return wp.dot(d, d)
    cp = p - c
    d5 = wp.dot(ab, cp)
    d6 = wp.dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return wp.dot(cp, cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        d = p - (a + w * ac)
        return wp.dot(d, d)
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        d = p - (b + w * (c - b))
        return wp.dot(d, d)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    d = p - (a + ab * v + ac * w)
    return wp.dot(d, d)
