"""Continuous collision of MPM particles with moving rigid colliders.

Newton tests a particle against the collider pose at the end of a substep. A wall that moves further than its own
thickness then finds the particle behind it and pushes it out on the far side. The sweep follows each particle in the
collider frame over the substep and stops it on the first face it meets. A particle that met none is left untouched.
"""
import newton
import warp as wp
from newton._src.solvers.implicit_mpm.contact_solver_kernels import solve_coulomb_isotropic
from newton._src.solvers.implicit_mpm.rasterized_collisions import Collider, _ALL_COLLIDER_WORLDS

PASSES = 4  # contacts resolved in turn: two faces and an edge of a corner, then the check of the result


@wp.func
def body_pose(poses: wp.array(dtype=wp.transform), body: int):
    if body < 0:
        return wp.transform_identity()
    return poses[body]


@wp.kernel
def sweep_colliders(start: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int), mass: wp.array(dtype=float),
                    radius: wp.array(dtype=float), world: wp.array(dtype=int), collider: Collider, before: wp.array(dtype=wp.transform),
                    after: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector), dt: float,
                    q: wp.array(dtype=wp.vec3), qd: wp.array(dtype=wp.vec3), gradient: wp.array(dtype=wp.mat33),
                    body: wp.array(dtype=int), linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if body:
        body[i] = -1
    if flags[i] & int(newton.ParticleFlags.ACTIVE) == 0 or mass[i] == 0.:
        return
    first = int(0)
    count = collider.collider_mesh.shape[0]
    shared = not world or world[i] == _ALL_COLLIDER_WORLDS
    if not shared:
        first = collider.world_collider_offsets[world[i]]
        count = collider.world_collider_offsets[world[i]+1]-first
    x = q[i]
    v = qd[i]
    hit_body = int(-1)
    hits = int(0)
    for k in range(PASSES):
        nearest = float(1.)
        found = int(-1)
        face = int(0)
        normal = wp.vec3(0.)
        for n in range(count):
            c = n
            if not shared:
                c = collider.world_collider_ids[first+n]
            b = collider.collider_body_index[c]
            a = wp.transform_point(wp.transform_inverse(body_pose(before, b)), start[i])
            path = wp.transform_point(wp.transform_inverse(body_pose(after, b)), x) - a
            length = wp.length(path)
            if length == 0.:
                continue
            query = wp.mesh_query_ray(collider.collider_mesh[c], a, path/length, length)
            # A back face is met only from inside the solid: the projection moves that particle out.
            if query.result and query.sign > 0. and query.t/length < nearest:
                nearest = query.t/length
                found = c
                face = query.face
                normal = query.normal
        if found < 0:
            break
        hits += 1
        b = collider.collider_body_index[found]
        hit_body = b
        old = body_pose(before, b)
        new = body_pose(after, b)
        a = wp.transform_point(wp.transform_inverse(old), start[i])
        end = wp.transform_point(wp.transform_inverse(new), x)
        contact = a + nearest*(end-a)
        if k == PASSES-1:
            # No room between the faces: the particle keeps its place on this body.
            x = wp.transform_point(new, a)
        else:
            x = wp.transform_point(new, end + (radius[i]-wp.dot(end-contact, normal))*normal)
        wall = wp.vec3(0.)
        if b >= 0:
            point = wp.transform_point(new, contact)
            if body_qd:
                arm = point-wp.transform_point(new, collider.body_com[b])
                wall = wp.spatial_top(body_qd[b]) + wp.cross(wp.spatial_bottom(body_qd[b]), arm)
            else:
                wall = (point-wp.transform_point(old, contact))/dt
        material = collider.collider_material_offset[found] + wp.clamp(
            collider.face_material_index[collider.collider_face_offset[found]+face], 0,
            collider.collider_material_count[found]-1)
        v = wall + solve_coulomb_isotropic(collider.material_friction[material],
                                           wp.transform_vector(new, normal), v-wall)
    if hits == 0:
        return
    if body and hit_body >= 0:
        impulse = mass[i]*(qd[i]-v)
        body[i] = hit_body
        linear[i] = impulse
        angular[i] = wp.cross(x-wp.transform_point(after[hit_body], collider.body_com[hit_body]), impulse)
    q[i] = x
    qd[i] = v
    gradient[i] = .5*(gradient[i]-wp.transpose(gradient[i]))
