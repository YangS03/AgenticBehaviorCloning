"""Sparse contact-to-texel updates shared by host and device solvers."""
import warp as wp


@wp.struct
class Atlas:
    grid: wp.uint64
    points: wp.array[wp.vec3]
    normals: wp.array[wp.vec3]
    indices: wp.array[int]
    mask: wp.array[float]
    revision: wp.array[int]


@wp.kernel
def masked_row_sums(mask: wp.array[float], weights: wp.array[float], n: int, rows: wp.array[float]):
    """rows[i] = sum_j weights[i n + j] mask[i n + j]: one thread per atlas row, a fixed order (no float atomics)."""
    i = wp.tid()
    total = float(0.0)
    for j in range(n):
        total += weights[i * n + j] * mask[i * n + j]
    rows[i] = total


@wp.kernel
def sum_rows(rows: wp.array[float], n: int, out: wp.array[float], k: int):
    total = float(0.0)
    for i in range(n):
        total += rows[i]
    out[k] = total


@wp.kernel
def polish_friction(rows: wp.array[float], n: int, totals: wp.array[float], k: int, a: float, b: float,
                    out: wp.array[float]):
    """out[k] = a + b p with polish p = 1 - (sum of rows) / totals[k], summed in sum_rows' order."""
    total = float(0.0)
    for i in range(n):
        total += rows[i]
    polished = float(0.0)
    if totals[k] > 0.0:
        polished = 1.0 - total / totals[k]
    out[k] = a + b * polished


@wp.func
def apply_stroke(atlas: Atlas, point: wp.vec3, slip: wp.vec3, normal: wp.vec3, load: float, tool: wp.vec4):
    length = wp.length(slip)
    if load > tool[0] and length > 0.0:
        direction = slip / length
        amount = length * wp.min(1.0, load / tool[1]) * tool[2]
        for i in wp.hash_grid_query(atlas.grid, point - 0.5 * slip, tool[3] + 0.5 * length):
            idx = atlas.indices[i]
            delta = atlas.points[i] - point
            distance = wp.clamp(wp.dot(delta, direction), -length, 0.0)
            if wp.length_sq(delta - distance * direction) <= tool[3]*tool[3] and wp.dot(atlas.normals[i], normal) > 0.5:
                old = wp.atomic_sub(atlas.mask, idx, amount)
                if old < amount:
                    wp.atomic_max(atlas.mask, idx, 0.0)
                if old > 0.0:
                    wp.atomic_add(atlas.revision, 0, 1)


@wp.kernel
def single_stroke(atlas: Atlas, point: wp.vec3, slip: wp.vec3, normal: wp.vec3, load: float, tool: wp.vec4):
    apply_stroke(atlas, point, slip, normal, load, tool)


@wp.func
def point_velocity(body: int, point: wp.vec3, poses: wp.array[wp.transform],
                   twists: wp.array[wp.spatial_vector], com: wp.array[wp.vec3]):
    velocity = wp.vec3(0.0)
    if body >= 0:
        offset = point - wp.transform_point(poses[body], com[body])
        velocity = wp.spatial_top(twists[body]) + wp.cross(wp.spatial_bottom(twists[body]), offset)
    return velocity


@wp.kernel
def rigid_strokes(atlases: wp.array[Atlas], surface_ids: wp.array[int], dt: float, count: wp.array[int],
                  geoms: wp.array[wp.vec2i], points: wp.array[wp.vec3], frames: wp.array[wp.mat33],
                  forces: wp.array[wp.spatial_vector], shapes: wp.array[int], tools: wp.array2d[wp.vec4],
                  bodies: wp.array[int], transforms: wp.array[wp.transform], poses: wp.array[wp.transform],
                  twists: wp.array[wp.spatial_vector], com: wp.array[wp.vec3]):
    i = wp.tid()
    if i >= count[0]:
        return
    a = shapes[geoms[i][0]]
    b = shapes[geoms[i][1]]
    for side in range(2):
        shape, other = a, b
        normal = frames[i][0]
        if side == 1:
            shape, other = b, a
            normal = -normal
        if shape < 0 or other < 0:
            continue
        surface = surface_ids[shape]
        if surface < 0 or bodies[other] < 0:
            continue
        tool = tools[surface, bodies[other]]
        load = forces[i][0]
        if tool[2] == 0.0 or load <= tool[0]:
            continue
        body = bodies[shape]
        relative = point_velocity(bodies[other], points[i], poses, twists, com) - point_velocity(body, points[i], poses, twists, com)
        slip = dt * (relative - normal * wp.dot(relative, normal))
        transform = transforms[shape]
        if body >= 0:
            transform = poses[body] * transform
        inverse = wp.transform_inverse(transform)
        apply_stroke(atlases[surface], wp.transform_point(inverse, points[i]), wp.transform_vector(inverse, slip),
                     wp.transform_vector(inverse, normal), load, tool)


@wp.kernel
def first_hit(mesh: wp.uint64, origins: wp.array[wp.vec3], dirs: wp.array[wp.vec3], max_t: float,
              t: wp.array[float], face: wp.array[int]):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, origins[i], dirs[i], max_t)
    t[i] = hit.t if hit.result else wp.inf
    face[i] = hit.face if hit.result else -1
