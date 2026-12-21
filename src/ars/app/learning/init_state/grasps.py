# SPDX-License-Identifier: Apache-2.0
"""Antipodal grasps of a rigid part for a parallel-jaw gripper; pure geometry (numpy/scipy), no physics.

A part's collision shapes (``world.physics.probes.inspection.body_geometry``: meshes, convex meshes and the box /
sphere / cylinder / capsule primitives) become convex hulls in the body frame. Points sampled area-weighted on the hull
facets, minus those inside another hull of the same part, approximate the outer surface with outward normals. A pair
(p, q) is antipodal when the closing line u = (q - p)/|q - p| lies inside both friction cones: angle(u, -n_p) and
angle(u, n_q) at most ``friction_deg``, and min_width <= |q - p| <= max_width. A grasp is (centre, closing axis, width)
in the body frame; the caller orients the gripper (approach axis perpendicular to the closing axis) and lets physics
decide whether the contact grasp holds. Non-convex meshes are taken as their convex hull (a grasp across a hole is then
proposed and rejected by the contact checks).
"""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def _primitive_vertices(kind, scale, count=96):
    """Surface vertices of a primitive in its shape frame (Newton primitives: z is the cylinder/capsule axis;
    scale = half extents (box), (radius,) (sphere), (radius, half height) (cylinder, capsule))."""
    ring = np.linspace(0., 2 * np.pi, count // 4, endpoint=False)
    if kind == 'box':
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * scale[:3]
    if kind == 'sphere':
        direction = np.random.default_rng(0).normal(size=(count, 3))
        return scale[0] * direction / np.linalg.norm(direction, axis=1, keepdims=True)
    if kind in ('cylinder', 'capsule'):
        r, h = scale[0], scale[1]
        circle = np.stack((r * np.cos(ring), r * np.sin(ring)), 1)
        points = [np.column_stack((circle, np.full(len(ring), z))) for z in (-h, h)]
        if kind == 'capsule':
            cap = _primitive_vertices('sphere', np.array([r]), count)
            points += [cap + [0., 0., h], cap - [0., 0., h]]
        return np.concatenate(points)
    raise ValueError(f'antipodal grasps: unsupported collision shape {kind!r}')


def hulls(shapes):
    """Convex hulls (scipy) of the shapes of one body, in the body frame."""
    out = []
    for shape in shapes:
        local = np.asarray(shape['local'], float)
        vertices = (np.asarray(shape['vertices'], float) if 'vertices' in shape
                    else _primitive_vertices(shape['kind'], np.asarray(shape['scale'], float)))
        out.append(ConvexHull(Rotation.from_quat(local[3:7]).apply(vertices) + local[:3]))
    return out


def surface(shapes, count, rng):
    """(points, outward unit normals) sampled area-weighted on the outer surface of a body's hulls."""
    hull_list = hulls(shapes)
    triangles, normals = [], []
    for hull in hull_list:
        triangles.append(hull.points[hull.simplices])
        normals.append(hull.equations[:, :3])
    triangles, normals = np.concatenate(triangles), np.concatenate(normals)
    area = .5 * np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    pick = rng.choice(len(triangles), size=4 * count, p=area / area.sum())
    a, b = rng.random((2, 4 * count))
    flip = a + b > 1
    a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
    t = triangles[pick]
    points = t[:, 0] + a[:, None] * (t[:, 1] - t[:, 0]) + b[:, None] * (t[:, 2] - t[:, 0])
    normals = normals[pick]
    # Outer surface only: drop points strictly inside another hull of the same body.
    inside = np.zeros(len(points), bool)
    for hull in hull_list:
        inside |= np.all(points @ hull.equations[:, :3].T + hull.equations[:, 3] < -1e-4, axis=1)
    points, normals = points[~inside], normals[~inside]
    keep = rng.permutation(len(points))[:count]
    return points[keep], normals[keep]


def antipodal(points, normals, *, min_width, max_width, friction_deg, count, rng):
    """Up to ``count`` antipodal grasps [(centre (3,), closing axis (3,), width)] from surface samples, drawn uniformly
    among the valid pairs (body frame)."""
    d = points[None, :, :] - points[:, None, :]                 # d[i, j] = q_j - p_i
    width = np.linalg.norm(d, axis=-1)
    u = d / np.maximum(width, 1e-12)[..., None]
    c = np.cos(np.radians(friction_deg))
    ok = ((width >= min_width) & (width <= max_width)
          & (np.einsum('ijk,ik->ij', u, -normals) >= c) & (np.einsum('ijk,jk->ij', u, normals) >= c))
    i, j = np.nonzero(np.triu(ok, 1))   # ok is symmetric: each unordered pair once
    if not len(i):
        return []
    pick = rng.permutation(len(i))[:count]
    return [((points[a] + points[b]) / 2, u[a, b], float(width[a, b])) for a, b in zip(i[pick], j[pick])]


def gripper_rotation(approach_tcp, closing_tcp, approach_world, closing_world):
    """TCP rotation (scipy Rotation) mapping the TCP-frame approach and closing axes onto world ones (approach exact)."""
    rotation, _ = Rotation.align_vectors([approach_world, closing_world], [approach_tcp, closing_tcp], weights=[1e6, 1.])
    return rotation


def approach_for(closing, down_cone_deg, rng, tries=32):
    """A unit approach direction perpendicular to ``closing`` within ``down_cone_deg`` of world -z, or None."""
    closing = closing / np.linalg.norm(closing)
    down = np.array([0., 0., -1.])
    base = down - closing * np.dot(down, closing)
    if np.linalg.norm(base) < 1e-6:
        return None
    base /= np.linalg.norm(base)
    side = np.cross(closing, base)
    limit = np.cos(np.radians(down_cone_deg))
    for _ in range(tries):
        angle = rng.uniform(-np.radians(down_cone_deg), np.radians(down_cone_deg))
        direction = np.cos(angle) * base + np.sin(angle) * side
        if np.dot(direction, down) >= limit:
            return direction
    return None
