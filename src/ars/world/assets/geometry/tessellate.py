"""Triangle surfaces of Newton primitives in shape coordinates."""
import math


def tessellate(kind, scale, segments=32, source=None):
    """Newton shape-frame surface: BOX half extents; SPHERE radius; ELLIPSOID semi-axes;
    CAPSULE/CYLINDER/CONE radius and half height, +Z axis (cone apex at +half height).
    HFIELD rows are Y, columns X; normalized heights span min_z..max_z, then shape scale applies.
    """
    import numpy as np
    if kind == 'PLANE':
        sx, sy = scale[:2] if min(scale[:2]) > 0 else (500., 500.)
        return np.asarray([[-sx, -sy, 0], [sx, -sy, 0], [sx, sy, 0], [-sx, sy, 0]], dtype=np.float32), np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    if kind == 'HFIELD':
        from newton import Mesh
        heights = source.min_z + source.data * (source.max_z - source.min_z)
        mesh = Mesh.create_heightfield(heights.T, 2 * source.hx, 2 * source.hy,
                                      ground_z=source.min_z, compute_inertia=False)
        return np.asarray(mesh.vertices * np.asarray(scale), dtype=np.float32), mesh.indices.reshape(-1, 3).astype(np.uint32)
    if kind in ('SPHERE', 'ELLIPSOID'):
        theta = np.linspace(0., math.pi, segments // 2 + 1)
        phi = np.linspace(0., 2. * math.pi, segments, endpoint=False)
        t, p = np.meshgrid(theta, phi, indexing='ij')
        vertices = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)
        vertices *= scale[0] if kind == 'SPHERE' else np.asarray(scale)
        faces = []
        for r in range(len(theta) - 1):
            for k in range(segments):
                a, b = r * segments + k, r * segments + (k + 1) % segments
                faces += [(a, a + segments, b + segments), (a, b + segments, b)]
        return vertices.astype(np.float32), np.asarray(faces, dtype=np.uint32)
    if kind == 'BOX':
        h = np.asarray(scale[:3], dtype=np.float32)
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float32) * h
        faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
                 (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
        return corners, np.asarray(faces, dtype=np.uint32)
    radius, half = float(scale[0]), float(scale[1])
    angles = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    ring = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if kind == 'CYLINDER':
        rows = [(radius, -half), (radius, half)]
    elif kind == 'CONE':
        rows = [(radius, -half)]
    elif kind == 'CAPSULE':
        quarter = max(2, segments // 4)
        rows = ([(radius * math.cos(a), -half + radius * math.sin(a)) for a in np.linspace(-math.pi / 2, 0., quarter + 1)[1:]]
                + [(radius * math.cos(a), half + radius * math.sin(a)) for a in np.linspace(0., math.pi / 2, quarter + 1)[:-1]])
    else:
        raise ValueError(f'cannot tessellate {kind}')
    vertices = [(r * c, r * s, z) for r, z in rows for c, s in ring]
    poles = {'CYLINDER': (-half, half), 'CONE': (-half, half), 'CAPSULE': (-half - radius, half + radius)}[kind]
    bottom, top = len(vertices), len(vertices) + 1
    vertices += [(0., 0., poles[0]), (0., 0., poles[1])]
    faces = []
    for r in range(len(rows) - 1):
        for k in range(segments):
            a, b = r * segments + k, r * segments + (k + 1) % segments
            faces += [(a, b, b + segments), (a, b + segments, a + segments)]
    last = (len(rows) - 1) * segments
    for k in range(segments):
        faces.append((bottom, (k + 1) % segments, k))
        faces.append((top, last + k, last + (k + 1) % segments))
    return np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.uint32)
