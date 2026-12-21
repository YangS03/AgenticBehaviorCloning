"""Stain-shape masks (ars.base.contracts.scene.stains): rasterise a shape mask onto surface texels, and draw random
variants from parameter ranges for generated tasks (capability 3.1.1 and its test points). Lengths in metres."""
import math
import random

import numpy as np

from ars.base.contracts.scene.stains import blob_outline, scatter_centers, shape_bounds, validate_mask

_AXES = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
GRAPH_NEIGHBOURS = 24
GRAPH_REACH = 2.5
WALL_DOT = -0.5
FACING_DOT = -0.5
CONE_COS = math.cos(math.radians(30))
GRAPH_LIMIT = 1.25
EDGE_ON = 0.1
RAY_OFFSET = 1e-5
TEXEL = (.002, .01)  # texel size range of a shape mask (metres); plain masks use the upper end


def _segments_distance(p, a, b):
    """Distance from points p (N, 2) to every segment a[i]-b[i]: (N, M)."""
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)[None], 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - closest, axis=-1)


def _polygon_inside(p, poly):
    """Signed distance to a closed polygon: positive inside (even-odd rule)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    dist = _segments_distance(p, a, b).min(1)
    x, y = p[:, :1], p[:, 1:]
    crosses = ((a[None, :, 1] > y) != (b[None, :, 1] > y)) & (
        x < (b[None, :, 0] - a[None, :, 0]) * (y - a[None, :, 1]) / (b[None, :, 1] - a[None, :, 1] + 1e-300) + a[None, :, 0])
    inside = crosses.sum(1) % 2 == 1
    return np.where(inside, dist, -dist)


def _rotate(p, center, angle):
    q = p - np.asarray(center)
    c, s = math.cos(-angle), math.sin(-angle)
    return np.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]], axis=1)


def inside_distance(shape, p):
    """Signed distance (metres) from points p (N, 2) to the shape boundary: positive inside."""
    kind = shape['kind']
    if kind == 'disc':
        return shape['radius'] - np.linalg.norm(p - shape['center'], axis=1)
    if kind == 'ring':
        return shape['width'] / 2 - abs(np.linalg.norm(p - shape['center'], axis=1) - shape['radius'])
    if kind == 'ellipse':
        q = _rotate(p, shape['center'], shape.get('angle', 0.))
        a, b = shape['radii']
        return (1 - np.sqrt((q[:, 0] / a) ** 2 + (q[:, 1] / b) ** 2)) * min(a, b)
    if kind == 'rect':
        q = _rotate(p, shape['center'], shape.get('angle', 0.))
        w, h = shape['size']
        return -np.maximum(abs(q[:, 0]) - w / 2, abs(q[:, 1]) - h / 2)
    if kind == 'streak':
        pts = np.asarray(shape['points'])
        return shape['width'] / 2 - _segments_distance(p, pts[:-1], pts[1:]).min(1)
    if kind == 'polygon':
        return _polygon_inside(p, np.asarray(shape['points']))
    if kind == 'blob':
        return _polygon_inside(p, np.asarray(blob_outline(shape)))
    if kind == 'scatter':
        centers = np.asarray(scatter_centers(shape))
        return shape['radius'] - np.linalg.norm(p[:, None, :] - centers[None], axis=-1).min(1)
    raise ValueError(f'unknown stain shape {kind}')


def feature_size(shape):
    """The narrowest width of a shape (metres): what the texels must resolve."""
    kind = shape['kind']
    if kind in ('disc', 'scatter'):
        return 2 * shape['radius']
    if kind in ('ring', 'streak'):
        return shape['width']
    if kind == 'ellipse':
        return 2 * min(shape['radii'])
    if kind == 'rect':
        return min(shape['size'])
    if kind == 'blob':
        return 2 * shape['radius'] * (1 - shape.get('roughness', .35))
    pts = np.asarray(shape['points'])
    return float(np.ptp(pts, axis=0).min())


def texel_size(mask):
    """Texel size (metres) for a shape mask: half its narrowest feature, within TEXEL."""
    return float(np.clip(min(feature_size(s) for s in validate_mask(mask)['shapes']) / 2, *TEXEL))


def levels(mask, uv, texel=0.):
    """Maximum dirt level at each 2D coordinate, with edge smoothing in metres."""
    mask = validate_mask(mask)
    p = np.asarray(uv, dtype=float).reshape(-1, 2)
    out = np.full(len(p), mask['background'])
    for shape in mask['shapes']:
        d = inside_distance(shape, p)
        edge = max(shape['edge'], texel)
        cover = (d >= 0).astype(float) if edge == 0 else np.clip(.5 + d / edge, 0, 1)
        out = np.maximum(out, shape['level'] * cover)
    return out.astype(np.float32)


def _rays(atlas, origins, direction):
    import warp as wp
    from ars.world.physics.effects.common.wiping.wipe_kernels import first_hit
    dirs = np.broadcast_to(direction, origins.shape).copy()
    t = wp.empty(len(origins), dtype=float, device='cpu')
    face = wp.empty(len(origins), dtype=int, device='cpu')
    wp.launch(first_hit, len(origins), inputs=[atlas.mesh.id, wp.array(origins, dtype=wp.vec3, device='cpu'),
              wp.array(dirs, dtype=wp.vec3, device='cpu'), wp.inf], outputs=[t, face], device='cpu')
    return t.numpy(), face.numpy()


def _distances(points, normals, chord, spacing, charts, atlas, anchor, normal, hit_chart, limit):
    from scipy.spatial import cKDTree
    from scipy.sparse import csr_matrix, triu
    from scipy.sparse.csgraph import dijkstra
    m = len(points)
    dist, neighbours = cKDTree(points).query(points, k=range(1, min(GRAPH_NEIGHBOURS + 1, m) + 1))
    dist, neighbours = dist[:, 1:], neighbours[:, 1:]
    i = np.repeat(np.arange(m), neighbours.shape[1])
    j, dist = neighbours.ravel(), dist.ravel()
    count = int(atlas.chart.max()) + 1
    keep = ((dist <= GRAPH_REACH * np.maximum(spacing[i], spacing[j]))
            & (np.einsum('ij,ij->i', normals[i], normals[j]) > WALL_DOT)
            & np.isin(charts[i] * count + charts[j], atlas.chart_pairs))
    seeds = np.flatnonzero((chord <= 2 * spacing.max()) & (normals @ normal >= CONE_COS)
                           & np.isin(hit_chart * count + charts, atlas.chart_pairs))
    # Mutual neighbours keep the undirected graph within the per-texel neighbour budget.
    neighbours = csr_matrix((np.ones(keep.sum(), dtype=bool), (i[keep], j[keep])), shape=(m, m))
    i, j = triu(neighbours.multiply(neighbours.T), k=1).nonzero()
    dist = np.linalg.norm(points[i] - points[j], axis=1)
    graph = csr_matrix((np.r_[dist, chord[seeds]],
                        (np.r_[i, np.full(len(seeds), m)], np.r_[j, seeds])), shape=(m+1, m+1))
    g, pred = dijkstra(graph, directed=False, indices=m, limit=limit, return_predecessors=True)
    # Count ancestors by doubling the span of each jump. Unreachable nodes and the source root themselves.
    parent = np.where(pred >= 0, pred, np.arange(m+1))
    jump = parent
    depth = (pred >= 0).astype(int)
    while np.any(jump != jump[jump]):
        depth = depth + depth[jump]
        jump = jump[jump]
    order = np.argsort(depth)
    layers = np.split(order, np.cumsum(np.bincount(depth))[:-1])
    pos = np.vstack([points, anchor])
    norm = np.vstack([normals, normal])
    entry = np.arange(m+1)
    base = np.zeros(m+1)
    length = g.copy()
    for layer in layers[1:]:
        q = parent[layer]
        e = entry[q]
        bend = np.einsum('ij,ij->i', norm[layer], norm[e]) < CONE_COS
        bent, prev = layer[bend], q[bend]
        base[bent] = length[prev] + np.linalg.norm(pos[bent] - pos[prev], axis=1)
        e = np.where(bend, layer, e)
        entry[layer] = e
        length[layer] = np.minimum(g[layer], base[e] + np.linalg.norm(pos[layer] - pos[e], axis=1))
    return length[:m]


def project(mask, atlas):
    """Decals wrap across edges until the normal turns 120 degrees from the anchor.
    Projected 3D directions distort beyond about a quarter cylinder circumference.
    Set anchor if the bounds centre misses or hits the wrong part (a mug rim ring can hit the floor)."""
    mask = validate_mask(mask)
    axes = list(_AXES[mask['plane']])
    w = 3 - sum(axes)
    d = np.eye(3)[w] * (1 if mask['side'] == '+' else -1)
    xyz, normals = atlas.xyz.reshape(-1, 3), atlas.normal.reshape(-1, 3)
    live = atlas.area.ravel() > 0
    uv = xyz[:, axes].copy()
    if mask['projection'] == 'flat':
        facing = live & (normals @ d > 1e-6)
        if facing.any():
            t, _ = _rays(atlas, xyz[facing] + RAY_OFFSET * normals[facing], d)
            facing[facing] = np.isinf(t)
        return uv, facing

    anchor = np.asarray(mask['anchor'])
    origin = (abs(atlas.corners[:, w]).max() + 1) * d
    origin[axes] = anchor
    _, face = _rays(atlas, origin[None], -d)
    if face[0] < 0:
        raise ValueError(f"anchor {anchor.tolist()} misses the surface")
    tri = atlas.corners.reshape(-1, 3, 3)[face[0]]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    normal /= np.linalg.norm(normal)
    if normal @ d < 0:
        normal *= -1
    if normal @ d < EDGE_ON:
        raise ValueError("anchor is edge-on; move the anchor or use flat")
    a = origin - d * ((origin - tri[0]) @ normal / (normal @ d))
    u, v = (np.eye(3) - np.outer(normal, normal))[axes]
    u /= np.linalg.norm(u)
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    texel = texel_size(mask)
    radius = 0.
    for shape in mask['shapes']:
        lo, hi = shape_bounds(shape)
        grow = max(shape['edge'], texel)
        radius = max(radius, np.linalg.norm(np.maximum(anchor-lo+grow, hi-anchor+grow)))
    limit = GRAPH_LIMIT * radius
    delta = xyz - a
    chord = np.linalg.norm(delta, axis=1)
    ball = live & (chord <= limit) & (normals @ normal > FACING_DOT)
    reached = np.zeros_like(live)
    if ball.any():
        length = _distances(xyz[ball], normals[ball], chord[ball], np.sqrt(atlas.area.ravel()[ball]),
                            atlas.chart[atlas.face.ravel()[ball]], atlas, a, normal, atlas.chart[face[0]], limit)
        finite = np.isfinite(length)
        reached[ball] = finite
        q = delta[reached] @ np.stack([u, v], axis=1)
        mag = np.linalg.norm(q, axis=1, keepdims=True)
        uv[reached] = anchor + length[finite, None] * np.divide(q, mag, out=np.zeros_like(q), where=mag >= 1e-12)
    return uv, reached


def rasterize(mask, atlas):
    """Initial dirt level (n, n) of a shape mask on a TexelAtlas: background on live texels, shapes where projected."""
    mask = validate_mask(mask)
    uv, reached = project(mask, atlas)
    result = np.where(atlas.area > 0, mask['background'], 0.).astype(np.float32)
    result.ravel()[reached] = levels(mask, uv[reached], texel_size(mask))
    return result


# ------------------------------------------------------------------ variants for generated tasks
def _draw(rng, value):
    """A number from a value or a [lo, hi] range (integers stay integers)."""
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        lo, hi = value
        return rng.randint(lo, hi) if isinstance(lo, int) and isinstance(hi, int) else rng.uniform(lo, hi)
    return value


def sample(variant, bounds, seed=0, plane='xy', projection='surface', side='+'):
    """A concrete shape mask from a variant: {kind, count?, <field>: value or [lo, hi], ...} placed at random inside
    `bounds` [[u0, v0], [u1, v1]] of the plane. Besides the shape fields a variant may give `length` and `bends`
    (streak), `sides` (polygon) and `spread` (scatter: side of the square the dots fall in, default the bounds). The
    same variant, bounds and seed give the same mask."""
    rng = random.Random(seed)
    kind = variant['kind']
    (u0, v0), (u1, v1) = bounds
    shapes = []
    if kind == 'scatter':
        spread = variant.get('spread')
        if spread is not None:
            half = min(float(_draw(rng, spread)) / 2, (u1 - u0) / 2, (v1 - v0) / 2)
            cu, cv = rng.uniform(u0 + half, u1 - half), rng.uniform(v0 + half, v1 - half)
            area = [[cu - half, cv - half], [cu + half, cv + half]]
        else:
            area = [[u0, v0], [u1, v1]]
        shapes = [{'kind': 'scatter', 'level': float(_draw(rng, variant.get('level', 1.))),
                   'edge': float(_draw(rng, variant.get('edge', 0.))), 'bounds': area,
                   'count': int(_draw(rng, variant['count'])), 'radius': float(_draw(rng, variant['radius'])),
                   'seed': rng.randrange(2 ** 31)}]
        return validate_mask({'shapes': shapes, 'plane': plane, 'projection': projection, 'side': side})
    for _ in range(int(_draw(rng, variant.get('count', 1)))):
        radius = float(_draw(rng, variant['radius'])) if 'radius' in variant else 0.
        if kind in ('rect', 'ellipse'):
            dims = [float(_draw(rng, d)) for d in variant['size' if kind == 'rect' else 'radii']]
            size = max(dims) / (2 if kind == 'rect' else 1)
        elif kind == 'streak':
            length = float(_draw(rng, variant['length']))
            size = 0.
        else:
            size = radius
        margin_u, margin_v = min(size, (u1 - u0) / 2.01), min(size, (v1 - v0) / 2.01)
        center = [rng.uniform(u0 + margin_u, u1 - margin_u), rng.uniform(v0 + margin_v, v1 - margin_v)]
        shape = {'kind': kind, 'level': float(_draw(rng, variant.get('level', 1.))),
                 'edge': float(_draw(rng, variant.get('edge', 0.)))}
        if kind in ('disc', 'ring', 'blob'):
            shape.update(center=center, radius=radius)
            if kind == 'ring':
                shape['width'] = min(float(_draw(rng, variant['width'])), shape['radius'])
            if kind == 'blob':
                shape.update(roughness=float(_draw(rng, variant.get('roughness', .35))),
                             lobes=int(_draw(rng, variant.get('lobes', 5))), seed=rng.randrange(2 ** 31))
        elif kind in ('rect', 'ellipse'):
            shape.update(center=center, angle=float(_draw(rng, variant.get('angle', [0., math.pi]))))
            shape['size' if kind == 'rect' else 'radii'] = dims
        elif kind == 'streak':
            bends = int(_draw(rng, variant.get('bends', 0)))
            heading, step = rng.uniform(0, 2 * math.pi), length / (bends + 1)
            pts = [center]
            for _ in range(bends + 1):
                heading += rng.uniform(-.6, .6)
                u = min(max(pts[-1][0] + step * math.cos(heading), u0), u1)
                v = min(max(pts[-1][1] + step * math.sin(heading), v0), v1)
                pts.append([u, v])
            shape.update(points=pts, width=float(_draw(rng, variant['width'])))
        elif kind == 'polygon':
            sides = int(_draw(rng, variant.get('sides', [3, 7])))
            angles = sorted(rng.uniform(0, 2 * math.pi) for _ in range(sides))
            shape['points'] = [[center[0] + radius * rng.uniform(.6, 1) * math.cos(a),
                                center[1] + radius * rng.uniform(.6, 1) * math.sin(a)] for a in angles]
        else:
            raise ValueError(f'stain variant: unknown kind {kind!r}')
        shapes.append(shape)
    return validate_mask({'shapes': shapes, 'plane': plane, 'projection': projection, 'side': side})


def coverage(mask, atlas, region=None):
    """Level-weighted stained area in square metres, optionally inside a local AABB."""
    area = atlas.area
    if region is not None:
        area = area * ((atlas.xyz >= region[0]) & (atlas.xyz <= region[1])).all(-1)
    return float((area * rasterize(mask, atlas)).sum())
