"""Smooth covers of soft volumes: the soft's surface triangles refined by Loop subdivision, blended with the plain
midpoint split by ``smoothing`` (base.contracts.scene.deformables.SoftCover), so a coarse simulation lattice draws as
a rounded fabric cover. Every cover vertex is a fixed weighted sum of the soft's particles (a sparse matrix built
once), written per frame by one sparse product on the device. Texture coordinates take the same weights of the
soft's rest coordinates (``base.contracts.render.scene.RenderScene.particle_covers``).

Loop's rules shrink convex parts a little inward: the cover lies within about a particle radius of the simulated
surface, which ``smoothing`` < 1 keeps small."""
import numpy as np
import warp as wp


def _level(faces, count, smoothing):
    """One refinement of ``faces`` over ``count`` vertices: (rows, cols, weights) of the new vertices' weights, the
    new vertex count and the new faces (old vertices first, then one per edge)."""
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    opposite = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    neighbours = [set() for _ in range(count)]
    for a, b in unique:
        neighbours[a].add(b)
        neighbours[b].add(a)
    b = float(smoothing)
    rows, cols, weights = [], [], []
    for i in np.unique(faces):
        ring = sorted(neighbours[i])
        k = len(ring)
        beta = 3. / 16. if k == 3 else 3. / (8. * k)
        rows += [i] * (k + 1)
        cols += [i, *ring]
        weights += [(1. - b) + b * (1. - k * beta), *([b * beta] * k)]
    sides = np.bincount(inverse, minlength=len(unique))
    order = np.argsort(inverse, kind='stable')
    first = np.cumsum(sides) - sides  # first (sorted) opposite vertex of each edge
    middle = (1. - b) * .5 + b * .375
    for e, (u, v) in enumerate(unique):
        vertex = count + e
        if sides[e] == 2:
            a, c = opposite[order[first[e]]], opposite[order[first[e] + 1]]
            rows += [vertex] * 4
            cols += [u, v, a, c]
            weights += [middle, middle, b * .125, b * .125]
        else:  # an open or non-manifold edge: its midpoint
            rows += [vertex] * 2
            cols += [u, v]
            weights += [.5, .5]
    m = count + inverse.reshape(3, -1)  # edge vertices of (ab, bc, ca) per face
    ab, bc, ca = m[0], m[1], m[2]
    a, bb, c = faces.T
    refined = np.concatenate([np.stack(t, axis=1) for t in ((a, ab, ca), (bb, bc, ab), (c, ca, bc), (ab, bc, ca))])
    return (np.asarray(rows), np.asarray(cols), np.asarray(weights)), count + len(unique), refined


def _compose(outer, inner, size):
    """(rows, cols, weights) of outer @ inner, with ``inner`` given per row (CSR: offsets, cols, weights)."""
    rows, cols, weights = outer
    offsets, inner_cols, inner_weights = inner
    lengths = offsets[cols + 1] - offsets[cols]
    starts = np.repeat(offsets[cols], lengths) + (np.arange(lengths.sum()) - np.repeat(np.cumsum(lengths) - lengths, lengths))
    r, c, w = np.repeat(rows, lengths), inner_cols[starts], np.repeat(weights, lengths) * inner_weights[starts]
    key, summed = np.unique(r * size + c, return_inverse=True)
    total = np.zeros(len(key))
    np.add.at(total, summed.ravel(), w)
    return key // size, key % size, total


def _csr(rows, cols, weights, count):
    order = np.lexsort((cols, rows))
    rows, cols, weights = rows[order], cols[order], weights[order]
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.add.at(offsets, rows + 1, 1)
    return np.cumsum(offsets), cols, weights


def cover_topology(faces, count, subdivisions, smoothing):
    """(offsets int64 [k + 1], columns int64, weights float64, triangles int64 [m, 3]): cover vertex i is the sum of
    weights[offsets[i]:offsets[i+1]] times the particles columns[...] (indices local to the soft's span of ``count``
    particles); ``triangles`` index the k cover vertices."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    used = np.unique(faces)
    local = np.full(count, -1, dtype=np.int64)
    local[used] = np.arange(len(used))
    matrix = _csr(np.arange(len(used)), used, np.ones(len(used)), len(used))
    faces, n = local[faces], len(used)
    for _ in range(int(subdivisions)):
        level, n, faces = _level(faces, n, smoothing)
        matrix = _csr(*_compose(level, matrix, count), n)
    return (*matrix, faces)


@wp.kernel
def _cover(q: wp.array(dtype=wp.vec3), start: int, offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
           weights: wp.array(dtype=wp.float32), dest: int, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    x = wp.vec3()
    for k in range(offsets[i], offsets[i + 1]):
        x += weights[k] * q[start + columns[k]]
    out[dest + i] = x


class CoverJob:
    """Writes one cover: ``start`` the soft's first particle, ``dest`` its first vertex in the renderer's buffer."""

    def __init__(self, topology, start, dest, device):
        offsets, columns, weights, _ = topology
        self.start, self.dest, self.count = start, dest, len(offsets) - 1
        self.offsets = wp.array(offsets.astype(np.int32), dtype=wp.int32, device=device)
        self.columns = wp.array(columns.astype(np.int32), dtype=wp.int32, device=device)
        self.weights = wp.array(weights.astype(np.float32), dtype=wp.float32, device=device)

    def write(self, particle_q, out):
        wp.launch(_cover, dim=self.count, inputs=[particle_q, self.start, self.offsets, self.columns, self.weights,
                  self.dest, out], device=out.device)


def cover_uv(topology, uv):
    """The cover's texture coordinates from the soft's per-particle ones."""
    offsets, columns, weights, _ = topology
    rows = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    out = np.zeros((len(offsets) - 1, 2))
    np.add.at(out, rows, weights[:, None] * np.asarray(uv, dtype=np.float64)[columns])
    return out
