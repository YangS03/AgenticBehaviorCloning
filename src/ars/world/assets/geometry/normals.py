"""Crease-angle vertex normals for triangle meshes whose files carry none.

A mesh file without vertex normals (OBJ without ``vn``, STL, PLY/OFF without normals, glTF without ``NORMAL``)
leaves them to its loader, and averaging every face around a shared vertex bends the normal at a sharp corner
(a lathe profile's 90 degree rim) far from both faces: the surface shades as mush, and refraction turns glass
chrome or black. ``crease_normals`` smooths faces that meet at a vertex only when their normals are within
``angle_deg`` and splits the vertex otherwise. Pure numpy and deterministic: the same input gives the same bytes.
"""
import math

CREASE_DEG = 30.  # degrees; the usual auto-smooth default (Blender, glTF exporters)


def _faces(vertices, faces):
    import numpy as np
    p = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    cross = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    unit = np.divide(cross, length, out=np.zeros_like(cross), where=length > 0)
    return p, f, cross, unit


def _corner_angles(p, f):
    import numpy as np
    angle = np.empty(f.shape)
    for k in range(3):
        u, w = p[f[:, (k + 1) % 3]] - p[f[:, k]], p[f[:, (k + 2) % 3]] - p[f[:, k]]
        angle[:, k] = np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.einsum('ij,ij->i', u, w))
    return angle


def _row_ids(rows):
    """Dense ids of equal rows, numbered in lexicographic row order (deterministic), and one row index per id."""
    import numpy as np
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    new = np.r_[True, (ordered[1:] != ordered[:-1]).any(axis=1)]
    ids = np.empty(len(rows), dtype=np.int64)
    ids[order] = np.cumsum(new) - 1
    return ids, order[new]


def _unit(v):
    import numpy as np
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-300)


def _vertex_mean(f, per_corner, count):
    import numpy as np
    out = np.zeros((count, 3))
    for axis in range(3):
        out[:, axis] = np.bincount(f.reshape(-1), weights=per_corner[..., axis].reshape(-1), minlength=count)
    return _unit(out)


def crease_normals(vertices, faces, angle_deg=CREASE_DEG, *, weld=True, normals=None):
    """Split ``vertices`` [n, 3] at the creases of ``faces`` [m, 3]; returns ``(source, faces, normals)``.

    ``source`` (int64 [k]) is the source vertex of each output vertex, so ``vertices[source]`` and per-vertex data
    such as UVs (``uvs[source]``) follow it; ``faces`` (int64 [m, 3]) index the output; ``normals`` (float64 [k, 3])
    are unit length. An edge is a crease when its two faces' normals differ by more than ``angle_deg`` (0 gives
    flat shading; 0.1 degree of slack keeps a 12-sided tube, whose faces meet at 30.06 degrees, smooth). Around each
    vertex (``weld``: each exact position, so copies at UV seams or in a triangle soup count as one) the faces that
    connect through edges that are not creases form one smoothing group, shaded with their corner-angle weighted
    mean normal. With ``normals`` [n, 3], vertices without a crease keep those normals unchanged. One output vertex
    per (source vertex, group), ordered by source vertex; unreferenced vertices are dropped. A vertex whose faces
    all have zero area gets +Z. Counter-clockwise winding faces outward."""
    import numpy as np
    p, f, _, unit = _faces(vertices, faces)
    if not len(f):
        return np.zeros(0, dtype=np.int64), f.copy(), np.zeros((0, 3))
    vert = f.reshape(-1)
    position = _row_ids(p)[0][vert] if weld else vert  # per corner
    count = int(position.max()) + 1
    face = np.repeat(np.arange(len(f)), 3)
    weight = unit[face] * _corner_angles(p, f).reshape(-1, 1)
    sums = lambda labels, size: np.stack([np.bincount(labels, weights=weight[:, axis], minlength=size)
                                          for axis in range(3)], axis=1)
    mean = sums(position, count)
    first = np.full(count, len(vert))
    np.minimum.at(first, position, np.arange(len(vert)))
    group = first[position]  # smoothing group label: a corner index (here the position's first corner)
    limit = math.radians(angle_deg + .1)
    # Only a position with a face more than half the angle from its mean can hold a crease.
    suspect = (np.bincount(position, weights=np.einsum('ij,ij->i', unit[face], _unit(mean)[position])
                           < math.cos(limit / 2.), minlength=count) > 0)[position]
    if suspect.any():
        # Half-edges keyed by their end positions; two faces sharing an edge that is not a crease join their corners.
        lo, hi = np.arange(3 * len(f)), (np.arange(3 * len(f)) + 1 - 3 * (np.arange(3 * len(f)) % 3 == 2))
        swap = position[lo] > position[hi]
        lo, hi = np.where(swap, hi, lo), np.where(swap, lo, hi)
        edge = (position[lo] != position[hi]) & (suspect[lo] | suspect[hi])
        lo, hi = lo[edge], hi[edge]
        order = np.lexsort((position[hi], position[lo]))
        lo, hi = lo[order], hi[order]
        key = np.stack([position[lo], position[hi]], axis=1)
        same = np.flatnonzero((key[1:] == key[:-1]).all(axis=1))  # consecutive half-edges on one edge
        run = np.flatnonzero(np.r_[True, ~(key[1:] == key[:-1]).all(axis=1)])
        pairs = [(same, same + 1)]
        width = np.diff(np.r_[run, len(key)])
        for gap in range(2, int(width.max()) if len(width) else 0):  # non-manifold edges: every pair of faces
            k = np.flatnonzero(np.r_[(key[gap:] == key[:-gap]).all(axis=1)])
            pairs.append((k, k + gap))
        u = np.concatenate([a for a, _ in pairs]).astype(np.int64)
        v = np.concatenate([b for _, b in pairs]).astype(np.int64)
        smooth = np.einsum('ij,ij->i', unit[face[lo[u]]], unit[face[lo[v]]]) >= math.cos(limit)
        u, v = u[smooth], v[smooth]
        a, b = np.r_[lo[u], hi[u]], np.r_[lo[v], hi[v]]
        a, b = a[suspect[a]], b[suspect[a]]
        group = np.where(suspect, np.arange(len(vert)), group)
        while True:  # connected corners: hook to the smaller label, then jump pointers until stable
            low = np.minimum(group[a], group[b])
            hooked = group.copy()
            np.minimum.at(hooked, group[a], low)
            np.minimum.at(hooked, group[b], low)
            hooked = hooked[hooked]
            if np.array_equal(hooked, group):
                break
            group = hooked
        group = group[group]
    pairs = np.stack([position, group], axis=1)
    groups = np.bincount(pairs[_row_ids(pairs)[1], 0], minlength=count)  # smoothing groups per position
    creased = groups[position] > 1
    normal = _unit(sums(group, len(vert)))[group]
    normal[np.linalg.norm(normal, axis=1) <= .5] = (0., 0., 1.)  # every face around the vertex has zero area
    if normals is not None:
        normal[~creased] = np.asarray(normals, dtype=np.float64).reshape(-1, 3)[vert[~creased]]
    ids, rows = _row_ids(np.stack([vert, np.where(creased, group, -1)], axis=1))
    return vert[rows], ids.reshape(-1, 3), normal[rows] + 0.


def crease_lean(vertices, faces, normals, angle_deg=CREASE_DEG):
    """True when some face corner's normal leans more than half of ``angle_deg`` from its face. A vertex shared by
    two faces more than ``angle_deg`` apart always has such a corner, so False proves the mesh has no crease that its
    normals smooth over (cheap pre-check before ``derived_normals``/``crease_normals``)."""
    import numpy as np
    p, f, _, unit = _faces(vertices, faces)
    n = _unit(np.asarray(normals, dtype=np.float64).reshape(-1, 3))
    if not len(f):
        return False
    ok = unit.any(axis=1)
    cos = np.einsum('ikj,ij->ik', n[f[ok]], unit[ok])
    return bool((cos < math.cos(math.radians(angle_deg / 2.)) - 1e-9).any())


def derived_normals(vertices, faces, normals, *, tolerance_deg=.25, share=.95):
    """How a loader derived ``normals`` from the triangles, or None when they are authored.

    'index': absent, non-finite, or (for at least ``share`` of the used vertices, within ``tolerance_deg``) the mean of
    the faces sharing each vertex index, angle weighted (trimesh ``vertex_normals``) or area weighted. 'position':
    that mean averaged again over coincident positions (Newton's ``smooth_vertex_normals_by_position``, which its
    loader applies to glossy materials). Normals that are neither (split hard edges, custom normals) are authored and
    must be kept as they are. A mesh whose authored normals equal such a mean is indistinguishable and counts as
    derived."""
    import numpy as np
    if normals is None:
        return 'index'
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    p, f, cross, unit = _faces(vertices, faces)
    if len(n) != len(p) or not np.isfinite(n).all():
        return 'index'
    if not len(f):
        return None
    used = np.zeros(len(p), dtype=bool)
    used[f.reshape(-1)] = True
    n = _unit(n)[used]
    cos = math.cos(math.radians(tolerance_deg))
    matches = lambda candidate: np.mean(np.einsum('ij,ij->i', n, candidate[used]) >= cos) >= share
    angle = _corner_angles(p, f)
    if matches(_vertex_mean(f, unit[:, None, :] * angle[..., None], len(p))):
        return 'index'
    area = _vertex_mean(f, np.repeat(cross[:, None, :], 3, axis=1), len(p))
    if matches(area):
        return 'index'
    keys = _row_ids(np.round(p / 1e-6).astype(np.int64))[0]
    by_position = np.zeros((int(keys.max()) + 1, 3))
    for axis in range(3):
        by_position[:, axis] = np.bincount(keys, weights=area[:, axis], minlength=len(by_position))
    return 'position' if matches(_unit(by_position)[keys]) else None
