# SPDX-License-Identifier: Apache-2.0
"""Mesh-surface and slab geometry (pure numpy, no engine imports)."""
from __future__ import annotations
import math

import numpy as np

def grid_surface(size: tuple[float, float], cells: tuple[int, int], *,
                 triangulation: str = "default") -> tuple[np.ndarray, np.ndarray]:
    """Row-major XY grid; triangulation: default (one-way diagonal), alternating (checkerboard), or union_jack (4 tris/cell)."""
    length, width = map(float, size[:2])
    columns, rows = map(int, cells[:2])
    if min(columns, rows) < 1:
        raise ValueError(f"grid needs at least one cell per side, got {cells}")
    if triangulation not in ("default", "alternating", "union_jack"):
        raise ValueError(f"unknown grid triangulation: {triangulation!r}")
    stride = columns + 1
    points = np.zeros((rows+1, stride, 3))
    points[:, :, 0] = np.linspace(0, length, stride)
    points[:, :, 1] = np.linspace(0, width, rows+1)[:, None]
    grid = np.arange(points.shape[0] * stride, dtype=np.int64).reshape(-1, stride)[:-1, :-1]
    if triangulation == "default":
        origins = grid.reshape(-1, 1)
        triangles = np.vstack((origins + [0, 1, stride+1], origins + [0, stride+1, stride]))
        return points.reshape(-1, 3), triangles
    if triangulation == "alternating":
        even = ((np.arange(rows)[:, None] + np.arange(columns)[None, :]) % 2) == 0
        e = grid[even].reshape(-1, 1)
        o = grid[~even].reshape(-1, 1)
        parts = [p for p in (e + [0, 1, stride+1], e + [0, stride+1, stride],
                             o + [0, 1, stride], o + [1, stride+1, stride]) if len(p)]
        return points.reshape(-1, 3), np.vstack(parts)
    # union_jack: cell centres split each quad into 4 CCW (+Z) triangles supporting both 0/90 and +/-45 deg creases.
    centers = np.zeros((rows, columns, 3))
    centers[:, :, 0] = (np.arange(columns) + 0.5) * (length / columns)
    centers[:, :, 1] = (np.arange(rows)[:, None] + 0.5) * (width / rows)
    base = points.reshape(-1, 3)
    c_idx = (len(base) + np.arange(rows * columns, dtype=np.int64)).reshape(-1, 1)
    a = grid.reshape(-1, 1)
    triangles = np.vstack((
        np.hstack((a, a + 1, c_idx)),
        np.hstack((a + 1, a + stride + 1, c_idx)),
        np.hstack((a + stride + 1, a + stride, c_idx)),
        np.hstack((a + stride, a, c_idx)),
    ))
    return np.vstack((base, centers.reshape(-1, 3))), triangles


def disk_mesh(radius, edge):
    """Equilateral triangulation of a disk of `radius` in the XY plane about the origin: vertices [n, 3], faces [m, 3]."""
    dy = edge * math.sqrt(3) / 2.
    nx, ny = int(math.ceil(2 * radius / edge)) + 4, int(math.ceil(2 * radius / dy)) + 4
    points, grid = [], {}
    for j in range(-ny // 2, ny // 2 + 1):
        for i in range(-nx // 2, nx // 2 + 1):
            x, y = i * edge + (edge / 2 if j % 2 else 0.), j * dy
            if x * x + y * y <= (radius + .35 * edge) ** 2:
                grid[i, j] = len(points)
                points.append((x, y, 0.))
    faces = []
    for (i, j), v in grid.items():
        a, b, c = ((i + 1, j), (i, j + 1), (i - 1, j + 1)) if j % 2 == 0 else ((i + 1, j), (i + 1, j + 1), (i, j + 1))
        if a in grid and b in grid:
            faces.append((v, grid[a], grid[b]))
        if b in grid and c in grid:
            faces.append((v, grid[b], grid[c]))
    faces = np.asarray(faces, dtype=np.int64)
    used = np.unique(faces)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    vertices, faces = np.asarray(points, dtype=np.float64)[used], remap[faces].astype(np.int32)
    rim = open_edge_vertices(faces, len(vertices))   # onto the circle: a round hoop edge
    vertices[rim, :2] *= radius / np.linalg.norm(vertices[rim, :2], axis=1)[:, None]
    return vertices, faces


def open_edge_vertices(faces, count):
    """Mask of the vertices on an open (boundary) edge."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    mask = np.zeros(count, dtype=bool)
    mask[unique[counts == 1].ravel()] = True
    return mask


def surface_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit vertex normals from oriented face areas, using +Z for a vanishing sum."""
    points = np.asarray(vertices, dtype=np.float64)
    indices = np.asarray(faces, dtype=np.int64)
    a, b, c = (points[indices[:, corner]] for corner in range(3))
    areas = np.cross(b-a, c-a)
    result = np.zeros_like(points)
    for incident in indices[:, :3].T:
        np.add.at(result, incident, areas)
    magnitude = np.linalg.norm(result, axis=1, keepdims=True)
    usable = ~(magnitude < 1e-12)
    np.divide(result, magnitude, out=result, where=usable)
    result[~usable[:, 0]] = [0., 0., 1.]
    return result

def prism_slab(vertices: np.ndarray, faces: np.ndarray, thickness: float, *,
               normals: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Extrude both sides of the mid-surface and split each prism by sorted vertex IDs."""
    depth = float(thickness)
    if not depth > 0:
        raise ValueError(f"slab thickness must be positive, got {depth}")
    middle = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    sides = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1).reshape(-1, 2)
    counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)[1]
    peak = counts.max()
    if peak > 2:
        offenders = np.count_nonzero(counts > 2)
        raise ValueError(f"surface is not two-manifold: {offenders} edges are shared by more than two "
                         f"triangles (worst is {peak}). A slab built on one would not conform.")

    direction = surface_normals(middle, triangles) if normals is None else np.asarray(normals, dtype=np.float64)
    shift = direction * (depth / 2)
    points = np.vstack((middle-shift, middle+shift))
    lower = np.sort(triangles, axis=1)
    upper = lower + len(middle)
    prisms = np.column_stack((lower, upper))
    corners = ((0, 1, 2, 5), (0, 1, 5, 4), (0, 4, 5, 3))
    elements = np.concatenate([prisms[:, order] for order in corners])

    positions = points[elements]
    signed = np.linalg.det(positions[:, 1:] - positions[:, :1]) / 6
    collapsed = np.count_nonzero(np.abs(signed) <= 1e-18)
    if collapsed:
        raise ValueError(f"{collapsed} of {len(elements)} tets came out with no volume: the offset by "
                         f"{depth * 1000:.2f} mm collapsed the surface somewhere. Try a thinner slab or smoother normals.")
    negative = signed < 0
    elements[negative, 2:] = elements[negative, 2:][:, ::-1]
    return points, elements


def cloth_surface(cloth) -> tuple[np.ndarray, np.ndarray]:
    """Mid-surface ``(vertices, faces)`` of a ClothGrid, UipcCloth or Bag in its local frame: its imported surface, a disk
    (``radius``) or the regular grid."""
    from ars.base.contracts.scene.bags import Bag
    if isinstance(cloth, Bag):
        from ars.world.assets.shapes.bags import cut
        vertices, faces = cut(cloth)[:2]
        return vertices-cloth.position, faces
    if cloth.surface is not None:
        from ars.world.assets.geometry.mesh import read_surface
        return read_surface(cloth.surface)
    if getattr(cloth, 'radius', None) is not None:
        return disk_mesh(cloth.radius, cloth.edge)
    return grid_surface(cloth.size, cloth.cells, triangulation=getattr(cloth, 'triangulation', 'default'))


def surface_spacing(vertices, faces):
    """Largest triangle edge, in metres, for mesh-cloth pad resolution."""
    import numpy as np
    corners = np.asarray(vertices)[faces]
    return float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max())


def flat_layout(vertices, faces):
    """2D coordinates [m] of a surface unfolded triangle by triangle across shared edges, keeping each triangle's
    edge lengths: exact for developable surfaces (a flat or folded sheet), approximate otherwise."""
    from collections import deque
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    uv = np.full((len(vertices), 2), np.nan)
    neighbours = {}
    for f, tri in enumerate(faces):
        for k in range(3):
            neighbours.setdefault(frozenset((tri[k], tri[(k+1) % 3])), []).append(f)
    done = np.zeros(len(faces), bool)
    shift = 0.

    def third(f):
        tri = faces[f]
        k = next(k for k in range(3) if np.isnan(uv[tri[k], 0]))
        a, b, r = tri[(k+1) % 3], tri[(k+2) % 3], tri[k]  # (a, b, r) keeps the face's winding
        d = uv[b]-uv[a]; length = np.linalg.norm(d)
        la, lb = np.linalg.norm(vertices[r]-vertices[a]), np.linalg.norm(vertices[r]-vertices[b])
        x = (la*la-lb*lb+length*length)/(2*length)
        y = np.sqrt(max(la*la-x*x, 0.))
        e = d/length
        uv[r] = uv[a]+x*e+y*np.array([-e[1], e[0]])  # left of a->b: counter-clockwise like the seed
    for seed in range(len(faces)):
        if done[seed]:
            continue
        a, b, c = faces[seed]
        if not np.isnan(uv[[a, b, c], 0]).all():
            done[seed] = True
            continue
        uv[a] = (shift, 0.); uv[b] = (shift+np.linalg.norm(vertices[b]-vertices[a]), 0.)
        third(seed); done[seed] = True
        queue = deque([seed])
        while queue:
            f = queue.popleft(); tri = faces[f]
            for k in range(3):
                for g in neighbours[frozenset((tri[k], tri[(k+1) % 3]))]:
                    if not done[g]:
                        done[g] = True
                        if np.isnan(uv[faces[g], 0]).any():
                            third(g)
                        queue.append(g)
        shift = np.nanmax(uv[:, 0])+.01
    return uv-np.nanmin(uv, axis=0)
