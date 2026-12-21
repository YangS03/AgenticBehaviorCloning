"""Punctures of a `backends.uipc.fabric.Fabric` (one hooped or punctureable cloth), plain NumPy.

A puncture parts the fibres: the mesh around the needle tip is rebuilt in the design plane so that a slit of `length`
runs through the tip along the fabric's local X (warp), and the vertex at the tip splits in two lips `gap` apart. No face
is removed: vertices are only added or slide along the fabric, so vertex indices stay valid. Unbroken fabric stays
between a slit and every other slit or open edge. The slit rests at its gap, so the fabric closes around the thread
instead of leaving a cut-out hole.
"""
import copy
import math

import numpy as np

from ars.world.assets.shapes.shell import open_edge_vertices
from ars.world.physics.effects.uipc.embroidery import closest_on_mesh, polyline_param

CLEARANCE = .6    # a slit lip moves at most this fraction of the way to the far edges of its side of the fan
SHOULDER = 1.5    # a slit has free fabric beside it up to this many half lengths


def slit_size(widest, contact, gap=None):
    """(length, gap) of the slit for the widest tool (needle or thread diameter) that keeps `contact` from the fabric on
    every side. The open slit is a lozenge; at the default gap its inscribed circle just clears the tool, so thread is
    held but not clamped. A wider gap needs 1.9 gaps of length to open without folding its neighbours."""
    clear = widest + 2. * contact
    gap = 1.08 * clear if gap is None else gap
    return max(2.65 * clear, 1.9 * gap), gap


def nearest_hole(fabric, design, radius):
    best = None
    for hole in fabric.holes:
        d = math.dist(hole['design'], design)
        if d <= radius and (best is None or d < best[1]):
            best = (hole, d)
    return best[0] if best else None


def slit_loops(fabric):
    """{hole id: vertex indices around its open slit}, in the winding of the faces that would fill it."""
    f, n = fabric.faces.astype(np.int64), len(fabric.x)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    free = ~np.isin(b * n + a, a * n + b)
    after = dict(zip(b[free].tolist(), a[free].tolist()))
    loops = {}
    for hole in fabric.holes:
        start = hole['lips'][0]
        loop, v = [start], after[start]
        while v != start:
            loop.append(v)
            v = after[v]
        loops[hole['id']] = loop
    return loops


def pierce(fabric, face, bary, gap, opening, length, axis=(1., 0.)):
    """Part the fibres of the fabric at the point `bary` of `face` (current mesh): returns the new hole {id, design,
    lips, gap, length}. The slit runs `length` (world) along design `axis`; it rests `gap` wide and opens `opening` wide
    now. Where another slit or an open edge leaves less fabric than that, the slit shrinks (`gap` and `length` of the
    hole record what it got)."""
    hit = bary @ fabric.design[fabric.faces[face]]
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    best = None
    for part in (1., .8, .65, .5, .35):
        for reuse in (.6, .3, .1):   # how far (in half lengths) existing vertices slide to become part of the slit
            slit = _Slit(fabric, hit, axis, part * length, reuse)
            if slit.open(gap, opening) and (best is None or part * slit.quality > best[0]):
                best = (part * slit.quality, slit)
        if best is not None and best[1].quality > .6:
            break
    if best is None:
        raise ValueError('no room for a slit at the puncture')
    return best[1].apply()


class _Slit:
    """A slit through `hit` tried on a copy of the fabric."""

    def __init__(self, fabric, hit, axis, length, reuse):
        self.fabric, self.hit, self.axis, self.length = fabric, hit, axis, length
        self.side = np.array([-axis[1], axis[0]])
        self.half = .5 * length / fabric.scale
        self.reuse = reuse * self.half
        self.mesh = copy.copy(fabric)
        self.mesh.faces = fabric.faces.copy()
        self.free = ~(fabric.clamped | open_edge_vertices(fabric.faces, len(fabric.x)))
        self.surface = np.pad(fabric.design, ((0, 0), (0, 1)))

    def open(self, gap, opening):
        """Build the slit; False when the fabric around the hit has no room for it."""
        h, a, s = self.half, self.axis, self.side
        points = [self.hit, self.hit + h * a, self.hit - h * a, self.hit + SHOULDER * h * s, self.hit - SHOULDER * h * s]
        placed = []
        for point in points:
            v = self._place(point, placed)
            if v is None:
                return False
            placed.append(v)
        if not self._clear(placed):
            return False
        self._improve()
        return self._split(placed[0], placed[1:3], gap, opening)

    def _surface(self, point):
        """x, v and rest of the design point on the fabric as it was."""
        face, bary, _ = closest_on_mesh([*point, 0.], self.surface, self.fabric.faces)
        corners = self.fabric.faces[face]
        return [bary @ getattr(self.fabric, name)[corners] for name in ('x', 'v', 'rest')]

    def _move(self, v, point):
        """Slide vertex `v` along the fabric; False when a face would fold."""
        mesh = self.mesh
        corners = mesh.design[mesh.faces[(mesh.faces == v).any(axis=1)]]
        corners[(corners == mesh.design[v]).all(axis=2)] = point
        if _double_area(corners).min() <= 1e-3 * self.half ** 2:
            return False
        for name, value in zip(('design', 'x', 'v', 'rest'), (point, *self._surface(point))):
            array = getattr(mesh, name).copy()
            array[v] = value
            setattr(mesh, name, array)
        return True

    def _place(self, point, placed):
        """Index of the vertex now at `point`: a near free one slides there, else a new one is inserted."""
        mesh = self.mesh
        distance = np.linalg.norm(mesh.design - point, axis=1)
        distance[:len(self.free)][~self.free] = np.inf
        distance[placed] = np.inf
        v = int(np.argmin(distance))
        if distance[v] < self.reuse and self._move(v, point):
            return v
        face, _, away = closest_on_mesh([*point, 0.], np.pad(mesh.design, ((0, 0), (0, 1))), mesh.faces)
        if away > 1e-9:
            return None   # beyond the edge of the fabric
        v = len(mesh.x)
        for name, value in zip(('design', 'x', 'v', 'rest'), (point, *self._surface(point))):
            setattr(mesh, name, np.vstack([getattr(mesh, name), value]))
        mesh.clamped, mesh.boundary = np.append(mesh.clamped, False), np.append(mesh.boundary, False)
        a, b, c = mesh.faces[face]
        mesh.faces = np.vstack([mesh.faces, [(b, c, v), (c, a, v)]]).astype(np.int32)
        mesh.faces[face] = a, b, v
        self._improve()
        return v

    def _clear(self, placed):
        """Slide every other vertex out of the lozenge ends-shoulders; False when one cannot leave it."""
        mesh = self.mesh
        offset = mesh.design - self.hit
        level = np.abs(offset @ self.axis) / self.half + np.abs(offset @ self.side) / (SHOULDER * self.half)
        level[placed] = np.inf
        for v in np.flatnonzero(level < 1.):
            if v < len(self.free) and not self.free[v] or level[v] < 1e-6:
                return False
            if not self._move(v, self.hit + 1.1 * offset[v] / level[v]):
                return False
        return True

    def _improve(self):
        """Flip edges near the hit until they are locally Delaunay (the open edges stay)."""
        mesh, design = self.mesh, self.mesh.design
        near = np.flatnonzero(np.linalg.norm(design[mesh.faces].mean(axis=1) - self.hit, axis=1)
                              < 4. * SHOULDER * self.half)
        faces = {int(f): [int(i) for i in mesh.faces[f]] for f in near}
        owner = {(t[k], t[(k + 1) % 3]): f for f, t in faces.items() for k in range(3)}
        queue = list(owner)
        while queue:
            a, b = queue.pop()
            f, g = owner.get((a, b)), owner.get((b, a))
            if f is None or g is None:
                continue
            c, d = (next(i for i in faces[t] if i != a and i != b) for t in (f, g))
            if not _in_circle(design[a], design[b], design[c], design[d]):
                continue
            new = np.array([(a, d, c), (d, b, c)])
            if _double_area(design[new]).min() <= 1e-9 * self.half ** 2:
                continue
            for edge in ((a, b), (b, a)):
                del owner[edge]
            for t, tri in ((f, [a, d, c]), (g, [d, b, c])):
                faces[t] = tri
                mesh.faces[t] = tri
                owner.update({(tri[k], tri[(k + 1) % 3]): t for k in range(3)})
            queue += [(a, d), (d, b), (b, c), (c, a)]

    def _split(self, v, ends, gap, opening):
        mesh, side, scale = self.mesh, self.side, self.fabric.scale
        star = np.flatnonzero((mesh.faces == v).any(axis=1))
        if not np.isin(ends, mesh.faces[star]).all():
            return False
        upper = (mesh.design[mesh.faces[star]].mean(axis=1) - self.hit) @ side > 0.
        room = []
        for mask in (upper, ~upper):
            far = [mesh.design[[i for i in mesh.faces[f] if i != v]] for f in star[mask]]
            room.append(CLEARANCE * scale * min(polyline_param(edge, self.hit)[0] for edge in far))
        twin = len(mesh.x)
        for name in ('design', 'x', 'v', 'rest'):
            array = getattr(mesh, name)
            setattr(mesh, name, np.vstack([array, array[v]]))
        mesh.clamped, mesh.boundary = np.append(mesh.clamped, False), np.append(mesh.boundary, False)
        centres = mesh.x[mesh.faces[star]].mean(axis=1)
        current_side = centres[upper].mean(axis=0) - centres[~upper].mean(axis=0)
        current_side /= np.linalg.norm(current_side)
        for f in star[~upper]:
            mesh.faces[f][mesh.faces[f] == v] = twin
        opened, self.gap = mesh.design.copy(), 0.
        for lip, sign, r in zip((v, twin), (1., -1.), room):
            rest, now = min(.5 * gap, r), min(.5 * opening, r)
            mesh.rest[lip] += sign * rest * (mesh.axes @ side)
            mesh.x[lip] += sign * now * current_side
            opened[lip] += sign * now / scale * side
            self.gap += rest
        self.lips = [v, twin]
        corners = opened[mesh.faces[np.linalg.norm(opened[mesh.faces].mean(axis=1) - self.hit, axis=1) < 3. * self.half]]
        heights = _double_area(corners) / np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
        # 1 for a slit as wide as asked for whose faces are all at least a quarter of the gap high.
        self.quality = min(1., self.gap / gap, 4. * float(heights.min()) * scale / gap)
        return self.quality > 0.

    def apply(self):
        fabric = self.fabric
        for name, array in self.mesh.arrays().items():
            setattr(fabric, name, array)
        hole = dict(id=len(fabric.holes) + 1, design=[float(c) for c in self.hit], lips=self.lips, gap=float(self.gap),
                    length=float(self.length))
        fabric.holes.append(hole)
        return hole


def _double_area(corners):
    """Twice the signed areas of 2-D triangles [n, 3, 2]."""
    p, q = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]


def _in_circle(a, b, c, d):
    """Whether `d` lies inside the circle of the triangle a, b, c: the angles facing the edge a-b sum to over 180 deg."""
    ca, cb, da, db = a - c, b - c, a - d, b - d
    sin_c, sin_d = ca[0] * cb[1] - ca[1] * cb[0], db[0] * da[1] - db[1] * da[0]
    value = sin_c * (da @ db) + (ca @ cb) * sin_d
    return value < -1e-9 * math.sqrt((ca @ ca) * (cb @ cb) * (da @ da) * (db @ db))
