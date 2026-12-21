"""Hand-embroidery geometry for the libuipc cloth (world.physics.backends.uipc.cloth), plain NumPy so it runs and is tested on CPU.

* Needle, knot and thread-tube meshes, and the closest point of a point on a triangle mesh.
* `thread_passes`: the holes a thread runs through now, in order; `stitch_record`: the stitches these passes make
  (front stitch = up then down; tautness = hole-to-hole chord over the thread length between them).
"""
import math

import numpy as np

from ars.base.contracts.scene.stitches import STITCH_METRICS


# ---------------------------------------------------------------- meshes
def needle_mesh(length, diameter):
    """Tapered hexagonal needle: eye pole at the origin (vertex 0), tip pole at +Z `length` (vertex 1); (vertices,
    tetrahedra fanned from an interior point)."""
    r = diameter / 2
    rings = ((min(.1 * length, 1e-3), r), (length * .75, r), (length * .92, r * .42))
    points = [(0., 0., 0.), (0., 0., length)]
    for z, radius in rings:
        points += [(radius * math.cos(k * math.pi / 3), radius * math.sin(k * math.pi / 3), z) for k in range(6)]
    return _fan(np.asarray(points, dtype=np.float64))


def knot_mesh(diameter):
    """Flat bicone stopper knot about the origin, axis Z, top pole vertex 0 at +Z (where the thread ends)."""
    r = diameter / 2
    points = [(0., 0., .55 * r), (0., 0., -.55 * r)]
    points += [(r * math.cos(k * math.pi / 4), r * math.sin(k * math.pi / 4), 0.) for k in range(8)]
    return _fan(np.asarray(points, dtype=np.float64))


def _fan(points):
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    inside = points.mean(axis=0)
    vertices = np.vstack([points, inside])
    tets = []
    for tri in hull.simplices:
        a, b, c = points[tri]
        if np.dot(np.cross(b - a, c - a), inside - a) < 0:
            tri = tri[[0, 2, 1]]
        tets.append((*tri, len(points)))
    return vertices, np.asarray(tets, dtype=np.int32)


def hull_faces(points):
    """Outward triangles of the convex hull of `points` (render surfaces of needles and knots)."""
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    centre = points.mean(axis=0)
    faces = []
    for tri in hull.simplices:
        a, b, c = points[tri]
        faces.append(tri if np.dot(np.cross(b - a, c - a), a - centre) > 0 else tri[[0, 2, 1]])
    return np.asarray(faces, dtype=np.int32)


def tube_faces(count, sides):
    """Outward triangles of a tube of `sides` around a polyline of `count` points (tube_vertices order), no caps."""
    faces = []
    for i in range(count - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            faces += [(a, b, a + sides), (b, b + sides, a + sides)]
    return np.asarray(faces, dtype=np.int32)


def tube_vertices(points, radius, sides):
    """Ring vertices [count·sides, 3] of a tube around `points`, frames parallel-transported along the line."""
    points = np.asarray(points, dtype=np.float64)
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    reference = np.array([0., 0., 1.]) if abs(tangent[0, 2]) < .9 else np.array([1., 0., 0.])
    normal = np.cross(tangent[0], reference)
    normal /= np.linalg.norm(normal)
    angles = np.arange(sides) * 2 * math.pi / sides
    out = np.empty((len(points), sides, 3))
    for i, (p, t) in enumerate(zip(points, tangent)):
        normal = normal - np.dot(normal, t) * t
        length = np.linalg.norm(normal)
        if length < 1e-9:
            normal = np.cross(t, reference if abs(np.dot(t, reference)) < .9 else np.array([0., 1., 0.]))
            length = np.linalg.norm(normal)
        normal /= length
        binormal = np.cross(t, normal)
        out[i] = p + radius * (np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * binormal)
    return out.reshape(-1, 3)


def closest_on_mesh(point, vertices, faces):
    """(face index, barycentric (3,), distance) of the point of the triangle mesh closest to `point`."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    p = np.asarray(point, dtype=np.float64)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = np.einsum('ij,ij->i', ab, ap), np.einsum('ij,ij->i', ac, ap)
    bp, cp = p - b, p - c
    d3, d4 = np.einsum('ij,ij->i', ab, bp), np.einsum('ij,ij->i', ac, bp)
    d5, d6 = np.einsum('ij,ij->i', ab, cp), np.einsum('ij,ij->i', ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide='ignore', invalid='ignore'):
        denom = 1. / (va + vb + vc)
        v, w = vb * denom, vc * denom
        bary = np.stack([1 - v - w, v, w], axis=1)
        # Regions (Ericson, Real-Time Collision Detection 5.1.5).
        rules = [
            ((d1 <= 0) & (d2 <= 0), np.array([1., 0., 0.])),
            ((d3 >= 0) & (d4 <= d3), np.array([0., 1., 0.])),
            ((d6 >= 0) & (d5 <= d6), np.array([0., 0., 1.])),
        ]
        t = d1 / (d1 - d3)
        edge_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        bary[edge_ab] = np.stack([1 - t, t, 0 * t], axis=1)[edge_ab]
        t = d2 / (d2 - d6)
        edge_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        bary[edge_ac] = np.stack([1 - t, 0 * t, t], axis=1)[edge_ac]
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        edge_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        bary[edge_bc] = np.stack([0 * t, 1 - t, t], axis=1)[edge_bc]
        for mask, value in rules:
            bary[mask] = value
    bary = np.nan_to_num(bary)
    closest = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
    distance = np.linalg.norm(closest - p, axis=1)
    i = int(np.argmin(distance))
    return i, bary[i], float(distance[i])


# ---------------------------------------------------------------- stitches
def polyline_param(points, p):
    """(distance, arc length parameter) of the point of the 2-D or 3-D polyline closest to `p`."""
    points = np.asarray(points, dtype=np.float64)
    a, b = points[:-1], points[1:]
    ab = b - a
    lengths = np.linalg.norm(ab, axis=1)
    t = np.clip(np.einsum('ij,ij->i', np.asarray(p) - a, ab) / np.maximum(lengths ** 2, 1e-30), 0., 1.)
    closest = a + t[:, None] * ab
    distance = np.linalg.norm(closest - np.asarray(p), axis=1)
    i = int(np.argmin(distance))
    return float(distance[i]), float(np.concatenate([[0.], np.cumsum(lengths)])[i] + t[i] * lengths[i])


def thread_passes(thread, openings):
    """The holes the thread runs through now, in order from its free end to the needle: [{**opening, side, s}] with
    `side` 'down' where it runs front to back and 's' the arc length from the needle. `thread`: points from the needle
    eye to the free end; `openings`: dicts whose `loop` holds the points around a slit (slits.slit_loops, seen from the front).
    A thread that goes in and straight back out of a hole does not pass it."""
    thread = np.asarray(thread, dtype=np.float64)
    start, step = thread[:-1], np.diff(thread, axis=0)
    lengths = np.linalg.norm(step, axis=1)
    arc = np.concatenate([[0.], np.cumsum(lengths)])
    crossings = []
    for opening in openings:
        loop = np.asarray(opening['loop'])
        centre = loop.mean(axis=0)
        found = {}   # one crossing per segment and direction, also on an edge two triangles share
        for p, q in zip(loop, np.roll(loop, -1, axis=0)):
            # Moeller-Trumbore of every thread segment with the triangle (centre, p, q) of the opening.
            e1, e2 = p - centre, q - centre
            h = np.cross(step, e2)
            det = h @ e1
            with np.errstate(divide='ignore', invalid='ignore'):   # segments parallel to the triangle never hit
                o = start - centre
                u = np.einsum('ij,ij->i', o, h) / det
                k = np.cross(o, e1)
                v = np.einsum('ij,ij->i', step, k) / det
                t = k @ e2 / det
                hit = (u >= 0) & (v >= 0) & (u + v < 1) & (t >= 0) & (t < 1)
            for i in np.flatnonzero(hit & (det != 0.)):
                found[int(i), bool(det[i] > 0)] = arc[i] + t[i] * lengths[i]
        crossings += [(s, up, opening) for (_, up), s in found.items()]
    passes = []
    for s, up, opening in sorted(crossings, key=lambda c: -c[0]):
        side = 'up' if up else 'down'
        if passes and passes[-1]['side'] != side and all(passes[-1][k] == opening[k] for k in ('cloth', 'hole')):
            passes.pop()
        else:
            passes.append(dict(opening, side=side, s=float(s)))
    return passes


def stitch_record(punctures, passes, pattern=None, tolerance=1e-3):
    """Stitches of one thread as it runs now. `passes`: thread_passes (dicts with cloth, hole, design [x, y], loop, side,
    s); `punctures`: every puncture its needle made (dicts with design); `pattern`: the cloth's drawn polyline (design
    frame) or None. Returns (metrics, stitches)."""
    stitches = []
    for a, b in zip(passes, passes[1:]):
        if a['side'] == b['side'] or a['cloth'] != b['cloth']:
            continue
        chord = float(np.linalg.norm(np.mean(a['loop'], axis=0) - np.mean(b['loop'], axis=0)))
        stitches.append(dict(face='front' if a['side'] == 'up' else 'back', start=a['hole'], end=b['hole'],
                             start_design=a['design'], end_design=b['design'],
                             length=math.dist(a['design'], b['design']),
                             taut=min(1., chord / max(a['s'] - b['s'], 1e-9))))
    front = [s for s in stitches if s['face'] == 'front']
    lengths = [s['length'] for s in front]
    on_line, off_line, covered = 0, 0, []
    if pattern is not None:
        off_line = sum(polyline_param(pattern, p['design'])[0] > tolerance for p in punctures)
        for s in front:
            (da, sa), (db, sb) = (polyline_param(pattern, s[key]) for key in ('start_design', 'end_design'))
            if max(da, db) <= tolerance:
                on_line += 1
                covered.append(sorted((sa, sb)))
    coverage, end = 0., -math.inf
    for lo, hi in sorted(covered):
        lo = max(lo, end)
        if hi > lo:
            coverage += hi - lo
        end = max(end, hi)
    if pattern is not None:
        coverage /= max(float(np.linalg.norm(np.diff(np.asarray(pattern, dtype=np.float64), axis=0), axis=1).sum()), 1e-12)
    seen, shared = set(), 0
    for p in passes:
        shared += (p['cloth'], p['hole']) in seen
        seen.add((p['cloth'], p['hole']))
    metrics = dict(count=len(front), back_count=len(stitches) - len(front), punctures=len(punctures),
                   length_min=min(lengths, default=0.), length_max=max(lengths, default=0.),
                   length_mean=float(np.mean(lengths)) if lengths else 0., on_line=on_line, off_line=int(off_line),
                   coverage=coverage, shared_holes=shared,
                   taut_min=min((s['taut'] for s in front), default=0.))
    return metrics, stitches

