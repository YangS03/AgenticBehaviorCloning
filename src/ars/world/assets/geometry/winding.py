"""Outward triangle winding of visual meshes.

Renderers shade a triangle by the side its winding faces (counter-clockwise seen from outside = front). A face wound
inward on a closed surface is drawn from behind: Nyx shades it black (its shadow rays start inside the surface),
MuJoCo culls it (a hole) and newton_warp darkens it. Grid simplifiers (vertex clustering) leave such faces wherever
they fold thin parts over.

``face_votes`` casts parallel rays at a mesh from ``directions`` outside directions (a Fibonacci sphere) on a
``resolution`` x ``resolution`` grid each and counts, per face, the first hits on its front and on its back.
``back_share`` is the share of those rays whose first hit is a face seen only from behind (about the share of the
silhouette drawn from behind); open shells seen from both sides do not count, and a face grazed by one stray ray
weighs one ray, not its area. ``orient_outward`` flips the faces seen more often from behind and gives each unseen
face the winding of an edge neighbour. Warp BVH ray queries on any Warp device; deterministic.
"""
import numpy as np
import warp as wp

DIRECTIONS = 96
RESOLUTION = 64


@wp.kernel
def _vote(mesh: wp.uint64, directions: wp.array(dtype=wp.vec3), us: wp.array(dtype=wp.vec3),
          vs: wp.array(dtype=wp.vec3), center: wp.vec3, radius: float, resolution: int,
          front: wp.array(dtype=wp.int32), back: wp.array(dtype=wp.int32)):
    tid = wp.tid()
    k = tid // (resolution * resolution)
    j = tid % (resolution * resolution)
    a = (float(j % resolution) + 0.5) / float(resolution) * 2.0 - 1.0
    b = (float(j // resolution) + 0.5) / float(resolution) * 2.0 - 1.0
    d = directions[k]
    origin = center + d * (2.0 * radius) + (us[k] * a + vs[k] * b) * radius
    q = wp.mesh_query_ray(mesh, origin, -d, 4.0 * radius)
    if q.result:
        if q.sign > 0.0:
            wp.atomic_add(front, q.face, 1)
        else:
            wp.atomic_add(back, q.face, 1)


def _sphere(n):
    i = np.arange(n) + .5
    z = 1. - 2. * i / n
    r = np.sqrt(1. - z * z)
    phi = np.pi * (1. + 5. ** .5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def face_votes(vertices, faces, *, directions=DIRECTIONS, resolution=RESOLUTION, device=None):
    """``(front, back)`` int arrays [m]: outside rays whose first hit is face i's front / back."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    used = vertices[np.unique(faces)]
    lo, hi = used.min(axis=0), used.max(axis=0)
    radius = max(float(np.linalg.norm(hi - lo)) / 2., 1e-9)
    d = _sphere(directions)
    u = np.cross(d, np.where(np.abs(d[:, 2:]) < .9, [[0., 0., 1.]], [[1., 0., 0.]]))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(d, u)
    with wp.ScopedDevice(device):
        array = lambda x: wp.array(np.asarray(x, dtype=np.float32), dtype=wp.vec3)
        mesh = wp.Mesh(points=array(vertices - (lo + hi) / 2.), indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32))
        front = wp.zeros(len(faces), dtype=wp.int32)
        back = wp.zeros(len(faces), dtype=wp.int32)
        wp.launch(_vote, dim=directions * resolution * resolution,
                  inputs=[mesh.id, array(d), array(u), array(v), wp.vec3(0., 0., 0.), radius, resolution, front, back])
        return front.numpy().astype(np.int64), back.numpy().astype(np.int64)


def back_share(front, back):
    """Share of the rays that hit faces seen only from behind (0 when nothing is hit)."""
    total = int(front.sum() + back.sum())
    return float(back[front == 0].sum()) / total if total else 0.


def orient_outward(vertices, faces, **votes):
    """``(faces, flipped)``: ``faces`` [m, 3] with every face seen more often from behind than from its front
    reversed, and each unseen face wound consistently with an edge neighbour (positions welded at 1e-9); ``flipped``
    is the bool mask of reversed faces. Faces neither seen nor connected to a seen face keep their winding."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    front, back = face_votes(vertices, faces, **votes)
    decided = (front + back) > 0
    flip = decided & (back > front)
    weld = np.unique(np.round(vertices / 1e-9).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1)[faces]
    edges = np.stack([weld[:, [0, 1]], weld[:, [1, 2]], weld[:, [2, 0]]], axis=1).reshape(-1, 2)  # directed
    owner = np.repeat(np.arange(len(faces)), 3)
    key = np.sort(edges, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    same = np.flatnonzero((key[order][1:] == key[order][:-1]).all(axis=1))
    a, b = order[same], order[same + 1]
    fa, fb = owner[a], owner[b]
    parallel = edges[a, 0] == edges[b, 0]  # both faces run the shared edge the same way: one must be reversed
    while True:
        forward, backward = decided[fa] & ~decided[fb], decided[fb] & ~decided[fa]
        if not (forward.any() or backward.any()):
            break
        flip[fb[forward]] = flip[fa[forward]] ^ parallel[forward]
        decided[fb[forward]] = True
        flip[fa[backward]] = flip[fb[backward]] ^ parallel[backward]
        decided[fa[backward]] = True
    out = faces.copy()
    out[flip] = out[flip][:, ::-1]
    return out, flip
