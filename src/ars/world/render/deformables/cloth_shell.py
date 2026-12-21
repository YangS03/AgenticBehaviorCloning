"""Cloth drawn as a smooth shell of its physical thickness: optional Loop render-mesh subdivision, then the
mid-surface offset by +-r along smooth vertex normals, with a rim along the boundary. ``r`` is the cloth's contact
half-thickness, the distance its contacts keep from other surfaces, so the drawn cloth matches the simulated one.
Texture coordinates are the cloth's flattened rest surface in metres (``base.contracts.render.scene.RenderScene.particle_shells``)."""
import numpy as np
import warp as wp

DEFAULT_CLOTH_SUBDIVISIONS = 1


def shell_topology(faces, n):
    """Triangles of the shell over ``n`` mid-surface vertices: top (0..n-1), bottom (n..2n-1), rim quads."""
    faces = np.asarray(faces, dtype=np.int64)
    directed = {}
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            directed[e] = directed.get(e, 0) + 1
    rim = [(a, b) for (a, b) in directed if (b, a) not in directed]
    sides = [[a, b + n, b] for a, b in rim] + [[a, a + n, b + n] for a, b in rim]
    return np.concatenate([faces, faces[:, ::-1] + n, np.array(sides, dtype=np.int64).reshape(-1, 3)])


def loop_subdivision(faces, n, rest_uv=None):
    """One level of Loop subdivision on a triangle mid-surface: CSR stencil ``(row_ptr, col_idx, weights)`` mapping
    ``n`` input vertices to ``n_sub`` output vertices, subdivided ``faces_sub`` (4x triangles), and linearly
    interpolated ``uv_sub`` (or None when ``rest_uv`` is None). Sharp boundary corners (< ~135 deg in ``rest_uv``, or
    non-2 boundary valence) stay pinned so rectangular cloths keep crisp corners."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) == 0 or n == 0:
        ptr = np.arange(n + 1, dtype=np.int32)
        col = np.arange(n, dtype=np.int32)
        wt = np.ones(n, dtype=np.float32)
        uv_out = None if rest_uv is None else np.asarray(rest_uv, dtype=np.float64).copy()
        return ptr, col, wt, faces.astype(np.int32), uv_out

    edge_opps = {}
    for a, b, c in faces:
        for u, v, opp in ((int(a), int(b), int(c)), (int(b), int(c), int(a)), (int(c), int(a), int(b))):
            key = (u, v) if u < v else (v, u)
            edge_opps.setdefault(key, []).append(opp)

    edges = sorted(edge_opps.keys())
    edge_id = {e: n + i for i, e in enumerate(edges)}
    neighbors = [[] for _ in range(n)]
    boundary = [[] for _ in range(n)]
    for (u, v), opps in edge_opps.items():
        neighbors[u].append(v)
        neighbors[v].append(u)
        if len(opps) == 1:
            boundary[u].append(v)
            boundary[v].append(u)

    uv_arr = None if rest_uv is None else np.asarray(rest_uv, dtype=np.float64)
    row_ptr, col_idx, weights = [0], [], []
    for v in range(n):
        b = boundary[v]
        if len(b) == 2:
            pin = False
            if uv_arr is not None:
                e0, e1 = uv_arr[b[0]] - uv_arr[v], uv_arr[b[1]] - uv_arr[v]
                n0, n1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
                if n0 > 0. and n1 > 0. and float(np.dot(e0, e1) / (n0 * n1)) > -.7:
                    pin = True
            if pin:
                col_idx.append(v)
                weights.append(1.)
            else:
                col_idx.extend((v, b[0], b[1]))
                weights.extend((.75, .125, .125))
        elif b or not neighbors[v]:
            col_idx.append(v)
            weights.append(1.)
        else:
            nbrs = neighbors[v]
            k = len(nbrs)
            beta = 3. / 16. if k == 3 else 3. / (8. * k)
            col_idx.append(v)
            weights.append(1. - k * beta)
            col_idx.extend(nbrs)
            weights.extend([beta] * k)
        row_ptr.append(len(col_idx))

    for u, v in edges:
        opps = edge_opps[(u, v)]
        if len(opps) == 2:
            col_idx.extend((u, v, opps[0], opps[1]))
            weights.extend((.375, .375, .125, .125))
        else:
            col_idx.extend((u, v))
            weights.extend((.5, .5))
        row_ptr.append(len(col_idx))

    sub_faces = np.empty((len(faces) * 4, 3), dtype=np.int32)
    for fi, (a, b, c) in enumerate(faces):
        a, b, c = int(a), int(b), int(c)
        eab = edge_id[(a, b) if a < b else (b, a)]
        ebc = edge_id[(b, c) if b < c else (c, b)]
        eca = edge_id[(c, a) if c < a else (a, c)]
        base = fi * 4
        sub_faces[base] = (a, eab, eca)
        sub_faces[base + 1] = (eab, b, ebc)
        sub_faces[base + 2] = (eca, ebc, c)
        sub_faces[base + 3] = (eab, ebc, eca)

    uv_sub = None
    if uv_arr is not None:
        edge_uv = np.array([.5 * (uv_arr[u] + uv_arr[v]) for u, v in edges], dtype=np.float64).reshape(-1, uv_arr.shape[1])
        uv_sub = np.concatenate([uv_arr, edge_uv], axis=0)

    return (np.asarray(row_ptr, dtype=np.int32), np.asarray(col_idx, dtype=np.int32),
            np.asarray(weights, dtype=np.float32), sub_faces, uv_sub)


def subdivided_shell(faces, n, rest_uv=None, subdivisions=DEFAULT_CLOTH_SUBDIVISIONS):
    """Build ``subdivisions`` levels of Loop subdivision plus shell topology. Returns
    ``(stencils, mid_faces, mid_count, shell_faces, uv_sub)``."""
    cur_faces, cur_n, cur_uv, stencils = np.asarray(faces, dtype=np.int32), int(n), rest_uv, []
    for _ in range(int(subdivisions)):
        ptr, col, wt, cur_faces, cur_uv = loop_subdivision(cur_faces, cur_n, cur_uv)
        cur_n = len(ptr) - 1
        stencils.append((ptr, col, wt, cur_n))
    return stencils, cur_faces, cur_n, shell_topology(cur_faces, cur_n), cur_uv


@wp.kernel
def _subdivide(q: wp.array(dtype=wp.vec3), start: int, row_ptr: wp.array(dtype=wp.int32),
               col_idx: wp.array(dtype=wp.int32), weights: wp.array(dtype=float), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    s, e = row_ptr[i], row_ptr[i + 1]
    acc = wp.vec3(0.0, 0.0, 0.0)
    for k in range(s, e):
        acc = acc + weights[k] * q[start + col_idx[k]]
    out[i] = acc


@wp.kernel
def _face_normals(q: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.int32, ndim=2), start: int,
                  normals: wp.array(dtype=wp.vec3)):
    f = wp.tid()
    a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
    n = wp.cross(q[start + b] - q[start + a], q[start + c] - q[start + a])  # area weighted
    wp.atomic_add(normals, a, n)
    wp.atomic_add(normals, b, n)
    wp.atomic_add(normals, c, n)


@wp.kernel
def _unit(normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = normals[i]
    length = wp.length(n)
    normals[i] = n / length if length > 0. else wp.vec3(0., 0., 1.)


def vertex_normals(q, faces, normals):
    """Area-weighted unit vertex normals of the triangle mesh ``q`` (``faces`` int32 [M, 3]) into ``normals``."""
    normals.zero_()
    wp.launch(_face_normals, dim=faces.shape[0], inputs=[q, faces, 0, normals], device=normals.device)
    wp.launch(_unit, dim=normals.shape[0], inputs=[normals], device=normals.device)


@wp.kernel
def _offset(q: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), start: int, half: float, count: int,
            dest: int, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = normals[i]
    length = wp.length(n)
    if length > 0.:
        n = n / length
    x = q[start + i]
    out[dest + i] = x + half * n
    out[dest + count + i] = x - half * n


@wp.kernel
def _offset_side(q: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), start: int, offset: float,
                 dest: int, out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    n = normals[i]
    length = wp.length(n)
    if length > 0.:
        n = n / length
    out[dest + i] = q[start + i] + offset * n


class ShellWriter:
    """Writes every particle or effect surface into the renderer's vertex buffer: smooth (optionally Loop-subdivided)
    shells for cloths, smooth covers for the softs in ``covers`` (name -> deformables.cover.cover_topology), one side
    of a thin film offset along its smooth normals for the surfaces in ``sides`` (name -> signed offset in m; a film's
    back is the same vertices with reversed faces), plain copies otherwise. ``shells`` maps cloth name to ``half``
    thickness or ``(half, rest_uv)``."""

    def __init__(self, surfaces, shells, device, covers=None, subdivisions=0, sides=None, contact_shells=()):
        from ars.world.render.deformables.cover import CoverJob
        self.jobs, offset = [], 0
        for name, start, end, faces, *_ in surfaces:  # base.contracts.render.scene particle_surfaces rows
            count = end - start
            if covers and name in covers:
                job = CoverJob(covers[name], start, offset, device)
                self.jobs.append(('cover', job))
                offset += job.count
            elif sides and name in sides:
                self.jobs.append(('side', start, count, offset, float(sides[name]),
                                  wp.array(np.asarray(faces, dtype=np.int32).reshape(-1, 3), dtype=wp.int32,
                                           device=device),
                                  wp.zeros(count, dtype=wp.vec3, device=device)))
                offset += count
            elif name in shells:
                spec = shells[name]
                half, rest_uv = spec if isinstance(spec, tuple) else (spec, None)
                stages = []
                mid_faces, mid_count = np.asarray(faces, dtype=np.int32), count
                shell_sub = 0 if name in contact_shells else subdivisions
                if shell_sub > 0:
                    stencils, mid_faces, mid_count, _, _ = subdivided_shell(faces, count, rest_uv, shell_sub)
                    for ptr, col, wt, n_out in stencils:
                        stages.append((wp.array(ptr, dtype=wp.int32, device=device),
                                       wp.array(col, dtype=wp.int32, device=device),
                                       wp.array(wt, dtype=wp.float32, device=device),
                                       wp.zeros(n_out, dtype=wp.vec3, device=device)))
                self.jobs.append(('shell', start, mid_count, offset, float(half), stages,
                                  wp.array(np.asarray(mid_faces, dtype=np.int32), dtype=wp.int32, device=device),
                                  wp.zeros(mid_count, dtype=wp.vec3, device=device)))
                offset += 2 * mid_count
            else:
                self.jobs.append(('copy', start, count, offset))
                offset += count

    def write(self, particle_q, out):
        for job in self.jobs:
            if job[0] == 'cover':
                job[1].write(particle_q, out)
                continue
            if job[0] == 'copy':
                _, start, count, dest = job
                wp.copy(out, particle_q, dest, start, count)
                continue
            if job[0] == 'side':
                _, start, count, dest, offset, faces, normals = job
                normals.zero_()
                wp.launch(_face_normals, dim=faces.shape[0], inputs=[particle_q, faces, start, normals],
                          device=faces.device)
                wp.launch(_offset_side, dim=count, inputs=[particle_q, normals, start, offset, dest, out],
                          device=faces.device)
                continue
            _, start, count, dest, half, stages, faces, normals = job
            src, src_start = particle_q, start
            for ptr, col, wt, buf in stages:
                wp.launch(_subdivide, dim=buf.shape[0], inputs=[src, src_start, ptr, col, wt, buf], device=faces.device)
                src, src_start = buf, 0
            normals.zero_()
            wp.launch(_face_normals, dim=faces.shape[0], inputs=[src, faces, src_start, normals], device=faces.device)
            wp.launch(_offset, dim=count, inputs=[src, normals, src_start, half, count, dest, out], device=faces.device)
