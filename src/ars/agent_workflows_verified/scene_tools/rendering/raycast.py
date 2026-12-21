"""Exact per-pixel ray casting (Warp BVH) for the WORKBENCH engine and for model-vs-scan depth comparison.

Returns z-depth along the camera axis (metres), world normals and the hit triangle's id for any pinhole K
(principal point anywhere, fx != fy) or orthographic camera; on request also the hit triangle's index and the
barycentric weights of its corners (for texture lookups). cast_section clips the rays to a section box and marks
the cut faces of solids the box cuts through (rendering/section.py).
"""
import numpy as np
import warp as wp

from ars.world.scene.engine import preferred_device as device

if hasattr(wp.config, "log_level"):  # warp >= 1.17 replaced config.quiet by log levels
    wp.config.log_level = wp.LOG_WARNING
else:
    wp.config.quiet = True


@wp.kernel
def _cast(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_t: float,
          cull: int, t_out: wp.array(dtype=float), face_out: wp.array(dtype=int), n_out: wp.array(dtype=wp.vec3),
          bary_out: wp.array(dtype=wp.vec2)):
    i = wp.tid()
    t_out[i] = -1.0
    face_out[i] = -1
    n_out[i] = wp.vec3(0.0, 0.0, 0.0)
    bary_out[i] = wp.vec2(0.0, 0.0)
    travelled = float(0.0)
    o = origins[i]
    d = dirs[i]
    for _ in range(16):  # with cull, step through back faces (dollhouse view of a room seen from outside)
        q = wp.mesh_query_ray(mesh, o, d, max_t - travelled)
        if not q.result:
            break
        if cull == 0 or q.sign > 0.0:
            t_out[i] = travelled + q.t
            face_out[i] = q.face
            n_out[i] = q.normal
            bary_out[i] = wp.vec2(q.u, q.v)  # hit point = u * p0 + v * p1 + (1 - u - v) * p2
            break
        travelled = travelled + q.t + 1.0e-4
        o = o + d * (q.t + 1.0e-4)


@wp.kernel
def _cast_box(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), lo: wp.vec3, hi: wp.vec3,
              max_t: float, t_out: wp.array(dtype=float), face_out: wp.array(dtype=int), n_out: wp.array(dtype=wp.vec3),
              cap_out: wp.array(dtype=int)):
    """Section box: the ray is clipped to [lo, hi] (slab test) and the first triangle inside counts. A back face first
    means the ray entered the box inside a solid: the pixel is that solid's cut face (cap) on the box side it crossed."""
    i = wp.tid()
    t_out[i] = -1.0
    face_out[i] = -1
    n_out[i] = wp.vec3(0.0, 0.0, 0.0)
    cap_out[i] = 0
    o = origins[i]
    d = dirs[i]
    t0 = float(0.0)
    t1 = float(max_t)
    axis = int(-1)
    for k in range(3):
        if wp.abs(d[k]) < 1.0e-12:
            if o[k] < lo[k] or o[k] > hi[k]:
                t1 = -1.0
        else:
            a = (lo[k] - o[k]) / d[k]
            b = (hi[k] - o[k]) / d[k]
            near = wp.min(a, b)
            if near > t0:
                t0 = near
                axis = k
            t1 = wp.min(t1, wp.max(a, b))
    if t1 <= t0:
        return
    # Query past t1 so a solid whose far wall lies beyond the box exit still reports its back face at t0.
    q = wp.mesh_query_ray(mesh, o + d * t0, d, wp.max(max_t - t0, 1.0e4))
    if not q.result:
        return
    if q.sign < 0.0 and axis >= 0:
        face_out[i] = q.face
        t_out[i] = t0
        cap_out[i] = 1
        s = -wp.sign(d[axis])
        nx = float(0.0)
        ny = float(0.0)
        nz = float(0.0)
        if axis == 0:
            nx = s
        elif axis == 1:
            ny = s
        else:
            nz = s
        n_out[i] = wp.vec3(nx, ny, nz)
    elif t0 + q.t <= t1:
        face_out[i] = q.face
        t_out[i] = t0 + q.t
        n_out[i] = q.normal


class Caster:
    """One BVH over all triangles; ``face_ids`` maps each triangle to a caller id (geom index)."""

    def __init__(self, vertices, faces, face_ids=None):
        self.device = device()
        self.face_ids = np.asarray(face_ids if face_ids is not None else np.arange(len(faces)), dtype=np.int64)
        self.points = wp.array(np.asarray(vertices, dtype=np.float32), dtype=wp.vec3, device=self.device)
        self.indices = wp.array(np.asarray(faces, dtype=np.int32).reshape(-1), dtype=int, device=self.device)
        self.mesh = wp.Mesh(points=self.points, indices=self.indices)

    def cast(self, origins, dirs, max_t=1.0e3, cull=False, corners=False):
        """(t, caller ids, normals); with ``corners`` also (triangle index, corner weights (N, 3))."""
        n = len(origins)
        o = wp.array(np.asarray(origins, dtype=np.float32), dtype=wp.vec3, device=self.device)
        d = wp.array(np.asarray(dirs, dtype=np.float32), dtype=wp.vec3, device=self.device)
        t = wp.empty(n, dtype=float, device=self.device)
        f = wp.empty(n, dtype=int, device=self.device)
        nn = wp.empty(n, dtype=wp.vec3, device=self.device)
        bary = wp.empty(n, dtype=wp.vec2, device=self.device)
        wp.launch(_cast, dim=n, inputs=[self.mesh.id, o, d, float(max_t), int(bool(cull)), t, f, nn, bary], device=self.device)
        t, f, nn = t.numpy(), f.numpy(), nn.numpy()
        ids = np.where(f >= 0, self.face_ids[np.clip(f, 0, None)], -1)
        if not corners:
            return t, ids, nn
        b = bary.numpy().astype(np.float64)
        return t, ids, nn, f, np.stack([b[:, 0], b[:, 1], 1.0 - b[:, 0] - b[:, 1]], -1)

    def cast_box(self, origins, dirs, lo, hi, max_t=1.0e3):
        """(t, caller ids, normals, cap flags) of rays clipped to the box [lo, hi] (``_cast_box``)."""
        n = len(origins)
        o = wp.array(np.asarray(origins, dtype=np.float32), dtype=wp.vec3, device=self.device)
        d = wp.array(np.asarray(dirs, dtype=np.float32), dtype=wp.vec3, device=self.device)
        t = wp.empty(n, dtype=float, device=self.device)
        f = wp.empty(n, dtype=int, device=self.device)
        nn = wp.empty(n, dtype=wp.vec3, device=self.device)
        cap = wp.empty(n, dtype=int, device=self.device)
        wp.launch(_cast_box, dim=n, inputs=[self.mesh.id, o, d, wp.vec3(*map(float, lo)), wp.vec3(*map(float, hi)),
                                            float(max_t), t, f, nn, cap], device=self.device)
        t, f, nn, cap = t.numpy(), f.numpy(), nn.numpy(), cap.numpy()
        return t, np.where(f >= 0, self.face_ids[np.clip(f, 0, None)], -1), nn, cap.astype(bool)


def camera_rays(view):
    """World ray origins/directions for every pixel, and the factor turning ray t into z-depth."""
    W, H = view["width"], view["height"]
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    c2w = np.asarray(view["c2w"], dtype=np.float64)
    R, t = c2w[:3, :3], c2w[:3, 3]
    if view.get("ortho"):
        o = view["ortho"]
        local = np.stack([(u - o["cx"]) * o["sx"], (v - o["cy"]) * o["sy"], np.zeros_like(u)], -1).reshape(-1, 3)
        origins = local @ R.T + t
        dirs = np.repeat(R[:, 2][None], len(origins), axis=0)
        return origins, dirs, np.ones(len(origins))
    K = np.asarray(view["K"], dtype=np.float64)
    x = (u - K[0, 2]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    cam = np.stack([x, y, np.ones_like(x)], -1).reshape(-1, 3)
    norm = np.linalg.norm(cam, axis=1)
    dirs = (cam / norm[:, None]) @ R.T
    return np.repeat(t[None], len(dirs), axis=0), dirs, 1.0 / norm


def cast_view(caster, view, cull=False, corners=False):
    """(depth HxW with nan for misses, ids HxW with -1, world normals HxWx3, ray directions HxWx3); with
    ``corners`` also (triangle index HxW, -1 for misses; corner weights HxWx3).

    cull=True ignores back faces (rays pass through them), e.g. to look into a room from outside."""
    origins, dirs, zfac = camera_rays(view)
    near = float(view.get("clip_start", 0.0))
    origins = origins + dirs * (near / np.maximum(zfac, 1e-9))[:, None] if near > 0 and not view.get("ortho") else origins
    t, ids, normals, *hit_corners = caster.cast(origins, dirs, float(view.get("clip_end", 1.0e3)), cull, corners)
    H, W = view["height"], view["width"]
    hit = t >= 0
    if near > 0 and not view.get("ortho"):
        t = np.where(hit, t + near / np.maximum(zfac, 1e-9), t)
    depth = np.where(hit, t * zfac, np.nan)
    out = depth.reshape(H, W), ids.reshape(H, W), normals.reshape(H, W, 3), dirs.reshape(H, W, 3)
    if not corners:
        return out
    return out + (hit_corners[0].reshape(H, W), hit_corners[1].reshape(H, W, 3))


def cast_section(caster, view, box):
    """As cast_view, inside the section box (lo, hi) only, plus the cut-face mask HxW (rendering/section.py)."""
    origins, dirs, zfac = camera_rays(view)
    t, ids, normals, cap = caster.cast_box(origins, dirs, *box, float(view.get("clip_end", 1.0e3)))
    H, W = view["height"], view["width"]
    depth = np.where(t >= 0, t * zfac, np.nan)
    return depth.reshape(H, W), ids.reshape(H, W), normals.reshape(H, W, 3), dirs.reshape(H, W, 3), cap.reshape(H, W)
