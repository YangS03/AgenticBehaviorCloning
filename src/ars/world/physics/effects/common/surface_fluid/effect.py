"""General 2D free-surface advection layer inside container cavities coupled to 3D PBF liquid streams.

Each ``SurfaceFluid`` spec binds to a voxelized ``Cavity``: its volume-to-height profile is extracted directly from
the cavity voxels (works for any cup, mug, bowl or tapered vessel). Incoming PBF particles crossing the liquid surface
are conservatively absorbed into the 2D layer, driving radial foam divergence, wake shear, 2D Red-Black SOR pressure
projection, clamped MacCormack dye advection, pattern metrics, smooth textured disk rendering, and bitwise checkpoints.
"""
from functools import lru_cache
import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
import warp as wp

from .tilt import FilmMotion, transport
from .kernels import (
    absorb_into_surface, add_body_weight, add_plunge_wake, advect_dye_semilag, advect_vel_and_shear,
    compute_divergence, maccormack_dye_deposit, measure_floor_top, project_velocity, rb_sor_pressure,
    replenish_base_crema, splat_dye_grid, splat_vel_grid, write_surface_disk_vertices, zero_mean_divergence,
)

ROLE_NONE = 0
ROLE_BASE = 1
ROLE_SURFACE = 2

SURFACE_METRICS = frozenset((
    'volume_ml', 'initial_ml', 'absorbed_ml', 'base_absorbed_ml', 'surface_absorbed_ml',
    'fill_fraction', 'level_m', 'radius_m',
    'coverage', 'max_foam', 'symmetry', 'centroid_offset_m', 'edge_width_mm', 'p90_grad_per_mm',
    'heart_iou', 'tulip_iou', 'lobe_count', 'rim_rise_m', 'volume_nl', 'spilled_nl', 'absorbed_nl',
))


def resolve_span_roles(spec, spans, entity_materials) -> list[int]:
    """Assign each particle span ROLE_NONE (0), ROLE_BASE (1), or ROLE_SURFACE (2).

    Default (empty base_materials & surface_materials) preserves legacy source_materials behavior where all allowed
    spans act as surface materials gated by v_crit_mps. Entity names take precedence over material names when both
    roles are configured so multiple entities of the same material (e.g. opaque espresso + milk) can take distinct roles.
    """
    base_set = set(spec.base_materials)
    surf_set = set(spec.surface_materials)
    src_set = set(spec.source_materials)
    roles = []
    for (ename, _, _), emat in zip(spans, entity_materials):
        if not base_set and not surf_set:
            allowed = (not src_set) or (emat in src_set) or (ename in src_set)
            roles.append(ROLE_SURFACE if allowed else ROLE_NONE)
        elif ename in base_set:
            roles.append(ROLE_BASE)
        elif ename in surf_set:
            roles.append(ROLE_SURFACE)
        elif emat in base_set:
            roles.append(ROLE_BASE)
        elif emat in surf_set:
            roles.append(ROLE_SURFACE)
        elif not surf_set and ((not src_set) or (emat in src_set) or (ename in src_set)):
            roles.append(ROLE_SURFACE)
        else:
            roles.append(ROLE_NONE)
    return roles


def build_disk_topology(n_rad: int = 20, n_ang: int = 72):
    """Unit circular disk topology: (disk_xy [N,2] in [-1,1], uvs [N,2] in [0,1], tris [M,3] int32)."""
    xy, uv = [[0.0, 0.0]], [[0.5, 0.5]]
    for ir in range(1, n_rad + 1):
        frac = ir / n_rad
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang
            u, v = frac * math.cos(ang), frac * math.sin(ang)
            xy.append([u, v])
            uv.append([0.5 + 0.5 * u, 0.5 + 0.5 * v])
    tris = [[0, 1 + ia, 1 + (ia + 1) % n_ang] for ia in range(n_ang)]
    for ir in range(1, n_rad):
        b0, b1 = 1 + (ir - 1) * n_ang, 1 + ir * n_ang
        for ia in range(n_ang):
            ia_n = (ia + 1) % n_ang
            tris.append([b0 + ia, b1 + ia, b1 + ia_n])
            tris.append([b0 + ia, b1 + ia_n, b0 + ia_n])
    return (np.asarray(xy, dtype=np.float32),
            np.asarray(uv, dtype=np.float32),
            np.asarray(tris, dtype=np.int32))


class CavityProfile:
    """Monotonic volume -> (z_local, radius, center_t1, center_t2) table derived from a Cavity's voxel grid."""

    def __init__(self, cavity, rim_margin_m: float = 0.003, shapes=None, body_shape_ids=None, device=None):
        self.up, self.sign = cavity.up, int(cavity.sign)
        self.a1, self.a2 = (cavity.up + 1) % 3, (cavity.up + 2) % 3
        self.floor, self.rim = float(cavity.floor), float(cavity.rim)
        r = float(cavity.r)
        layers = np.moveaxis(cavity.grid, self.up, 0)[::self.sign]
        rem_axes = [ax for ax in range(3) if ax != self.up]
        ax1_idx, ax2_idx = rem_axes.index(self.a1), rem_axes.index(self.a2)
        n_k = layers.shape[0]

        z_vals, vol_cum, r_vals, c1_vals, c2_vals = [], [], [], [], []
        first_floor_samples = None
        first_z_center = None
        cum = 0.0
        for k in range(n_k):
            orig_idx = k if self.sign > 0 else (n_k - 1 - k)
            z_coord = float(self.sign * (cavity.origin[self.up] + (orig_idx + 0.5) * r))
            interior = layers[k] == 1
            cnt = int(np.count_nonzero(interior))
            if cnt == 0:
                continue
            area = cnt * r * r
            rad = math.sqrt(area / math.pi)
            idx_a, idx_b = np.nonzero(interior)
            i1 = idx_a if ax1_idx == 0 else idx_b
            i2 = idx_a if ax2_idx == 0 else idx_b
            c1 = float(cavity.origin[self.a1] + (float(np.mean(i1)) + 0.5) * r)
            c2 = float(cavity.origin[self.a2] + (float(np.mean(i2)) + 0.5) * r)
            if not z_vals:
                z_vals.append(z_coord - 0.5 * r)
                vol_cum.append(0.0)
                r_vals.append(rad)
                c1_vals.append(c1)
                c2_vals.append(c2)
                first_z_center = z_coord
                if k > 0:
                    on_solid = interior & (layers[k - 1] == 2)
                    sa, sb = np.nonzero(on_solid if np.any(on_solid) else interior)
                    s1 = sa if ax1_idx == 0 else sb
                    s2 = sa if ax2_idx == 0 else sb
                    step = max(1, len(s1) // 32)
                    pts = [[float(cavity.origin[self.a1] + (float(s1[m]) + 0.5) * r),
                            float(cavity.origin[self.a2] + (float(s2[m]) + 0.5) * r)]
                           for m in range(0, len(s1), step)]
                    pts.insert(0, [c1, c2])
                    first_floor_samples = np.asarray(pts, dtype=np.float32)
            cum += area * r
            z_vals.append(z_coord + 0.5 * r)
            vol_cum.append(cum)
            r_vals.append(rad)
            c1_vals.append(c1)
            c2_vals.append(c2)

        if len(z_vals) < 2:
            raise ValueError(f'surface_fluid container {cavity.name} has insufficient interior height')
        self.z = np.asarray(z_vals, dtype=np.float64)
        self.vol = np.asarray(vol_cum, dtype=np.float64)
        self.r = np.asarray(r_vals, dtype=np.float64)
        self.c1 = np.asarray(c1_vals, dtype=np.float64)
        self.c2 = np.asarray(c2_vals, dtype=np.float64)
        # Real collider floor top (clamped to [z[0], z[0] + r]): resolves up to 0.5*r voxelization offset so
        # initial_ml=0 absorbs floor-resting particles without shifting pre-filled surface heights.
        self.floor_top = float(self.z[0] + 0.5 * r)
        if shapes is not None and body_shape_ids is not None and len(body_shape_ids) > 0 and first_floor_samples is not None:
            dev = device if device is not None else shapes.kind.device
            s_arr = wp.array(first_floor_samples, dtype=wp.vec2, device=dev)
            id_arr = wp.array(np.asarray(body_shape_ids, dtype=np.int32), dtype=int, device=dev)
            out_z = wp.zeros(len(first_floor_samples), dtype=float, device=dev)
            out_ok = wp.zeros(len(first_floor_samples), dtype=int, device=dev)
            wp.launch(
                measure_floor_top, len(first_floor_samples),
                [shapes, id_arr, s_arr, float(first_z_center - r), float(first_z_center),
                 self.up, float(self.sign), self.a1, self.a2, out_z, out_ok],
                device=dev,
            )
            ok = out_ok.numpy() > 0
            if np.any(ok):
                measured = float(np.max(out_z.numpy()[ok]))
                self.floor_top = max(float(self.z[0]), min(measured, float(self.z[0] + r)))
        z_cap = max(self.z[0], self.rim - rim_margin_m)
        self.max_vol_m3 = float(np.interp(z_cap, self.z, self.vol))
        self.max_ml = self.max_vol_m3 * 1.0e6

    def at_volume(self, vol_m3: float):
        v = min(max(float(vol_m3), 0.0), float(self.vol[-1]))
        return (float(np.interp(v, self.vol, self.z)), float(np.interp(v, self.vol, self.r)),
                float(np.interp(v, self.vol, self.c1)), float(np.interp(v, self.vol, self.c2)))


def shade_surface_rgb(foam: np.ndarray, crema: np.ndarray, spec) -> np.ndarray:
    """Shade 2D (foam, crema) arrays into sRGB uint8 [H, W, 3] using the SurfaceFluid's linear RGB palette."""
    n = foam.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2.0 - 1.0
    v = (y + 0.5) / n * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    meniscus = np.clip((r - 0.86) / 0.14, 0.0, 1.0)[..., None]
    dark_rim = np.asarray(spec.rim_color, dtype=np.float32)
    base_col = np.asarray(spec.base_color, dtype=np.float32)
    mixed_col = np.asarray(spec.mixed_color, dtype=np.float32)
    surf_col = np.asarray(spec.surface_color, dtype=np.float32)

    c_rich = np.clip(crema, 0.0, 1.0)[..., None]
    base_rgb = mixed_col * (1.0 - c_rich) + base_col * c_rich
    base_rgb = base_rgb * (1.0 - 0.45 * meniscus) + dark_rim * (0.45 * meniscus)
    f_vis = np.power(np.clip(foam, 0.0, 1.0)[..., None], 0.78)
    lin = base_rgb * (1.0 - f_vis) + surf_col * f_vis
    return np.uint8(np.round((np.clip(lin, 0.0, 1.0) ** (1.0 / 2.2)) * 255.0))


@lru_cache(maxsize=4)
def _template_banks(n_low: int = 64):
    """Precomputed binary template banks for fast rotation/scale/shift-invariant heart & tulip IoU."""
    y, x = np.mgrid[0:n_low, 0:n_low]
    u = (x + 0.5) / n_low * 2.0 - 1.0
    v = (y + 0.5) / n_low * 2.0 - 1.0
    disk = (u * u + v * v) <= (0.96 * 0.96)
    hearts, tulips = [], []
    for deg in range(0, 360, 30):
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        ru, rv = ca * u + sa * v, -sa * u + ca * v
        for scale in (0.35, 0.45, 0.55, 0.65, 0.75):
            for s0 in (-0.15, -0.05, 0.0, 0.05, 0.15):
                hx, hy = rv / scale, -(ru - s0) / scale
                hm = (((hx * hx + hy * hy - 1.0) ** 3 - hx * hx * (hy ** 3)) <= 0.0) & disk
                if np.any(hm):
                    hearts.append(hm.ravel().astype(np.float32))
            for s0 in (-0.12, 0.0, 0.12):
                tx, ty = rv / scale, -(ru - s0) / scale
                lobe1 = ((tx / 1.05) ** 2 + ((ty + 0.42) / 0.48) ** 2 <= 1.0) & (ty <= -0.05 + 0.35 * tx * tx)
                lobe2 = ((tx / 0.85) ** 2 + ((ty - 0.02) / 0.40) ** 2 <= 1.0) & (ty <= 0.30 + 0.35 * tx * tx)
                bx, by = tx / 0.52, (ty - 0.48) / 0.48
                bud = ((bx * bx + by * by - 1.0) ** 3 - bx * bx * (by ** 3)) <= 0.0
                tm = (lobe1 | lobe2 | bud) & disk
                if np.any(tm):
                    tulips.append(tm.ravel().astype(np.float32))
    h_mat, t_mat = np.asarray(hearts, dtype=np.float32), np.asarray(tulips, dtype=np.float32)
    return h_mat, h_mat.sum(axis=1), t_mat, t_mat.sum(axis=1), disk


def _downsample(arr: np.ndarray, n_low: int = 64) -> np.ndarray:
    n = arr.shape[0]
    if n == n_low:
        return arr
    if n > n_low and n % n_low == 0:
        f = n // n_low
        return arr.reshape(n_low, f, n_low, f).mean(axis=(1, 3))
    idx = np.linspace(0, n - 1, n_low).astype(int)
    return arr[np.ix_(idx, idx)]


def _best_symmetry(foam: np.ndarray) -> tuple[float, float]:
    n_low = 64
    small = _downsample(foam, n_low)
    y, x = np.mgrid[0:n_low, 0:n_low]
    u = (x + 0.5) / n_low * 2.0 - 1.0
    v = (y + 0.5) / n_low * 2.0 - 1.0
    d_low = (u * u + v * v) <= (0.96 * 0.96)
    denom = float(np.sum(small[d_low])) * 2.0 + 1e-6
    best_sym, best_ang = 0.0, 0.0
    for deg in range(0, 180, 15):
        rad = math.radians(deg)
        c2, s2 = math.cos(2.0 * rad), math.sin(2.0 * rad)
        rx = np.clip(np.round(((c2 * u + s2 * v) + 1.0) * 0.5 * n_low - 0.5).astype(int), 0, n_low - 1)
        ry = np.clip(np.round(((s2 * u - c2 * v) + 1.0) * 0.5 * n_low - 0.5).astype(int), 0, n_low - 1)
        sym = 1.0 - float(np.sum(np.abs(small[d_low] - small[ry, rx][d_low]))) / denom
        if sym > best_sym:
            best_sym, best_ang = sym, rad
    return max(0.0, min(1.0, best_sym)), best_ang


def _count_lobes(foam: np.ndarray, axis_rad: float) -> int:
    n, n_samp = foam.shape[0], 64
    ca, sa = math.cos(axis_rad), math.sin(axis_rad)
    t = np.linspace(-0.85, 0.85, n_samp)
    profile = np.zeros(n_samp, dtype=np.float64)
    offsets = (-0.08, -0.04, 0.0, 0.04, 0.08)
    for lat in offsets:
        ix = np.clip(np.round(((ca * t - sa * lat) + 1.0) * 0.5 * n - 0.5).astype(int), 0, n - 1)
        iy = np.clip(np.round(((sa * t + ca * lat) + 1.0) * 0.5 * n - 0.5).astype(int), 0, n - 1)
        profile += foam[iy, ix]
    profile /= len(offsets)
    bands, in_band, dip_seen = 0, False, True
    for val in profile:
        if val > 0.45 and not in_band and dip_seen:
            bands += 1
            in_band, dip_seen = True, False
        elif val < 0.32:
            in_band, dip_seen = False, True
    return int(bands)


def pattern_metrics(foam: np.ndarray, r_surf_m: float) -> dict:
    """Compute general pattern quality metrics on a 2D foam grid in [0, 1]."""
    n = foam.shape[0]
    y, x = np.mgrid[0:n, 0:n]
    u = (x + 0.5) / n * 2.0 - 1.0
    v = (y + 0.5) / n * 2.0 - 1.0
    disk = (u * u + v * v) <= (0.96 * 0.96)
    dx_mm = (2.0 * max(r_surf_m, 1.0e-4) * 1000.0) / n

    gy, gx = np.gradient(foam)
    gmag = np.sqrt(gx * gx + gy * gy) / dx_mm
    edge_band = disk & (foam > 0.15) & (foam < 0.85)
    p90_grad = float(np.percentile(gmag[edge_band], 90)) if np.any(edge_band) else 0.0
    mean_grad = float(np.mean(gmag[edge_band])) if np.any(edge_band) else 0.0
    edge_width_mm = float(0.8 / max(mean_grad, 1e-6)) if mean_grad > 0.0 else (dx_mm if np.any(foam > 0.5) else 999.0)

    mask = (foam > 0.5) & disk
    coverage = float(np.sum(mask) / max(1, np.sum(disk)))
    max_foam = float(np.max(foam)) if foam.size else 0.0

    if coverage >= 0.005:
        cx_m = float(np.mean(u[mask]) * r_surf_m)
        cy_m = float(np.mean(v[mask]) * r_surf_m)
        centroid_offset_m = math.hypot(cx_m, cy_m)
        symmetry, sym_ang = _best_symmetry(foam)
        lobes = _count_lobes(foam, sym_ang)
        h_mat, h_area, t_mat, t_area, d_low = _template_banks(64)
        m_low = ((_downsample(foam, 64) > 0.5) & d_low).ravel().astype(np.float32)
        m_area = float(m_low.sum())
        if m_area > 0.0:
            h_inter = h_mat @ m_low
            heart_iou = float(np.max(h_inter / np.maximum(h_area + m_area - h_inter, 1.0)))
            t_inter = t_mat @ m_low
            tulip_iou = float(np.max(t_inter / np.maximum(t_area + m_area - t_inter, 1.0)))
        else:
            heart_iou = tulip_iou = 0.0
    else:
        cx_m = cy_m = centroid_offset_m = symmetry = heart_iou = tulip_iou = 0.0
        lobes = 0

    return {
        'coverage': round(coverage, 4), 'max_foam': round(max_foam, 4),
        'symmetry': round(symmetry, 4), 'centroid_offset_m': round(centroid_offset_m, 5),
        'centroid_mm': [round(cx_m * 1000.0, 2), round(cy_m * 1000.0, 2)],
        'edge_width_mm': round(edge_width_mm, 2), 'p90_grad_per_mm': round(p90_grad, 4),
        'heart_iou': round(heart_iou, 4), 'tulip_iou': round(tulip_iou, 4), 'lobe_count': int(lobes),
    }


class SurfaceFluidLayer:
    """Runtime 2D free-surface solver attached to one container Cavity."""

    S_VOL, S_ABS_ML, S_PREV_X, S_PREV_Y = 0, 1, 2, 3
    S_VX_EMA, S_VY_EMA, S_HAS_PREV, S_IDLE_STEPS = 4, 5, 6, 7
    S_Z_SURF, S_R_SURF, S_C1, S_C2 = 8, 9, 10, 11

    def __init__(self, spec, cavity, cavity_idx: int, spans, entity_materials, entity_spacings, device,
                 density_kg_m3: float = 1015.0, shapes=None, body_shape_ids=None):
        self.spec, self.name = spec, spec.name
        self.cavity, self.cavity_idx = cavity, int(cavity_idx)
        self.device, self.density = device, float(density_kg_m3)
        self.profile = CavityProfile(cavity, shapes=shapes, body_shape_ids=body_shape_ids, device=device)
        self.spans = tuple(spans)
        self.entity_spacings = np.asarray(entity_spacings, dtype=np.float64)
        roles = resolve_span_roles(spec, spans, entity_materials)
        self._span_role_np = np.asarray(roles, dtype=np.int32)
        self.span_role = wp.array(self._span_role_np, dtype=int, device=device)
        self.span_allowed = self.span_role  # legacy alias

        nv, nd = spec.vel_n, spec.dye_n
        self.u, self.v, self.u_tmp, self.v_tmp, self.p, self.div, self.u_wake, self.v_wake, self.u_tot, self.v_tot = (
            wp.zeros((nv, nv), dtype=float, device=device) for _ in range(10))
        self.v_foam, self.v_sub, self.v_alpha, self.v_vx, self.v_vy = (
            wp.zeros((nv, nv), dtype=float, device=device) for _ in range(5))
        self.foam, self.foam_fwd, self.foam_bwd, self.crema, self.crema_fwd, self.crema_bwd, self.d_foam, self.d_sub = (
            wp.zeros((nd, nd), dtype=float, device=device) for _ in range(8))

        self.abs_count = wp.zeros(1, dtype=int, device=device)
        self.abs_stats = wp.zeros(5, dtype=wp.int64, device=device)
        self.abs_by_span = wp.zeros(max(1, len(spans)), dtype=int, device=device)
        self.base_abs_count = wp.zeros(1, dtype=int, device=device)
        self.base_abs_stats = wp.zeros(2, dtype=wp.int64, device=device)
        self.src_sum = wp.zeros(1, dtype=wp.int64, device=device)
        self.disk_cnt = wp.zeros(1, dtype=int, device=device)
        self.motion = None
        self.no_hold = wp.empty(0, dtype=int, device=device)
        self.scalars = wp.zeros(14, dtype=float, device=device)
        self.absorbed_by_span_ml = wp.zeros(max(1, len(spans)), dtype=float, device=device)

        self.disk_xy_np, self.disk_uv_np, self.disk_tris_np = build_disk_topology()
        self.disk_xy = wp.array(self.disk_xy_np, dtype=wp.vec2, device=device)
        self.revision = 0
        self._host_scalars = np.zeros(14, dtype=np.float32)
        self.reset()

    def _sync_scalars_to_device(self):
        self.scalars.assign(self._host_scalars)

    def on_restore(self):
        self._host_scalars = self.scalars.numpy().astype(np.float32)
        self.abs_count.zero_()
        self.abs_stats.zero_()
        self.abs_by_span.zero_()
        self.base_abs_count.zero_()
        self.base_abs_stats.zero_()
        self.revision += 1

    def reset(self):
        for arr in (self.u, self.v, self.u_wake, self.v_wake, self.u_tot, self.v_tot, self.p, self.foam, self.abs_count, self.abs_stats,
                    self.abs_by_span, self.base_abs_count, self.base_abs_stats, self.absorbed_by_span_ml):
            arr.zero_()
        if self.motion:
            self.motion.reset()
        v0 = min(self.spec.initial_ml * 1.0e-6, self.profile.max_vol_m3)
        if v0 > 1.0e-12:
            self.crema.fill_(1.0)
        else:
            self.crema.zero_()
        z0, r0, c1, c2 = self.profile.at_volume(v0)
        s = np.zeros(14, dtype=np.float32)
        s[self.S_VOL], s[self.S_Z_SURF], s[self.S_R_SURF], s[self.S_C1], s[self.S_C2] = v0, z0, r0, c1, c2
        self._host_scalars = s
        self._sync_scalars_to_device()
        self.revision += 1

    @property
    def volume_m3(self) -> float:
        return float(self._host_scalars[self.S_VOL])

    def absorb_substep(self, flags, x, v, poses, spacing, region, span_of):
        if self.motion:
            self.motion.region = region
        wp.launch(
            absorb_into_surface, len(x),
            [flags, x, v, poses, spacing, region, span_of, self.span_role, self.scalars,
             self.cavity.body, self.cavity_idx,
             self.profile.up, float(self.profile.sign), self.profile.a1, self.profile.a2,
             self.profile.floor, float(self.profile.floor_top), float(self.profile.max_vol_m3),
             self.motion.held if self.motion else self.no_hold,
             self.abs_count, self.abs_stats, self.abs_by_span,
             self.base_abs_count, self.base_abs_stats],
            device=self.device,
        )

    def step_surface(self, dt: float, state=None):
        n_abs = int(self.abs_count.numpy()[0])
        n_base = int(self.base_abs_count.numpy()[0])
        s = self._host_scalars
        vol_prev = float(s[self.S_VOL])
        vol_frame = vol_base_frame = imp_x = imp_y = f_float = vx_target = vy_target = 0.0

        if n_abs > 0 or n_base > 0:
            counts = self.abs_by_span.numpy()
            if self.motion:
                quantum = np.rint(self.entity_spacings**3 * 1e12).astype(np.int64)
                self.motion.received.assign(self.motion.received.numpy() + counts @ quantum)
            span_ml = counts.astype(np.float64) * (self.entity_spacings ** 3) * 1.0e6
            vol_ml_frame = float(span_ml.sum())
            vol_total_frame = vol_ml_frame * 1.0e-6
            prev_span = self.absorbed_by_span_ml.numpy().astype(np.float64)
            self.absorbed_by_span_ml.assign((prev_span + span_ml).astype(np.float32))
            s[self.S_VOL] = min(s[self.S_VOL] + vol_total_frame, self.profile.max_vol_m3)
            s[self.S_ABS_ML] += vol_ml_frame
            s[self.S_Z_SURF], s[self.S_R_SURF], s[self.S_C1], s[self.S_C2] = self.profile.at_volume(s[self.S_VOL])

            if n_base == 0:
                vol_frame = vol_total_frame
            else:
                vol_base_frame = float(span_ml[self._span_role_np == ROLE_BASE].sum()) * 1.0e-6
                vol_frame = float(span_ml[self._span_role_np == ROLE_SURFACE].sum()) * 1.0e-6

            if n_abs > 0:
                stats = self.abs_stats.numpy().astype(np.float64) * 1.0e-9
                imp_x, imp_y = float(stats[0] / n_abs), float(stats[1] / n_abs)
                mean_vx, mean_vy, mean_vz = float(stats[2] / n_abs), float(stats[3] / n_abs), float(stats[4] / n_abs)
                if n_abs >= 2:
                    if s[self.S_HAS_PREV] > 0.5 and dt > 1.0e-6:
                        raw_vx = max(-0.45, min(0.45, (imp_x - s[self.S_PREV_X]) / dt))
                        raw_vy = max(-0.45, min(0.45, (imp_y - s[self.S_PREV_Y]) / dt))
                        # Momentum-consistent projection: a collapsing parabolic arc during tilt-back retreats opposite
                        # to the falling particles' horizontal velocity (phase velocity, not material drag); zero any
                        # component opposing (mean_vx, mean_vy).
                        mv2 = mean_vx * mean_vx + mean_vy * mean_vy
                        if mv2 > 1.0e-4:
                            dot = raw_vx * mean_vx + raw_vy * mean_vy
                            if dot < 0.0:
                                raw_vx -= (dot / mv2) * mean_vx
                                raw_vy -= (dot / mv2) * mean_vy
                        blend = min(1.0, dt * 12.0) * min(1.0, n_abs / 8.0)
                        s[self.S_VX_EMA] = (1.0 - blend) * s[self.S_VX_EMA] + blend * raw_vx
                        s[self.S_VY_EMA] = (1.0 - blend) * s[self.S_VY_EMA] + blend * raw_vy
                    else:
                        s[self.S_VX_EMA] = s[self.S_VY_EMA] = 0.0
                    s[self.S_PREV_X], s[self.S_PREV_Y], s[self.S_HAS_PREV] = imp_x, imp_y, 1.0
                arg = max(-40.0, min(40.0, (mean_vz - self.spec.v_crit_mps) / self.spec.v_width_mps))
                f_float = 1.0 / (1.0 + math.exp(arg))
                vx_target = 0.008 * mean_vx + 0.50 * f_float * s[self.S_VX_EMA]
                vy_target = 0.008 * mean_vy + 0.50 * f_float * s[self.S_VY_EMA]
            s[self.S_IDLE_STEPS] = 0.0
        else:
            s[self.S_IDLE_STEPS] += 1.0
            if s[self.S_IDLE_STEPS] > 4.0:
                s[self.S_HAS_PREV] = s[self.S_VX_EMA] = s[self.S_VY_EMA] = 0.0

        self.abs_count.zero_()
        self.abs_stats.zero_()
        self.abs_by_span.zero_()
        self.base_abs_count.zero_()
        self.base_abs_stats.zero_()
        drift = self.motion.advance(state, dt) if self.motion else None
        moving = drift is not None and np.linalg.norm(drift) > 1e-7
        self._sync_scalars_to_device()
        if not moving and n_abs == 0 and n_base == 0 and s[self.S_IDLE_STEPS] > 180.0:
            return

        r_surf = max(float(s[self.S_R_SURF]), 1.0e-4)
        nv, nd = self.spec.vel_n, self.spec.dye_n
        dx_vel, dx_dye = (2.0 * r_surf) / nv, (2.0 * r_surf) / nd

        wp.launch(splat_vel_grid, (nv, nv),
                  [n_abs, imp_x, imp_y, f_float, vx_target, vy_target, r_surf,
                   vol_frame, self.spec.jet_radius_m, self.spec.layer_thickness_m, nv,
                   self.v_foam, self.v_sub, self.v_alpha, self.v_vx, self.v_vy], device=self.device)
        wp.launch(splat_dye_grid, (nd, nd),
                  [n_abs, imp_x, imp_y, f_float, r_surf,
                   vol_frame, self.spec.jet_radius_m, self.spec.layer_thickness_m, nd,
                   self.d_foam, self.d_sub], device=self.device)
        wp.launch(advect_vel_and_shear, (nv, nv),
                  [self.u, self.v, self.v_alpha, self.v_vx, self.v_vy, self.u_tmp, self.v_tmp,
                   dt, dx_vel, self.spec.drag_rate, nv], device=self.device)
        wp.copy(self.u, self.u_tmp)
        wp.copy(self.v, self.v_tmp)

        self.src_sum.zero_()
        self.disk_cnt.zero_()
        wp.launch(compute_divergence, (nv, nv),
                  [self.u, self.v, self.v_foam, self.v_sub, self.div, self.src_sum, self.disk_cnt,
                   dx_vel, dt, self.spec.spread_gain, self.spec.sub_spread_gain, nv], device=self.device)
        wp.launch(zero_mean_divergence, (nv, nv), [self.div, self.src_sum, self.disk_cnt, nv], device=self.device)
        for _ in range(self.spec.sor_iterations):
            wp.launch(rb_sor_pressure, (nv, nv), [self.p, self.div, dx_vel, 1.72, 0, nv], device=self.device)
            wp.launch(rb_sor_pressure, (nv, nv), [self.p, self.div, dx_vel, 1.72, 1, nv], device=self.device)
        wp.launch(project_velocity, (nv, nv), [self.u, self.v, self.p, dx_vel, nv], device=self.device)
        wp.launch(add_plunge_wake, (nv, nv),
                  [self.u, self.v, self.u_wake, self.v_wake, self.u_tot, self.v_tot,
                   n_abs, imp_x, imp_y, f_float, 1.18 * float(s[self.S_VX_EMA]), 1.18 * float(s[self.S_VY_EMA]),
                   r_surf, vol_frame, self.spec.jet_radius_m, self.spec.layer_thickness_m, dt, self.spec.drag_rate, nv],
                  device=self.device)

        if moving:
            wp.launch(transport, (nv, nv), [self.u_tot, self.v_tot, *drift], device=self.device)

        wp.launch(advect_dye_semilag, (nd, nd), [self.foam, self.u_tot, self.v_tot, self.foam_fwd, dt, dx_dye, nd, nv], device=self.device)
        wp.launch(advect_dye_semilag, (nd, nd), [self.foam_fwd, self.u_tot, self.v_tot, self.foam_bwd, -dt, dx_dye, nd, nv], device=self.device)
        wp.launch(maccormack_dye_deposit, (nd, nd),
                  [self.foam, self.foam_fwd, self.foam_bwd, self.u_tot, self.v_tot, self.d_foam, self.d_sub,
                   self.foam_fwd, dt, dx_dye, self.spec.dep_gain, 1, nd, nv], device=self.device)
        wp.copy(self.foam, self.foam_fwd)

        wp.launch(advect_dye_semilag, (nd, nd), [self.crema, self.u_tot, self.v_tot, self.crema_fwd, dt, dx_dye, nd, nv], device=self.device)
        wp.launch(advect_dye_semilag, (nd, nd), [self.crema_fwd, self.u_tot, self.v_tot, self.crema_bwd, -dt, dx_dye, nd, nv], device=self.device)
        wp.launch(maccormack_dye_deposit, (nd, nd),
                  [self.crema, self.crema_fwd, self.crema_bwd, self.u_tot, self.v_tot, self.d_foam, self.d_sub,
                   self.crema_fwd, dt, dx_dye, self.spec.dep_gain, 0, nd, nv], device=self.device)
        wp.copy(self.crema, self.crema_fwd)

        if n_base > 0 and vol_base_frame > 0.0:
            alpha_base = 1.0 if vol_prev <= 1.0e-12 else min(1.0, vol_base_frame / max(float(s[self.S_VOL]), 1.0e-12))
            wp.launch(replenish_base_crema, (nd, nd), [self.crema, float(alpha_base), nd], device=self.device)

        if moving or n_abs > 0 or n_base > 0 or s[self.S_IDLE_STEPS] <= 30.0:
            self.revision += 1

    def write_vertices(self, state_or_poses, out_verts, offset: int = 0):
        poses = getattr(state_or_poses, 'body_q', state_or_poses)
        s = self._host_scalars
        if float(s[self.S_VOL]) <= 1.0e-12:
            z_draw, r_draw = float(self.profile.floor_top), 0.0
        else:
            z_draw = max(float(s[self.S_Z_SURF]), float(self.profile.floor_top) + 0.0003)
            r_draw = float(s[self.S_R_SURF])
        wp.launch(
            write_surface_disk_vertices, len(self.disk_xy_np),
            [self.disk_xy, poses, self.cavity.body,
             self.profile.up, float(self.profile.sign), self.profile.a1, self.profile.a2,
             float(s[self.S_C1]), float(s[self.S_C2]), z_draw,
             r_draw, wp.vec2(*s[12:14]), int(offset), out_verts],
            device=out_verts.device,
        )

    def render_rgb(self) -> np.ndarray:
        return shade_surface_rgb(self.foam.numpy(), self.crema.numpy(), self.spec)

    def checkpoint_arrays(self) -> dict:
        p = f'surface.{self.name}'
        return {
            **({f'{p}.held': self.motion.held, f'{p}.motion': self.motion.history,
                f'{p}.spilled': self.motion.spilled, f'{p}.received': self.motion.received} if self.motion else {}),
            f'{p}.u': self.u, f'{p}.v': self.v, f'{p}.u_wake': self.u_wake, f'{p}.v_wake': self.v_wake, f'{p}.p': self.p,
            f'{p}.foam': self.foam, f'{p}.crema': self.crema,
            f'{p}.scalars': self.scalars, f'{p}.absorbed_by_span_ml': self.absorbed_by_span_ml,
        }

    def ledger(self) -> dict:
        """EFF-02 row: the layer's start volume plus the particle volume it absorbed, less what it spilled, is what it
        holds (exact nL for a tilting layer, else float mL; a layer filled to its container's max keeps no overflow)."""
        if self.motion:
            return dict(quantity=f'{self.name} volume', unit='nL', initial=int(self.motion.initial),
                        sources=int(self.motion.received.numpy()[0]), sinks=int(self.motion.spilled.numpy()[0]),
                        parts=dict(layer=int(self.motion.volumes().sum()) + int(self.motion.residue)), tol_abs=0)
        s = self._host_scalars
        return dict(quantity=f'{self.name} volume', unit='mL', initial=float(self.spec.initial_ml),
                    sources=float(s[self.S_ABS_ML]), sinks=0., parts=dict(layer=float(s[self.S_VOL]) * 1.0e6), tol_abs=1.0e-3)

    def snapshot(self) -> dict:
        s = self._host_scalars
        vol_m3 = float(s[self.S_VOL])
        vol_ml = vol_m3 * 1.0e6
        by_span = self.absorbed_by_span_ml.numpy().astype(np.float64)
        base_ml = float(by_span[self._span_role_np == ROLE_BASE].sum()) if len(by_span) else 0.0
        surf_ml = float(by_span[self._span_role_np == ROLE_SURFACE].sum()) if len(by_span) else 0.0
        r_cur = 0.0 if vol_m3 <= 1.0e-12 else float(s[self.S_R_SURF])
        level_m = 0.0 if vol_m3 <= 1.0e-12 else float(s[self.S_Z_SURF] - self.profile.floor)
        metrics = pattern_metrics(self.foam.numpy(), float(s[self.S_R_SURF]))
        return {
            **(dict(spilled_nl=int(self.motion.spilled.numpy()[0]), absorbed_nl=int(self.motion.received.numpy()[0]),
                    volume_nl=int(self.motion.volumes().sum()) + self.motion.residue,
                    rim_rise_m=float(np.linalg.norm(s[12:14]) * self.profile.r[-1])) if self.motion else {}),
            'container': self.cavity.name,
            'volume_ml': round(vol_ml, 3),
            'initial_ml': round(self.motion.initial*1e-6 if self.motion else float(self.spec.initial_ml), 3),
            'absorbed_ml': round(float(s[self.S_ABS_ML]), 3),
            'base_absorbed_ml': round(base_ml, 3),
            'surface_absorbed_ml': round(surf_ml, 3),
            'max_ml': round(float(self.profile.max_ml), 3),
            'fill_fraction': round(vol_ml / max(self.profile.max_ml, 1.0e-6), 4),
            'level_m': round(level_m, 5),
            'radius_m': round(r_cur, 5),
            **metrics,
        }


class SurfaceFluidSystem:
    """Collection of all 2D SurfaceFluidLayers in a particle scene."""

    def __init__(self, model, specs, cavities, spans, entities, entity_specs, shapes=None, shape_ids=None):
        self.model, self.device = model, model.device
        cav_by_name = {c.name: (i, c) for i, c in enumerate(cavities)}
        span_of = np.full(model.particle_count, -1, dtype=np.int32)
        for idx, (_, start, end) in enumerate(spans):
            span_of[start:end] = idx
        self.span_of = wp.array(span_of, dtype=int, device=self.device)
        self.spans = tuple(spans)
        entity_materials = [e.material for e in entities]
        entity_spacings = [s for _, s, _ in entity_specs]
        shape_body = model.shape_body.numpy() if (shapes is not None and shape_ids is not None) else None
        layers = []
        for sf in specs:
            if sf.container not in cav_by_name:
                raise ValueError(f'surface_fluid {sf.name}: container {sf.container} has no cavity')
            cav_idx, cav = cav_by_name[sf.container]
            body_ids = shape_ids[shape_body[shape_ids] == cav.body] if shape_body is not None else None
            layers.append(SurfaceFluidLayer(
                sf, cav, cav_idx, spans, entity_materials, entity_spacings, self.device,
                shapes=shapes, body_shape_ids=body_ids,
            ))
            if sf.spill_pool:
                i = next((i for i, e in enumerate(entities) if e.name == sf.spill_pool), None)
                if i is None or not getattr(entities[i].fill, 'parked', False) or entity_specs[i][0].solver != 'pbf':
                    raise ValueError('spill_pool requires a parked PBF particle entity')
                layer = layers[-1]
                spacing = np.empty(model.particle_count)
                for (_, a, b), h in zip(spans, entity_spacings):
                    spacing[a:b] = h
                layer.motion = FilmMotion(layer, spans[i][1:], model.particle_flags, spacing,
                                          round(min(sf.initial_ml, layer.profile.max_ml)*1e6),
                                          model.body_com.numpy()[cav.body], model.gravity.numpy()[0])
        self.layers = tuple(layers)

    def reset(self):
        for layer in self.layers:
            layer.reset()

    @staticmethod
    def sources() -> dict:
        """sha256 of the code that defines this effect's carried state (this module and its kernels), by role, so the
        particle checkpoint pins them wherever the files live."""
        files = dict(system=inspect.getfile(SurfaceFluidSystem), kernels=inspect.getfile(add_body_weight.func),
                     tilt=inspect.getfile(FilmMotion))
        return {role: hashlib.sha256(Path(path).read_bytes()).hexdigest() for role, path in files.items()}

    def on_restore(self):
        for layer in self.layers:
            layer.on_restore()

    def absorb_substep(self, x, v, poses, spacing, region):
        flags = self.model.particle_flags
        for layer in self.layers:
            layer.absorb_substep(flags, x, v, poses, spacing, region, self.span_of)

    def step_frame(self, dt: float, state=None):
        for layer in self.layers:
            layer.step_surface(dt, state)

    def apply_two_way_weight(self, body_f, g_mag: float = 9.81):
        for layer in self.layers:
            wp.launch(add_body_weight, 1, [body_f, layer.scalars, layer.cavity.body, float(layer.density * g_mag)],
                      device=self.device)

    def weight_forces_dict(self, g_mag: float = 9.81) -> dict:
        labels, out = self.model.body_label, {}
        for layer in self.layers:
            b = layer.cavity.body
            if 0 <= b < len(labels):
                out[labels[b]] = [0.0, 0.0, -layer.density * layer.volume_m3 * g_mag]
        return out

    def absorbed_volumes_ml(self) -> dict:
        out = {}
        for layer in self.layers:
            vals = layer.absorbed_by_span_ml.numpy()
            if layer.motion:
                held = layer.motion.volumes()
                vals = [(held[a:b].sum() + (layer.motion.residue if name == layer.spec.spill_pool else 0))*1e-6
                        for name, a, b in self.spans]
            for idx, (ename, _, _) in enumerate(self.spans):
                if idx < len(vals) and vals[idx] > 0.0:
                    out[(ename, layer.cavity.name)] = float(vals[idx])
        return out

    def checkpoint_arrays(self) -> dict:
        out = {}
        for layer in self.layers:
            out.update(layer.checkpoint_arrays())
        return out

    def snapshot(self) -> dict:
        return {layer.name: layer.snapshot() for layer in self.layers}

    def render_meshes(self) -> tuple:
        return tuple(
            (layer.name, len(layer.disk_xy_np), layer.disk_tris_np, layer.disk_uv_np, tuple(layer.spec.base_color))
            for layer in self.layers
        )


from ars.base.contracts.physics.effects import SURFACE_FLUID, Effect


class SurfaceFluidEffect(Effect):
    """Execution effect hook running the 2D surface PDE once per control step (outside CUDA graph) and exposing
    the live ``SurfaceFluidSystem`` to renderers via ``effect(execution, 'surface_fluid').render()``."""

    info = SURFACE_FLUID
    checks_every_step = True

    def __init__(self, execution):
        self.execution = execution
        self.system = getattr(execution.solver, 'surface_fluids', None)

    def start(self, states):
        pass

    def carry_from(self, previous, mapping):
        source = previous.system.checkpoint_arrays()
        for name, dest in self.system.checkpoint_arrays().items():
            wp.copy(dest, source[name])
        self.system.on_restore()

    def after_control(self, state, dt):
        if self.system is not None:
            self.system.step_frame(dt, state)

    def render(self):
        return self.system

    def invariants(self, state):
        """EFF-02: each surface layer's volume ledger (SurfaceFluidLayer.ledger)."""
        layers = self.system.layers if self.system is not None else ()
        return dict(ledger=[layer.ledger() for layer in layers], bounds=[], rest={}, transitions=[], drawn={})

    def snapshot(self):
        return None

    def checkpoint(self, execution, providers):
        return None

    def diagnostics(self):
        return None

    def close(self):
        pass
