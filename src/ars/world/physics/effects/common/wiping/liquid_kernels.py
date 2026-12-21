"""GPU/CPU Warp kernels for liquid-particle stain deposition (consuming or non-consuming) and flow-driven rinsing.

All accumulation uses quantized int64 atomics and deterministic two-pass capacity scaling so parallel updates across
particles are associative, commutative, and bit-identical across checkpoint restores."""
import warp as wp

from ars.world.physics.core.particles.geometry import Shapes, distance_within
from ars.world.physics.core.particles.lifecycle import PARK_Z, VOL_SCALE
from ars.world.physics.core.particles.measures import ACTIVE
from ars.world.physics.effects.common.wiping.wipe_kernels import Atlas, point_velocity

QUANT_SCALE = wp.constant(1.0e9)
INV_QUANT_SCALE = wp.constant(1.0e-9)
INV_VOL_SCALE = wp.constant(1.0e-12)
CONTACT_BAND_RATIO = wp.constant(0.75)  # PBF wall particles settle at d ~= 0.50-0.55 * spacing


@wp.kernel
def liquid_surface_contacts(
    atlas: Atlas,
    shapes: Shapes,
    shape_index: int,
    poses: wp.array(dtype=wp.transform),
    twists: wp.array(dtype=wp.spatial_vector),
    com: wp.array(dtype=wp.vec3),
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=int),
    spacing: wp.array(dtype=float),
    start: int,
    mode: int,  # 0 = deposit (non-consuming), 1 = rinse
    radius: float,
    min_speed: float,
    dt: float,
    step_film_q: wp.array(dtype=wp.int64),
    step_flux_q: wp.array(dtype=wp.int64),
):
    i = start + wp.tid()
    s = spacing[i]
    if s <= 0.0 or (flags[i] & ACTIVE) == 0:
        return
    body = shapes.body[shape_index]
    pose = shapes.local[shape_index]
    if body >= 0:
        pose = poses[body] * pose
    inv_pose = wp.transform_inverse(pose)
    p_w = particle_q[i]
    local_p = wp.transform_point(inv_pose, p_w)
    band = CONTACT_BAND_RATIO * s
    d, local_n = distance_within(
        shapes.kind[shape_index], shapes.scale[shape_index], shapes.mesh[shape_index],
        local_p, band + 0.012,
    )
    if d > band or d < -band:
        return
    v_surf = point_velocity(body, p_w, poses, twists, com)
    local_v = wp.transform_vector(inv_pose, particle_qd[i] - v_surf)
    vn_dot = wp.dot(local_v, local_n)
    v_t = local_v - local_n * vn_dot
    v_in = wp.max(0.0, -vn_dot)
    v_flow = wp.sqrt(wp.dot(v_t, v_t) + v_in * v_in)

    vol = s * s * s
    inv_r2 = 1.0 / (radius * radius)
    norm_coeff = 2.0 / (wp.pi * radius * radius)

    if mode == 0:  # deposit (non-consuming)
        if min_speed > 0.0 and v_flow < min_speed:
            return
        for j in wp.hash_grid_query(atlas.grid, local_p, radius):
            if wp.dot(atlas.normals[j], local_n) <= 0.5:
                continue
            r2 = wp.length_sq(atlas.points[j] - local_p)
            if r2 < radius * radius:
                h = vol * norm_coeff * (1.0 - r2 * inv_r2)
                q = wp.int64(wp.rint(h * QUANT_SCALE))
                if q > wp.int64(0):
                    wp.atomic_add(step_film_q, atlas.indices[j], q)
    else:  # rinse
        if v_flow <= min_speed:
            return
        excess = v_flow - min_speed
        slip = dt * v_t
        slen = wp.length(slip)
        if slen > 0.0:
            sdir = slip / slen
        else:
            sdir = wp.vec3(0.0)
        for j in wp.hash_grid_query(atlas.grid, local_p - 0.5 * slip, radius + 0.5 * slen):
            if wp.dot(atlas.normals[j], local_n) <= 0.5:
                continue
            delta = atlas.points[j] - local_p
            if slen > 0.0:
                proj = wp.clamp(wp.dot(delta, sdir), -slen, 0.0)
                r2 = wp.length_sq(delta - proj * sdir)
            else:
                r2 = wp.length_sq(delta)
            if r2 < radius * radius:
                h = vol * norm_coeff * (1.0 - r2 * inv_r2)
                qh = wp.int64(wp.rint(h * QUANT_SCALE))
                qf = wp.int64(wp.rint(h * excess * QUANT_SCALE))
                idx = atlas.indices[j]
                if qh > wp.int64(0):
                    wp.atomic_add(step_film_q, idx, qh)
                if qf > wp.int64(0):
                    wp.atomic_add(step_flux_q, idx, qf)


@wp.kernel
def apply_liquid_deposit(
    atlas: Atlas,
    color_map: wp.array(dtype=wp.vec3),
    step_film_q: wp.array(dtype=wp.int64),
    rate: float,
    radius: float,
    min_vol_m3: float,
    max_level: float,
    dt: float,
    liquid_color: wp.vec3,
):
    idx = wp.tid()
    q = step_film_q[idx]
    if q <= wp.int64(0):
        return
    step_film_q[idx] = wp.int64(0)
    h = float(q) * INV_QUANT_SCALE
    if min_vol_m3 > 0.0 and h * (0.5 * wp.pi * radius * radius) < min_vol_m3:
        return
    old_m = atlas.mask[idx]
    new_m = wp.min(max_level, old_m + rate * h * dt)
    eff = new_m - old_m
    if eff > 0.0:
        if old_m <= 1.0e-6:
            color_map[idx] = liquid_color
        else:
            w = eff / new_m
            color_map[idx] = (1.0 - w) * color_map[idx] + w * liquid_color
        atlas.mask[idx] = new_m
        wp.atomic_add(atlas.revision, 0, 1)


@wp.kernel
def apply_liquid_rinse(
    atlas: Atlas,
    step_film_q: wp.array(dtype=wp.int64),
    step_flux_q: wp.array(dtype=wp.int64),
    rate: float,
    radius: float,
    min_vol_m3: float,
    dt: float,
):
    idx = wp.tid()
    qh = step_film_q[idx]
    qf = step_flux_q[idx]
    if qh <= wp.int64(0) and qf <= wp.int64(0):
        return
    step_film_q[idx] = wp.int64(0)
    step_flux_q[idx] = wp.int64(0)
    if qf <= wp.int64(0):
        return
    h = float(qh) * INV_QUANT_SCALE
    if min_vol_m3 > 0.0 and h * (0.5 * wp.pi * radius * radius) < min_vol_m3:
        return
    flux = float(qf) * INV_QUANT_SCALE
    old_m = atlas.mask[idx]
    if old_m <= 0.0:
        return
    new_m = wp.max(0.0, old_m - rate * flux * dt)
    if new_m < old_m:
        atlas.mask[idx] = new_m
        wp.atomic_add(atlas.revision, 0, 1)


# --- Consuming deposit kernels (deterministic 4-pass capacity-capped absorption) ---

@wp.kernel
def liquid_deposit_want(
    atlas: Atlas,
    shapes: Shapes,
    shape_index: int,
    poses: wp.array(dtype=wp.transform),
    twists: wp.array(dtype=wp.spatial_vector),
    com: wp.array(dtype=wp.vec3),
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=int),
    spacing: wp.array(dtype=float),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    start: int,
    radius: float,
    min_speed: float,
    rate: float,
    absorbency: float,
    dt: float,
    step_film_q: wp.array(dtype=wp.int64),
    step_want_q: wp.array(dtype=wp.int64),
    hit_texel: wp.array(dtype=int),
    hit_wsum: wp.array(dtype=float),
    hit_local_p: wp.array(dtype=wp.vec3),
    hit_local_n: wp.array(dtype=wp.vec3),
):
    tid = wp.tid()
    hit_texel[tid] = -1
    hit_wsum[tid] = 0.0
    if absorbency <= 0.0:
        return
    i = start + tid
    s = spacing[i]
    if s <= 0.0 or (flags[i] & ACTIVE) == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    body = shapes.body[shape_index]
    pose = shapes.local[shape_index]
    if body >= 0:
        pose = poses[body] * pose
    inv_pose = wp.transform_inverse(pose)
    p_w = particle_q[i]
    local_p = wp.transform_point(inv_pose, p_w)
    band = CONTACT_BAND_RATIO * s
    d, local_n = distance_within(
        shapes.kind[shape_index], shapes.scale[shape_index], shapes.mesh[shape_index],
        local_p, band + 0.012,
    )
    if d > band or d < -band:
        return
    if min_speed > 0.0:
        v_surf = point_velocity(body, p_w, poses, twists, com)
        local_v = wp.transform_vector(inv_pose, particle_qd[i] - v_surf)
        vn_dot = wp.dot(local_v, local_n)
        v_t = local_v - local_n * vn_dot
        v_in = wp.max(0.0, -vn_dot)
        if wp.sqrt(wp.dot(v_t, v_t) + v_in * v_in) < min_speed:
            return

    vol = float(rq) * INV_VOL_SCALE
    r2_max = radius * radius
    inv_r2 = 1.0 / r2_max
    norm_coeff = 2.0 / (wp.pi * r2_max)
    best_idx = int(-1)
    best_r2 = r2_max
    w_sum = float(0.0)
    for j in wp.hash_grid_query(atlas.grid, local_p, radius):
        if wp.dot(atlas.normals[j], local_n) <= 0.5:
            continue
        r2 = wp.length_sq(atlas.points[j] - local_p)
        if r2 < r2_max:
            w = 1.0 - r2 * inv_r2
            w_sum += w
            idx = atlas.indices[j]
            if r2 < best_r2:
                best_r2 = r2
                best_idx = idx
            h = vol * norm_coeff * w
            qh = wp.int64(wp.rint(h * QUANT_SCALE))
            if qh > wp.int64(0):
                wp.atomic_add(step_film_q, idx, qh)
    if best_idx < 0 or w_sum <= 0.0:
        return
    hit_texel[tid] = best_idx
    hit_wsum[tid] = w_sum
    hit_local_p[tid] = local_p
    hit_local_n[tid] = local_n
    iq = init_vol_q[i]
    qw = wp.min(rq, wp.int64(wp.rint(float(iq) * rate * s * absorbency * dt)))
    if qw <= wp.int64(0) and absorbency > 0.0 and rate > 0.0:
        qw = wp.int64(1)
    qw = wp.min(rq, qw)
    if qw > wp.int64(0):
        wp.atomic_add(step_want_q, best_idx, qw)


@wp.kernel
def liquid_deposit_scale(
    texel_area: wp.array(dtype=float),
    absorbed_vol: wp.array(dtype=float),
    step_film_q: wp.array(dtype=wp.int64),
    step_want_q: wp.array(dtype=wp.int64),
    radius: float,
    min_vol_m3: float,
    absorbency: float,
    absorption_depth_m: float,
    texel_scale: wp.array(dtype=float),
):
    idx = wp.tid()
    qw = step_want_q[idx]
    qh = step_film_q[idx]
    step_want_q[idx] = wp.int64(0)
    step_film_q[idx] = wp.int64(0)
    if qw <= wp.int64(0) or absorbency <= 0.0:
        texel_scale[idx] = 0.0
        return
    if min_vol_m3 > 0.0:
        h = float(qh) * INV_QUANT_SCALE
        if h * (0.5 * wp.pi * radius * radius) < min_vol_m3:
            texel_scale[idx] = 0.0
            return
    cap_vol = absorbency * absorption_depth_m * texel_area[idx]
    rem_cap = cap_vol - absorbed_vol[idx]
    if rem_cap <= 0.0:
        texel_scale[idx] = 0.0
        return
    want_vol = float(qw) * INV_VOL_SCALE
    if want_vol <= rem_cap:
        texel_scale[idx] = 1.0
    else:
        texel_scale[idx] = rem_cap / want_vol


@wp.kernel
def liquid_deposit_consume(
    atlas: Atlas,
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    flags: wp.array(dtype=int),
    spacing: wp.array(dtype=float),
    init_vol_q: wp.array(dtype=wp.int64),
    rem_q: wp.array(dtype=wp.int64),
    hit_texel: wp.array(dtype=int),
    hit_wsum: wp.array(dtype=float),
    hit_local_p: wp.array(dtype=wp.vec3),
    hit_local_n: wp.array(dtype=wp.vec3),
    texel_scale: wp.array(dtype=float),
    start: int,
    entity_idx: int,
    radius: float,
    rate: float,
    absorbency: float,
    dt: float,
    step_abs_q: wp.array(dtype=wp.int64),
    absorbed_stain_q: wp.array(dtype=wp.int64),
):
    tid = wp.tid()
    best_idx = hit_texel[tid]
    if best_idx < 0:
        return
    w_sum = hit_wsum[tid]
    if w_sum <= 0.0:
        return
    sc = texel_scale[best_idx]
    i = start + tid
    if sc <= 0.0 or (flags[i] & ACTIVE) == 0:
        return
    rq = rem_q[i]
    if rq <= wp.int64(0):
        return
    s = spacing[i]
    iq = init_vol_q[i]
    base_dq = wp.min(rq, wp.int64(wp.rint(float(iq) * rate * s * absorbency * dt)))
    if base_dq <= wp.int64(0) and absorbency > 0.0 and rate > 0.0:
        base_dq = wp.int64(1)
    base_dq = wp.min(rq, base_dq)
    q_total = base_dq if sc >= 0.999999 else wp.min(rq, wp.int64(wp.floor(float(base_dq) * sc)))
    if q_total <= wp.int64(0):
        return
    r_new = rq - q_total
    if r_new <= wp.max(wp.int64(1), iq // wp.int64(10000)) and sc >= 0.999999:
        q_total = rq
        r_new = wp.int64(0)
    rem_q[i] = r_new
    if r_new <= wp.int64(0):
        flags[i] = flags[i] & (~ACTIVE)
        particle_q[i] = wp.vec3(0.0, 0.0, PARK_Z)
        particle_qd[i] = wp.vec3(0.0)
    wp.atomic_add(absorbed_stain_q, entity_idx, q_total)
    dvol = float(q_total) * INV_VOL_SCALE

    local_p = hit_local_p[tid]
    local_n = hit_local_n[tid]
    r2_max = radius * radius
    inv_r2 = 1.0 / r2_max
    inv_wsum = 1.0 / w_sum
    for j in wp.hash_grid_query(atlas.grid, local_p, radius):
        if wp.dot(atlas.normals[j], local_n) <= 0.5:
            continue
        r2 = wp.length_sq(atlas.points[j] - local_p)
        if r2 < r2_max:
            frac = (1.0 - r2 * inv_r2) * inv_wsum
            qj = wp.int64(wp.rint(dvol * frac * VOL_SCALE))
            if qj > wp.int64(0):
                wp.atomic_add(step_abs_q, atlas.indices[j], qj)


@wp.kernel
def apply_liquid_deposit_absorbed(
    atlas: Atlas,
    color_map: wp.array(dtype=wp.vec3),
    texel_area: wp.array(dtype=float),
    absorbed_vol: wp.array(dtype=float),
    step_abs_q: wp.array(dtype=wp.int64),
    stain_depth_m: float,
    max_level: float,
    liquid_color: wp.vec3,
):
    idx = wp.tid()
    q = step_abs_q[idx]
    if q <= wp.int64(0):
        return
    step_abs_q[idx] = wp.int64(0)
    dvol = float(q) * INV_VOL_SCALE
    absorbed_vol[idx] = absorbed_vol[idx] + dvol
    area = texel_area[idx]
    if area <= 1.0e-12:
        return
    dm = (dvol / area) / stain_depth_m
    old_m = atlas.mask[idx]
    new_m = wp.min(max_level, old_m + dm)
    eff = new_m - old_m
    if eff > 0.0:
        if old_m <= 1.0e-6:
            color_map[idx] = liquid_color
        else:
            w = eff / new_m
            color_map[idx] = (1.0 - w) * color_map[idx] + w * liquid_color
        atlas.mask[idx] = new_m
        wp.atomic_add(atlas.revision, 0, 1)
