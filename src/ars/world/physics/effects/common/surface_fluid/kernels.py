"""Pure Warp kernels for 2D container free-surface fluid layers coupled to 3D PBF streams (CPU + CUDA)."""
import newton
import warp as wp

from ....core.particles.geometry import Shapes, distance

ACTIVE = wp.constant(int(newton.ParticleFlags.ACTIVE))
ROLE_NONE = wp.constant(0)
ROLE_BASE = wp.constant(1)
ROLE_SURFACE = wp.constant(2)


@wp.func
def inside_disk(ix: int, iy: int, n: int) -> bool:
    u = (float(ix) + 0.5) / float(n) * 2.0 - 1.0
    v = (float(iy) + 0.5) / float(n) * 2.0 - 1.0
    return (u * u + v * v) <= 0.992


@wp.func
def sample_bilinear(field: wp.array2d(dtype=float), x: float, y: float, n: int) -> float:
    xc = wp.clamp(x, 0.0, float(n - 1) - 1.0e-4)
    yc = wp.clamp(y, 0.0, float(n - 1) - 1.0e-4)
    x0 = int(wp.floor(xc))
    y0 = int(wp.floor(yc))
    x1 = wp.min(x0 + 1, n - 1)
    y1 = wp.min(y0 + 1, n - 1)
    fx = xc - float(x0)
    fy = yc - float(y0)
    v00 = field[y0, x0]
    v10 = field[y0, x1]
    v01 = field[y1, x0]
    v11 = field[y1, x1]
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)


@wp.func
def _body_sdf(shapes: Shapes, indices: wp.array(dtype=int), p: wp.vec3) -> float:
    d_min = float(1.0e10)
    for a in range(indices.shape[0]):
        s = indices[a]
        local = wp.transform_point(wp.transform_inverse(shapes.local[s]), p)
        d, _ = distance(shapes.kind[s], shapes.scale[s], shapes.mesh[s], local)
        if d < d_min:
            d_min = d
    return d_min


@wp.kernel
def measure_floor_top(
    shapes: Shapes,
    indices: wp.array(dtype=int),
    samples: wp.array(dtype=wp.vec2),
    z_lo_in: float,
    z_hi_in: float,
    up: int,
    sign: float,
    a1: int,
    a2: int,
    out_z: wp.array(dtype=float),
    out_valid: wp.array(dtype=int),
):
    """Bisect the exact collider floor top along up*sign at sampled floor interior points."""
    k = wp.tid()
    c1 = samples[k][0]
    c2 = samples[k][1]
    z_lo = float(z_lo_in)
    z_hi = float(z_hi_in)

    zl = z_lo * sign
    p_lo = wp.vec3(
        c1 if a1 == 0 else (c2 if a2 == 0 else zl),
        c1 if a1 == 1 else (c2 if a2 == 1 else zl),
        c1 if a1 == 2 else (c2 if a2 == 2 else zl),
    )
    zh = z_hi * sign
    p_hi = wp.vec3(
        c1 if a1 == 0 else (c2 if a2 == 0 else zh),
        c1 if a1 == 1 else (c2 if a2 == 1 else zh),
        c1 if a1 == 2 else (c2 if a2 == 2 else zh),
    )
    if _body_sdf(shapes, indices, p_lo) >= 0.0 or _body_sdf(shapes, indices, p_hi) < 0.0:
        out_valid[k] = 0
        out_z[k] = z_lo
        return
    for _ in range(20):
        z_mid = 0.5 * (z_lo + z_hi)
        zm = z_mid * sign
        p_mid = wp.vec3(
            c1 if a1 == 0 else (c2 if a2 == 0 else zm),
            c1 if a1 == 1 else (c2 if a2 == 1 else zm),
            c1 if a1 == 2 else (c2 if a2 == 2 else zm),
        )
        if _body_sdf(shapes, indices, p_mid) < 0.0:
            z_lo = z_mid
        else:
            z_hi = z_mid
    out_valid[k] = 1
    out_z[k] = z_hi


@wp.kernel
def absorb_into_surface(
    flags: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    poses: wp.array(dtype=wp.transform),
    spacing: wp.array(dtype=float),
    region: wp.array(dtype=int),
    span_of: wp.array(dtype=int),
    span_role: wp.array(dtype=int),
    scalars: wp.array(dtype=float),
    body: int,
    cavity_idx: int,
    up: int,
    sign: float,
    a1: int,
    a2: int,
    floor_val: float,
    floor_top: float,
    max_vol_m3: float,
    held: wp.array(dtype=int),
    abs_count: wp.array(dtype=int),
    abs_stats: wp.array(dtype=wp.int64),
    abs_by_span: wp.array(dtype=int),
    base_abs_count: wp.array(dtype=int),
    base_abs_stats: wp.array(dtype=wp.int64),
):
    """Absorb active PBF particles inside the target cavity into base or surface phases (CUDA-graph safe)."""
    i = wp.tid()
    if scalars[0] >= max_vol_m3 or (flags[i] & ACTIVE) == 0:
        return
    sp = span_of[i]
    if sp < 0:
        return
    role = span_role[sp]
    if role == ROLE_NONE:
        return
    if region[i] != cavity_idx:
        return
    inv_t = wp.transform_inverse(poses[body])
    p_loc = wp.transform_point(inv_t, x[i])
    z_val = p_loc[up] * sign
    s = spacing[i]
    z_surf_local = scalars[8]
    r_surf = scalars[9]
    center_t1 = scalars[10]
    center_t2 = scalars[11]
    z_surf_local += scalars[12]*(p_loc[a1]-center_t1) + scalars[13]*(p_loc[a2]-center_t2)
    z_band = wp.max(z_surf_local, floor_top)
    if z_val < floor_val - 2.0 * s:
        return
    dx1 = p_loc[a1] - center_t1
    dx2 = p_loc[a2] - center_t2
    r2 = dx1 * dx1 + dx2 * dx2

    if role == ROLE_SURFACE:
        if z_val > z_band + 0.65 * s:
            return
        if r2 > (r_surf + 0.5 * s) * (r_surf + 0.5 * s):
            return
        v_loc = wp.transform_vector(inv_t, v[i])
        v_down = wp.max(0.0, -v_loc[up] * sign)

        if held.shape[0]:
            held[i] = 1
        flags[i] = flags[i] & (~ACTIVE)
        x[i] = wp.vec3(0.0, 0.0, -50.0)
        v[i] = wp.vec3(0.0)
        wp.atomic_add(abs_count, 0, 1)
        wp.atomic_add(abs_by_span, sp, 1)
        wp.atomic_add(abs_stats, 0, wp.int64(wp.round(dx1 * 1.0e9)))
        wp.atomic_add(abs_stats, 1, wp.int64(wp.round(dx2 * 1.0e9)))
        wp.atomic_add(abs_stats, 2, wp.int64(wp.round(v_loc[a1] * 1.0e9)))
        wp.atomic_add(abs_stats, 3, wp.int64(wp.round(v_loc[a2] * 1.0e9)))
        wp.atomic_add(abs_stats, 4, wp.int64(wp.round(v_down * 1.0e9)))
    else:
        # Base phase: absorb at surface/floor band, or when settled in a 3D pool inside the cavity.
        in_surface_band = (z_val <= z_band + 0.65 * s) and (r2 <= (r_surf + 0.5 * s) * (r_surf + 0.5 * s))
        if not in_surface_band:
            if z_val > z_band + 2.0 * s or r2 > (r_surf + 1.5 * s) * (r_surf + 1.5 * s):
                return
            v_loc = wp.transform_vector(inv_t, v[i])
            v_down = wp.max(0.0, -v_loc[up] * sign)
            if v_down >= 0.20 or wp.length(v_loc) >= 0.30:
                return
        if held.shape[0]:
            held[i] = 1
        flags[i] = flags[i] & (~ACTIVE)
        x[i] = wp.vec3(0.0, 0.0, -50.0)
        v[i] = wp.vec3(0.0)
        wp.atomic_add(base_abs_count, 0, 1)
        wp.atomic_add(abs_by_span, sp, 1)
        wp.atomic_add(base_abs_stats, 0, wp.int64(wp.round(dx1 * 1.0e9)))
        wp.atomic_add(base_abs_stats, 1, wp.int64(wp.round(dx2 * 1.0e9)))


@wp.kernel
def splat_vel_grid(
    n_abs: int, imp_x: float, imp_y: float, f_float: float, vx_target: float, vy_target: float,
    r_surf: float, vol_total: float, r_jet: float, h_layer: float, nv: int,
    v_foam: wp.array2d(dtype=float), v_sub: wp.array2d(dtype=float), v_alpha: wp.array2d(dtype=float),
    v_vx: wp.array2d(dtype=float), v_vy: wp.array2d(dtype=float),
):
    iy, ix = wp.tid()
    if n_abs <= 0 or r_surf <= 1.0e-5:
        v_foam[iy, ix] = 0.0
        v_sub[iy, ix] = 0.0
        v_alpha[iy, ix] = 0.0
        v_vx[iy, ix] = 0.0
        v_vy[iy, ix] = 0.0
        return
    u = (float(ix) + 0.5) / float(nv) * 2.0 - 1.0
    v = (float(iy) + 0.5) / float(nv) * 2.0 - 1.0
    dx = u * r_surf - imp_x
    dy = v * r_surf - imp_y
    # Continuity narrowing: faster high-pour stream contracts as it falls, forming a focused cutting jet.
    r_eff = r_jet * (0.62 + 0.38 * f_float)
    q2 = (dx * dx + dy * dy) / (r_eff * r_eff)
    peak = vol_total / (wp.pi * r_eff * r_eff * h_layer)
    w = peak * wp.exp(-q2 * q2)
    v_foam[iy, ix] = f_float * w
    v_sub[iy, ix] = (1.0 - f_float) * w
    r_wake = 0.72 * r_eff
    q2_w = (dx * dx + dy * dy) / (r_wake * r_wake)
    # Only floating foam couples to 2D projected shear; plunging stream uses 3D-downwelling wake.
    v_alpha[iy, ix] = f_float * (1.0 - wp.exp(-4.0 * peak * wp.exp(-q2_w)))
    v_vx[iy, ix] = vx_target
    v_vy[iy, ix] = vy_target


@wp.kernel
def splat_dye_grid(
    n_abs: int, imp_x: float, imp_y: float, f_float: float, r_surf: float,
    vol_total: float, r_jet: float, h_layer: float, nd: int,
    d_foam: wp.array2d(dtype=float), d_sub: wp.array2d(dtype=float),
):
    iy, ix = wp.tid()
    if n_abs <= 0 or r_surf <= 1.0e-5:
        d_foam[iy, ix] = 0.0
        d_sub[iy, ix] = 0.0
        return
    u = (float(ix) + 0.5) / float(nd) * 2.0 - 1.0
    v = (float(iy) + 0.5) / float(nd) * 2.0 - 1.0
    dx = u * r_surf - imp_x
    dy = v * r_surf - imp_y
    r_eff = r_jet * (0.62 + 0.38 * f_float)
    q2 = (dx * dx + dy * dy) / (r_eff * r_eff)
    peak = vol_total / (wp.pi * r_eff * r_eff * h_layer)
    w = peak * wp.exp(-q2 * q2)
    d_foam[iy, ix] = f_float * w
    d_sub[iy, ix] = (1.0 - f_float) * w


@wp.kernel
def advect_vel_and_shear(
    u_in: wp.array2d(dtype=float), v_in: wp.array2d(dtype=float),
    alpha: wp.array2d(dtype=float), vx_t: wp.array2d(dtype=float), vy_t: wp.array2d(dtype=float),
    u_out: wp.array2d(dtype=float), v_out: wp.array2d(dtype=float),
    dt: float, dx_m: float, drag_rate: float, nv: int,
):
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nv):
        u_out[iy, ix] = 0.0
        v_out[iy, ix] = 0.0
        return
    bx = float(ix) - u_in[iy, ix] * dt / dx_m
    by = float(iy) - v_in[iy, ix] * dt / dx_m
    u_adv = sample_bilinear(u_in, bx, by, nv)
    v_adv = sample_bilinear(v_in, bx, by, nv)
    u_lap = (u_in[iy, wp.min(ix + 1, nv - 1)] + u_in[iy, wp.max(ix - 1, 0)]
             + u_in[wp.min(iy + 1, nv - 1), ix] + u_in[wp.max(iy - 1, 0), ix] - 4.0 * u_in[iy, ix])
    v_lap = (v_in[iy, wp.min(ix + 1, nv - 1)] + v_in[iy, wp.max(ix - 1, 0)]
             + v_in[wp.min(iy + 1, nv - 1), ix] + v_in[wp.max(iy - 1, 0), ix] - 4.0 * v_in[iy, ix])
    u_base = u_adv + 0.038 * u_lap
    v_base = v_adv + 0.038 * v_lap
    a = alpha[iy, ix]
    damp = wp.exp(-drag_rate * dt)
    u_out[iy, ix] = (u_base + a * (vx_t[iy, ix] - u_base)) * damp
    v_out[iy, ix] = (v_base + a * (vy_t[iy, ix] - v_base)) * damp


@wp.kernel
def compute_divergence(
    u: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
    v_foam: wp.array2d(dtype=float), v_sub: wp.array2d(dtype=float),
    div: wp.array2d(dtype=float), src_sum: wp.array(dtype=wp.int64), disk_cnt: wp.array(dtype=int),
    dx_m: float, dt: float, spread_gain: float, sub_spread_gain: float, nv: int,
):
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nv):
        div[iy, ix] = 0.0
        return
    u_r = u[iy, ix + 1] if (ix + 1 < nv and inside_disk(ix + 1, iy, nv)) else 0.0
    u_l = u[iy, ix - 1] if (ix - 1 >= 0 and inside_disk(ix - 1, iy, nv)) else 0.0
    v_t = v[iy + 1, ix] if (iy + 1 < nv and inside_disk(ix, iy + 1, nv)) else 0.0
    v_b = v[iy - 1, ix] if (iy - 1 >= 0 and inside_disk(ix, iy - 1, nv)) else 0.0
    s_loc = (spread_gain * v_foam[iy, ix] + sub_spread_gain * v_sub[iy, ix]) / dt
    val = 0.5 * ((u_r - u_l) + (v_t - v_b)) / dx_m - s_loc
    div[iy, ix] = val
    wp.atomic_add(src_sum, 0, wp.int64(wp.round(val * 1.0e6)))
    wp.atomic_add(disk_cnt, 0, 1)


@wp.kernel
def zero_mean_divergence(div: wp.array2d(dtype=float), src_sum: wp.array(dtype=wp.int64),
                         disk_cnt: wp.array(dtype=int), nv: int):
    iy, ix = wp.tid()
    if inside_disk(ix, iy, nv):
        div[iy, ix] = div[iy, ix] - (float(src_sum[0]) * 1.0e-6) / float(wp.max(disk_cnt[0], 1))


@wp.kernel
def rb_sor_pressure(p: wp.array2d(dtype=float), div: wp.array2d(dtype=float),
                    dx_m: float, omega: float, parity: int, nv: int):
    iy, ix = wp.tid()
    if ((ix + iy) & 1) != parity:
        return
    if not inside_disk(ix, iy, nv):
        p[iy, ix] = 0.0
        return
    pc = p[iy, ix]
    pr = p[iy, ix + 1] if (ix + 1 < nv and inside_disk(ix + 1, iy, nv)) else pc
    pl = p[iy, ix - 1] if (ix - 1 >= 0 and inside_disk(ix - 1, iy, nv)) else pc
    pt = p[iy + 1, ix] if (iy + 1 < nv and inside_disk(ix, iy + 1, nv)) else pc
    pb = p[iy - 1, ix] if (iy - 1 >= 0 and inside_disk(ix, iy - 1, nv)) else pc
    p_gs = 0.25 * (pr + pl + pt + pb - dx_m * dx_m * div[iy, ix])
    p[iy, ix] = pc + omega * (p_gs - pc)


@wp.kernel
def project_velocity(u: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
                     p: wp.array2d(dtype=float), dx_m: float, nv: int):
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nv):
        u[iy, ix] = 0.0
        v[iy, ix] = 0.0
        return
    pc = p[iy, ix]
    pr = p[iy, ix + 1] if (ix + 1 < nv and inside_disk(ix + 1, iy, nv)) else pc
    pl = p[iy, ix - 1] if (ix - 1 >= 0 and inside_disk(ix - 1, iy, nv)) else pc
    pt = p[iy + 1, ix] if (iy + 1 < nv and inside_disk(ix, iy + 1, nv)) else pc
    pb = p[iy - 1, ix] if (iy - 1 >= 0 and inside_disk(ix, iy - 1, nv)) else pc
    u[iy, ix] = u[iy, ix] - 0.5 * (pr - pl) / dx_m
    v[iy, ix] = v[iy, ix] - 0.5 * (pt - pb) / dx_m



@wp.kernel
def add_plunge_wake(
    u: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
    u_wake: wp.array2d(dtype=float), v_wake: wp.array2d(dtype=float),
    u_tot: wp.array2d(dtype=float), v_tot: wp.array2d(dtype=float),
    n_abs: int, imp_x: float, imp_y: float, f_float: float,
    vx_sweep: float, vy_sweep: float, r_surf: float, vol_total: float,
    r_jet: float, h_layer: float, dt: float, drag_rate: float, nv: int,
):
    """3D-downwelling-compensated surface wake for a plunging jet (du/dx + dv/dy + dw/dz = 0)."""
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nv):
        u_wake[iy, ix] = 0.0
        v_wake[iy, ix] = 0.0
        u_tot[iy, ix] = 0.0
        v_tot[iy, ix] = 0.0
        return
    ux_n = (float(ix) + 0.5) / float(nv) * 2.0 - 1.0
    uy_n = (float(iy) + 0.5) / float(nv) * 2.0 - 1.0
    r2_norm = ux_n * ux_n + uy_n * uy_n
    wall_taper = wp.clamp((0.992 - r2_norm) / 0.12, 0.0, 1.0)
    damp = wp.exp(-drag_rate * 2.1 * dt)
    uw = u_wake[iy, ix] * damp
    vw = v_wake[iy, ix] * damp
    if n_abs > 0 and r_surf > 1.0e-5 and f_float < 0.99:
        sub_frac = 1.0 - f_float
        dx = ux_n * r_surf - imp_x
        dy = uy_n * r_surf - imp_y
        r_w = 0.66 * r_jet
        q2 = (dx * dx + dy * dy) / (r_w * r_w)
        peak = vol_total / (wp.pi * r_jet * r_jet * h_layer)
        a = sub_frac * (1.0 - wp.exp(-4.0 * peak)) * wp.exp(-q2)
        uw = uw + a * (vx_sweep - uw)
        vw = vw + a * (vy_sweep - vw)
    uw = uw * wall_taper
    vw = vw * wall_taper
    u_wake[iy, ix] = uw
    v_wake[iy, ix] = vw
    u_tot[iy, ix] = u[iy, ix] + uw
    v_tot[iy, ix] = v[iy, ix] + vw

@wp.kernel
def advect_dye_semilag(q_in: wp.array2d(dtype=float), u_vel: wp.array2d(dtype=float),
                       v_vel: wp.array2d(dtype=float), q_out: wp.array2d(dtype=float),
                       dt: float, dx_dye: float, nd: int, nv: int):
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nd):
        q_out[iy, ix] = q_in[iy, ix]
        return
    ratio = float(nv) / float(nd)
    vx_c = (float(ix) + 0.5) * ratio - 0.5
    vy_c = (float(iy) + 0.5) * ratio - 0.5
    ux0 = sample_bilinear(u_vel, vx_c, vy_c, nv)
    vy0 = sample_bilinear(v_vel, vx_c, vy_c, nv)
    # RK2 (midpoint) backtrace preserves curved lobes and crisp tips with low numerical diffusion.
    mx = vx_c - 0.5 * (ux0 * dt / dx_dye) * ratio
    my = vy_c - 0.5 * (vy0 * dt / dx_dye) * ratio
    ux = sample_bilinear(u_vel, mx, my, nv)
    vy = sample_bilinear(v_vel, mx, my, nv)
    q_out[iy, ix] = sample_bilinear(q_in, float(ix) - ux * dt / dx_dye, float(iy) - vy * dt / dx_dye, nd)


@wp.kernel
def maccormack_dye_deposit(
    q_orig: wp.array2d(dtype=float), q_fwd: wp.array2d(dtype=float), q_bwd: wp.array2d(dtype=float),
    u_vel: wp.array2d(dtype=float), v_vel: wp.array2d(dtype=float),
    d_foam: wp.array2d(dtype=float), d_sub: wp.array2d(dtype=float),
    q_out: wp.array2d(dtype=float), dt: float, dx_dye: float, dep_gain: float, is_foam: int, nd: int, nv: int,
):
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nd):
        q_out[iy, ix] = 0.0
        return
    ratio = float(nv) / float(nd)
    vx_c = (float(ix) + 0.5) * ratio - 0.5
    vy_c = (float(iy) + 0.5) * ratio - 0.5
    ux0 = sample_bilinear(u_vel, vx_c, vy_c, nv)
    vy0 = sample_bilinear(v_vel, vx_c, vy_c, nv)
    mx = vx_c - 0.5 * (ux0 * dt / dx_dye) * ratio
    my = vy_c - 0.5 * (vy0 * dt / dx_dye) * ratio
    ux = sample_bilinear(u_vel, mx, my, nv)
    vy = sample_bilinear(v_vel, mx, my, nv)
    bx = wp.clamp(float(ix) - ux * dt / dx_dye, 0.0, float(nd - 1) - 1.0e-4)
    by = wp.clamp(float(iy) - vy * dt / dx_dye, 0.0, float(nd - 1) - 1.0e-4)
    x0, y0 = int(wp.floor(bx)), int(wp.floor(by))
    x1, y1 = wp.min(x0 + 1, nd - 1), wp.min(y0 + 1, nd - 1)
    a00, a10, a01, a11 = q_orig[y0, x0], q_orig[y0, x1], q_orig[y1, x0], q_orig[y1, x1]
    qmin = wp.min(wp.min(a00, a10), wp.min(a01, a11))
    qmax = wp.max(wp.max(a00, a10), wp.max(a01, a11))
    val = wp.clamp(q_fwd[iy, ix] + 0.5 * (q_orig[iy, ix] - q_bwd[iy, ix]), qmin, qmax)
    if is_foam != 0:
        val = 1.0 - (1.0 - val) * wp.exp(-dep_gain * d_foam[iy, ix])
    else:
        val = val * wp.exp(-0.022 * dep_gain * d_sub[iy, ix])
    q_out[iy, ix] = wp.clamp(val, 0.0, 1.0)


@wp.kernel
def replenish_base_crema(crema: wp.array2d(dtype=float), alpha: float, nd: int):
    """Blend the base-layer richness toward 1.0 across the disk when base liquid accumulates."""
    iy, ix = wp.tid()
    if not inside_disk(ix, iy, nd):
        crema[iy, ix] = 0.0
        return
    c = crema[iy, ix]
    crema[iy, ix] = wp.clamp(c + alpha * (1.0 - c), 0.0, 1.0)


@wp.kernel
def write_surface_disk_vertices(
    disk_uv: wp.array(dtype=wp.vec2), poses: wp.array(dtype=wp.transform),
    body: int, up: int, sign: float, a1: int, a2: int,
    center_t1: float, center_t2: float, z_surf_local: float, r_surf: float,
    slope: wp.vec2, offset: int, out_verts: wp.array(dtype=wp.vec3),
):
    """Write world-space vertices of a rising liquid surface disk with a subtle rim meniscus (collapsed if r_surf<=0)."""
    i = wp.tid()
    if r_surf <= 0.0:
        out_verts[offset + i] = wp.vec3(0.0, 0.0, -50.0)
        return
    uv = disk_uv[i]
    u, v = uv[0], uv[1]
    r2 = u * u + v * v
    z_loc = (z_surf_local + wp.dot(slope, uv)*r_surf + 0.0006 * r2 * r2) * sign
    c1, c2 = center_t1 + u * r_surf, center_t2 + v * r_surf
    px = c1 if a1 == 0 else (c2 if a2 == 0 else z_loc)
    py = c1 if a1 == 1 else (c2 if a2 == 1 else z_loc)
    pz = c1 if a1 == 2 else (c2 if a2 == 2 else z_loc)
    out_verts[offset + i] = wp.transform_point(poses[body], wp.vec3(px, py, pz))


@wp.kernel
def add_body_weight(body_f: wp.array(dtype=wp.spatial_vector), scalars: wp.array(dtype=float),
                    body: int, density_g: float):
    """Add vertical liquid weight force (N, world z) to a container body for two-way coupling (CUDA-graph safe)."""
    if wp.tid() == 0 and body >= 0:
        f = body_f[body]
        fz = -density_g * scalars[0]
        body_f[body] = wp.spatial_vector(f[0], f[1], f[2] + fz, f[3], f[4], f[5])
