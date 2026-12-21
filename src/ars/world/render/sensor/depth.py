"""Analytic stereo and time-of-flight depth in optical-axis metres.

``DepthSensorModel`` turns an ideal z-buffer into what the sensor reports (0 = invalid). On CUDA it is one fused
Warp kernel after a small one for the per-shape albedos and per-world constants; the torch functions here are the CPU
reference the kernels are tested against. Random numbers come from a counter-based hash keyed by (call key, stream,
pixel), so a call draws nothing up front and allocates only its output and the small per-shape and per-world tables.
The call key is drawn from the caller's torch generator on the device, so there is no host sync and runs are
deterministic per generator.

Per pixel:
- Optional lateral sampling jitter.
- Normals from the 3x3 depth stencil.
- Return signal = albedo * cos / z^2. Passive stereo uses the local texture contrast instead.
- Holes:
  - weak returns (noisy threshold);
  - clustered matching failures (``base_hole_p``);
  - grazing incidence (gradual, ``grazing``) and the hard ``max_incidence_deg`` cut;
  - near-range saturation (``saturation``);
  - min/max range;
  - the stereo unmatched band.
  The clustered holes share one correlated field.
- Edge band: holes and flying pixels within ``edge.width_px`` of a depth discontinuity (a jump between adjacent
  pixels; slopes do not count), falling off linearly. Stereo background pixels take the near surface (foreground
  fattening); ToF pixels mix towards the other side.
- Stereo disparity error: a correlated field plus an iid share, patches of matching outliers (fields at 4x the cell),
  and an optional per-camera systematic scale and disparity offset (keyed by the model seed, for randomisation). It is
  then quantised to the subpixel step. A correlated field is the normalised bilinear interpolation of unit Gaussians
  on a grid of ``noise_window_px`` with a random sub-cell offset per world; the Gaussians come from one fixed
  1024 x 1024 tile per device read at a random offset and sign per call, stream and world.
- ToF range noise ~ 1/sqrt(signal).
- Output rounded to the depth unit.

Pixel quantities (window, edge width, jitter) are sensor pixels at ``fx``, scaled to the render resolution.
"""
import math

import torch
import torch.nn.functional as F

from ars.base.contracts.robots.sensor import DEPTH_MODEL_DEFAULTS as DEFAULTS

_MASK = 0xFFFFFFFF
# Random streams (hash salts); pairs feed Box-Muller.
NOISE, HOLES, IID, EDGE_HOLE, EDGE_FLY, MIX, JITTER, OFFSET, SYSTEMATIC, OUTLIER, OUTLIER_VALUE = (
    0, 2, 4, 6, 7, 8, 11, 15, 17, 19, 21)


def reflectance_tables(count, reflectance, device):
    """``reflectance`` = (ir, texture) per shape from ``shape_reflectance`` for all ``count`` model shapes. Those tables
    stop at the last shape the scene description renders (a D435 scene: 823 of 828), so they are padded or cut (unset =
    the shape colour's luminance)."""
    ir = torch.full((count,), math.nan, device=device)
    texture = torch.ones(count, device=device)
    if reflectance is not None:
        k = min(count, reflectance[0].shape[0])
        ir[:k], texture[:k] = reflectance[0][:k], reflectance[1][:k]
    return ir, texture


def shape_albedo(shape_color, reflectance=None):
    """Per-shape albedo the active depth cameras and the LiDARs see: ``ir`` where it is set, else the luminance of the
    shape's sRGB colour times its texture's mean luminance."""
    ir, texture = reflectance_tables(shape_color.shape[0], reflectance, shape_color.device)
    return torch.where(ir.isnan(), linear_luminance(shape_color) * texture, ir)


def linear_luminance(rgb):
    """Rec. 709 luminance of sRGB in [0, 1]."""
    linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    return linear @ rgb.new_tensor([.2126, .7152, .0722])


def resolve(params, width, fx_render):
    """Plain parameter dict -> the constants the kernel and the reference use (render pixels)."""
    p = {**DEFAULTS, **params}
    scale = fx_render / p['fx']
    edge, graze, sat, out, sys_ = p['edge'], p['grazing'], p['saturation'], p['outlier'], p['systematic']
    window = p['noise_window_px'] * scale
    stereo = p['kind'] != 'tof'
    return dict(
        kind=('active_stereo', 'passive_stereo', 'tof').index(p['kind']),
        fb=p['fx'] * p.get('baseline_m', 0.), shift=fx_render * p.get('baseline_m', 0.),
        left=p.get('reference', 'left') == 'left',
        cell=window if p['noise_window_px'] > 1 else 0., texture=max(1, int(round(window)) // 2),
        jitter=p['pixel_jitter_px'] * scale,
        radius=max(1, round(edge['width_px'] * scale)) if edge['width_px'] else 0,
        jump=edge['jump_rel'], edge_hole=edge['hole_p'], edge_fly=edge['flying_p'],
        min_z=p['min_z_m'], max_z=p['max_z_m'], cos_max=math.cos(math.radians(p['max_incidence_deg'])),
        graze0=math.radians(graze['start_deg']), graze1=math.radians(max(graze['end_deg'], graze['start_deg'] + 1e-3)),
        graze_p=graze['hole_p'], hole_p=p['base_hole_p'], sat_signal=3e38 if sat['signal'] is None else min(sat['signal'], 3e38), sat_p=sat['hole_p'],
        min_signal=p['min_signal'], noise_signal=p.get('noise_signal', 0.),
        sigma=p['subpixel_px'] if stereo else p['sigma_m_at_1m'],
        iid=p['iid_fraction'], step=p.get('disparity_step_px', 0.), unit=p['depth_unit_m'],
        out_p=out['p'], out_px=out['disparity_px'],
        sys_scale=sys_['scale_std'], sys_disp=sys_['disparity_std_px'])


# ------------------------------------------------------------------------------------------------ torch reference
def _pcg(x):
    b = (x * 747796405 + 2891336453) & _MASK
    c = (((b >> ((b >> 28) + 4)) ^ b) * 277803737) & _MASK
    return ((c >> 22) ^ c) & _MASK


def _hash(key, stream, index):
    return _pcg((_pcg((key ^ (stream * 0x9E3779B9)) & _MASK) + index) & _MASK)


def _uniform(key, stream, index):
    return ((_hash(key, stream, index) >> 8).float() + .5) * (1. / 16777216.)


def _gauss(key, stream, index):
    u1, u2 = _uniform(key, stream, index), _uniform(key, stream + 1, index)
    return (-2. * u1.log()).sqrt() * torch.cos(6.2831853 * u2)


TILE = 1024  # side of the shared Gaussian tile the correlated fields read
_TILES = {}


def tile(device):
    """Fixed unit Gaussians (TILE x TILE) shared by every model on ``device``; fields read them at a random offset and
    sign per call, stream and world, so no lattice value is hashed per pixel."""
    device = torch.device(device)
    if device not in _TILES:
        _TILES[device] = _gauss(0x5EED, 23, torch.arange(TILE * TILE, device=device))
    return _TILES[device]


def _field(key, stream, cell, n, h, w, device, table=None):
    """Unit-variance correlated noise: tile values on a grid of ``cell`` px (random sub-cell offset per world, random
    tile offset and sign per stream and world), interpolated bilinearly and divided by the weight norm. ``cell`` 0 =
    white."""
    pixel = torch.arange(n * h * w, device=device).view(n, h, w)
    if not cell:
        return _gauss(key, stream, pixel)
    table = tile(device) if table is None else table
    world = torch.arange(n, device=device)
    ox = _uniform(key, OFFSET, world * 2)[:, None, None] * cell
    oy = _uniform(key, OFFSET, world * 2 + 1)[:, None, None] * cell
    gx = (torch.arange(w, device=device).float()[None, None] + ox) / cell
    gy = (torch.arange(h, device=device).float()[None, :, None] + oy) / cell
    ix, iy = gx.floor(), gy.floor()
    fx, fy = gx - ix, gy - iy
    pick = _hash(key, stream, world)[:, None, None]
    tx, ty = pick & (TILE - 1), (pick >> 10) & (TILE - 1)
    sign = 1. - 2. * ((pick >> 31) & 1).float()
    total, norm = 0., 0.
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            weight = wy * wx
            node = ((iy.long() + dy + ty) & (TILE - 1)) * TILE + ((ix.long() + dx + tx) & (TILE - 1))
            total = total + weight * table[node]
            norm = norm + weight * weight
    return sign * total / norm.sqrt()


def reference(c, rays, depth, key, seed, albedo=None, luminance=None):
    """Torch implementation of the kernel (CPU reference). ``c`` from ``resolve``, ``rays`` (3, h, w) camera rays at
    z = 1, ``key`` the call's random key (int), ``seed`` the per-model systematic-error key."""
    n, h, w = depth.shape
    dev = depth.device
    pixel = torch.arange(n * h * w, device=dev).view(n, h, w)
    v, u = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing='ij')
    if c['jitter']:
        u = (u + c['jitter'] * _gauss(key, JITTER, pixel) + .5).floor().long().clamp(0, w - 1)
        v = (v + c['jitter'] * _gauss(key, JITTER + 2, pixel) + .5).floor().long().clamp(0, h - 1)
    else:
        u, v = u.expand(n, h, w), v.expand(n, h, w)
    index = (v * w + u).flatten(1)

    def at(image):
        return image.flatten(1).gather(1, index).view(n, h, w)

    z = at(depth)
    # normals: central differences per surface (a neighbour across a jump is replaced by the other side)
    points = F.pad(rays * depth[:, None], (1, 1, 1, 1), mode='replicate')
    center = points[:, :, 1:-1, 1:-1]
    jump_limit = c['jump'] * depth[:, None]

    def tangent(before, after):
        forward, backward = after - center, center - before
        front = forward[:, 2:3].abs() > jump_limit
        back = backward[:, 2:3].abs() > jump_limit
        return forward * (~front | back) + backward * (~back | front)

    du = tangent(points[:, :, 1:-1, :-2], points[:, :, 1:-1, 2:])
    dv = tangent(points[:, :, :-2, 1:-1], points[:, :, 2:, 1:-1])
    normal = torch.linalg.cross(du, dv, dim=1)
    view = rays / rays.norm(dim=0)
    cosine = at((normal * view).sum(1).abs() / normal.norm(dim=1).clamp_min(1e-20))
    if c['kind'] == 1:
        signal = torch.ones_like(z)
        if luminance is not None:
            r = c['texture']
            light = F.pad(luminance[:, None], (r,) * 4, mode='replicate')
            mean = F.avg_pool2d(light, 2 * r + 1, stride=1)
            var = F.avg_pool2d(light.square(), 2 * r + 1, stride=1) - mean.square()
            signal = at(var[:, 0].clamp_min(0).sqrt())
    else:
        signal = (.5 if albedo is None else at(albedo)) * cosine / z.square().clamp_min(1e-12)
    signal = signal.clamp_min(1e-12)

    valid = (z > 0) & (z >= c['min_z']) & (z <= c['max_z']) & (cosine >= c['cos_max'])
    holes = _field(key, HOLES, c['cell'], n, h, w, dev)
    valid &= signal * (1 + .2 * holes) >= c['min_signal']
    angle = torch.arccos(cosine.clamp(0, 1))
    t = ((angle - c['graze0']) / (c['graze1'] - c['graze0'])).clamp(0, 1)
    graze = c['graze_p'] * t * t * (3 - 2 * t)
    sat = c['sat_p'] * (torch.log(signal / c['sat_signal']) / math.log(4.)).clamp(0, 1)
    p_hole = 1 - (1 - c['hole_p']) * (1 - graze) * (1 - sat)
    valid &= .5 * (1 + torch.erf(holes / math.sqrt(2))) >= p_hole
    stereo = c['kind'] != 2
    if stereo:
        shift = c['shift'] / z.clamp_min(1e-12)
        valid &= (u >= shift) if c['left'] else (u + shift <= w - 1)

    r = c['radius']
    if r:
        # a discontinuity is a jump between two adjacent pixels on the line to the centre (slopes do not count)
        padded = F.pad(depth, (r,) * 4, value=0.).flatten(1)
        stride = w + 2 * r

        def at(dy, dx):
            return padded.gather(1, ((v + dy + r) * stride + u + dx + r).flatten(1)).view(n, h, w)

        near, far = z.clone(), z.clone()
        dist = torch.full_like(z, math.inf)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                q, qi = at(dy, dx), at(dy - (dy > 0) + (dy < 0), dx - (dx > 0) + (dx < 0))
                lo, hi = torch.minimum(q, qi), torch.maximum(q, qi)
                inside = (v + dy >= 0) & (v + dy < h) & (u + dx >= 0) & (u + dx < w)
                jump = inside & ((hi - lo) > c['jump'] * torch.where(lo > 0, lo, hi))
                dist = torch.where(jump, torch.clamp(dist, max=float(max(abs(dx), abs(dy)))), dist)
                near = torch.where(jump & (lo > 0), torch.minimum(near, lo), near)
                far = torch.where(jump, torch.maximum(far, hi), far)
        falloff = (1 - (dist - 1) / r).clamp_min(0)
        valid &= _uniform(key, EDGE_HOLE, pixel) >= c['edge_hole'] * falloff
        fly = _uniform(key, EDGE_FLY, pixel) < c['edge_fly'] * falloff
        if stereo:  # foreground fattening: background pixels take the near surface
            z = torch.where(fly, near, z)
        else:  # mixed pixels between this surface and the other side
            other = torch.where(near < z, near, far)
            z = torch.where(fly, z + (other - z) * _uniform(key, MIX, pixel), z)

    if stereo:
        world = torch.arange(n, device=dev)[:, None, None]
        scale = 1 + c['sys_scale'] * _gauss(seed, SYSTEMATIC, world * 2)
        offset = c['sys_disp'] * _gauss(seed, SYSTEMATIC, world * 2 + 1)
        sigma = c['sigma'] * (c['noise_signal'] / signal).clamp_min(1).sqrt()
        error = math.sqrt(1 - c['iid']) * _field(key, NOISE, c['cell'], n, h, w, dev)
        if c['iid']:
            error = error + math.sqrt(c['iid']) * _gauss(key, IID, pixel)
        disparity = c['fb'] / z.clamp_min(1e-12) / scale - offset + sigma * error
        # matching failures come in patches (4 noise cells): a region field selects them, a smooth field gives their offset
        region = .5 * (1 + torch.erf(_field(key, OUTLIER, 4 * c['cell'], n, h, w, dev) / math.sqrt(2))) < c['out_p']
        disparity = disparity + region * c['out_px'] * _field(key, OUTLIER_VALUE, 4 * c['cell'], n, h, w, dev)
        if c['step']:
            disparity = (disparity / c['step'] + .5).floor() * c['step']
        valid &= disparity > 0
        z = c['fb'] / disparity
    else:
        z = z + c['sigma'] * _field(key, NOISE, c['cell'], n, h, w, dev) / signal.sqrt()
    if c['unit']:
        z = (z / c['unit'] + .5).floor() * c['unit']
    return torch.where(valid, z.clamp_min(0), 0.)


# ------------------------------------------------------------------------------------------------ Warp kernel
_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp
    wp.init()

    @wp.func
    def pcg(x: wp.uint32):
        b = x * wp.uint32(747796405) + wp.uint32(2891336453)
        c = ((b >> ((b >> wp.uint32(28)) + wp.uint32(4))) ^ b) * wp.uint32(277803737)
        return (c >> wp.uint32(22)) ^ c

    @wp.func
    def rhash(key: wp.uint32, stream: int, index: int):
        return pcg(pcg(key ^ (wp.uint32(stream) * wp.uint32(0x9E3779B9))) + wp.uint32(index))

    @wp.func
    def uni(key: wp.uint32, stream: int, index: int):
        return (float(rhash(key, stream, index) >> wp.uint32(8)) + .5) * (1. / 16777216.)

    @wp.func
    def gauss(key: wp.uint32, stream: int, index: int):
        u1 = uni(key, stream, index)
        u2 = uni(key, stream + 1, index)
        return wp.sqrt(-2. * wp.log(u1)) * wp.cos(6.2831853 * u2)

    @wp.func
    def field(table: wp.array(dtype=float), worlds: wp.array2d(dtype=float), picks: wp.array2d(dtype=wp.int32),
              slot: int, key: wp.uint32, stream: int, cell: float, world: int, x: int, y: int, h: int, w: int):
        if cell == 0.:
            return gauss(key, stream, (world * h + y) * w + x)
        gx = (float(x) + worlds[world, 0] * cell) / cell
        gy = (float(y) + worlds[world, 1] * cell) / cell
        ix = wp.floor(gx)
        iy = wp.floor(gy)
        fx = gx - ix
        fy = gy - iy
        pick = wp.uint32(picks[world, slot])
        tx = int(pick & wp.uint32(1023))
        ty = int((pick >> wp.uint32(10)) & wp.uint32(1023))
        sign = 1. - 2. * float((pick >> wp.uint32(31)) & wp.uint32(1))
        x0 = (int(ix) + tx) & 1023
        x1 = (int(ix) + 1 + tx) & 1023
        y0 = ((int(iy) + ty) & 1023) * 1024
        y1 = ((int(iy) + 1 + ty) & 1023) * 1024
        w00 = (1. - fy) * (1. - fx)
        w01 = (1. - fy) * fx
        w10 = fy * (1. - fx)
        w11 = fy * fx
        total = w00 * table[y0 + x0] + w01 * table[y0 + x1] + w10 * table[y1 + x0] + w11 * table[y1 + x1]
        return sign * total / wp.sqrt(w00 * w00 + w01 * w01 + w10 * w10 + w11 * w11)

    @wp.func
    def point(depth: wp.array3d(dtype=float), n: int, y: int, x: int, h: int, w: int, fx: float, cx: float, cy: float):
        xx = wp.clamp(x, 0, w - 1)
        yy = wp.clamp(y, 0, h - 1)
        z = depth[n, yy, xx]
        return wp.vec3((float(xx) - cx) / fx * z, (float(yy) - cy) / fx * z, z)

    @wp.func
    def tangent(before: wp.vec3, center: wp.vec3, after: wp.vec3, limit: float):
        forward = after - center
        backward = center - before
        front = wp.abs(forward[2]) > limit
        back = wp.abs(backward[2]) > limit
        t = wp.vec3(0.)
        if (not front) or back:
            t = t + forward
        if (not back) or front:
            t = t + backward
        return t

    @wp.func
    def shade(shape: int, colors: wp.array(dtype=wp.vec3), ir: wp.array(dtype=float), texture: wp.array(dtype=float)):
        a = ir[shape]
        if wp.isnan(a):
            rgb = colors[shape]
            lin = wp.vec3(0.)
            for i in range(3):
                v = rgb[i]
                if v <= .04045:
                    lin[i] = v / 12.92
                else:
                    lin[i] = wp.pow((v + .055) / 1.055, 2.4)
            a = (.2126 * lin[0] + .7152 * lin[1] + .0722 * lin[2]) * texture[shape]
        return a

    @wp.kernel
    def prepare(colors: wp.array(dtype=wp.vec3), ir: wp.array(dtype=float), texture: wp.array(dtype=float),
                keys: wp.array(dtype=wp.int32), seed: wp.uint32, sys_scale: float, sys_disp: float,
                shades: wp.array(dtype=float), worlds: wp.array2d(dtype=float), picks: wp.array2d(dtype=wp.int32)):
        """Per shape: its albedo. Per world: the field offsets, the systematic scale and offset, the field picks."""
        i = wp.tid()
        if i < shades.shape[0]:
            shades[i] = shade(i, colors, ir, texture)
        if i < worlds.shape[0]:
            key = wp.uint32(keys[0])
            worlds[i, 0] = uni(key, 15, i * 2)
            worlds[i, 1] = uni(key, 15, i * 2 + 1)
            scale = float(1.)  # exactly 1 and 0 when switched off
            offset = float(0.)
            if sys_scale != 0.:
                scale = 1. + sys_scale * gauss(seed, 17, i * 2)
            if sys_disp != 0.:
                offset = sys_disp * gauss(seed, 17, i * 2 + 1)
            worlds[i, 2] = scale
            worlds[i, 3] = offset
            picks[i, 0] = wp.int32(rhash(key, 2, i))
            picks[i, 1] = wp.int32(rhash(key, 0, i))
            picks[i, 2] = wp.int32(rhash(key, 19, i))
            picks[i, 3] = wp.int32(rhash(key, 21, i))

    @wp.kernel
    def sense(depth: wp.array3d(dtype=float), albedo: wp.array3d(dtype=float), seg: wp.array3d(dtype=wp.int32),
              shades: wp.array(dtype=float), worlds: wp.array2d(dtype=float), picks: wp.array2d(dtype=wp.int32),
              luminance: wp.array3d(dtype=float), table: wp.array(dtype=float),
              source: int, keys: wp.array(dtype=wp.int32), seed: wp.uint32,
              fx_render: float, kind: int, fb: float, shift: float, left: int, cell: float, tex_r: int,
              jitter: float, radius: int, jump: float, edge_hole: float, edge_fly: float, min_z: float, max_z: float,
              cos_max: float, graze0: float, graze1: float, graze_p: float, hole_p: float, sat_signal: float,
              sat_p: float, min_signal: float, noise_signal: float, sigma: float, iid: float, step: float,
              unit: float, out_p: float, out_px: float, sys_scale: float, sys_disp: float,
              out: wp.array3d(dtype=float)):
        # A pixel, once invalid, never becomes valid again and every draw is counter-based, so each test returns 0
        # as soon as it fails (cheapest first) without changing any other pixel's value.
        n, y0, x0 = wp.tid()
        h = depth.shape[1]
        w = depth.shape[2]
        key = wp.uint32(keys[0])
        pixel = (n * h + y0) * w + x0
        x = x0
        y = y0
        if jitter > 0.:
            x = wp.clamp(int(wp.floor(float(x0) + jitter * gauss(key, 11, pixel) + .5)), 0, w - 1)
            y = wp.clamp(int(wp.floor(float(y0) + jitter * gauss(key, 13, pixel) + .5)), 0, h - 1)
        z = depth[n, y, x]
        stereo = kind != 2
        valid = z > 0. and z >= min_z and z <= max_z
        if valid and stereo:
            band = shift / wp.max(z, 1e-12)
            if left == 1:
                if float(x) < band:
                    valid = False
            elif float(x) + band > float(w - 1):
                valid = False
        if not valid:
            out[n, y0, x0] = 0.
            return
        cx = float(w - 1) * .5
        cy = float(h - 1) * .5
        c = point(depth, n, y, x, h, w, fx_render, cx, cy)
        limit = jump * z
        du = tangent(point(depth, n, y, x - 1, h, w, fx_render, cx, cy), c,
                     point(depth, n, y, x + 1, h, w, fx_render, cx, cy), limit)
        dv = tangent(point(depth, n, y - 1, x, h, w, fx_render, cx, cy), c,
                     point(depth, n, y + 1, x, h, w, fx_render, cx, cy), limit)
        normal = wp.cross(du, dv)
        ray = wp.vec3((float(x) - cx) / fx_render, (float(y) - cy) / fx_render, 1.)
        cosine = wp.abs(wp.dot(normal, ray)) / (wp.max(wp.length(normal), 1e-20) * wp.length(ray))
        if not (cosine >= cos_max):
            out[n, y0, x0] = 0.
            return
        signal = float(1.)
        if kind == 1:
            if source == 3:
                s = float(0.)
                s2 = float(0.)
                for dy in range(-tex_r, tex_r + 1):
                    for dx in range(-tex_r, tex_r + 1):
                        l = luminance[n, wp.clamp(y + dy, 0, h - 1), wp.clamp(x + dx, 0, w - 1)]
                        s += l
                        s2 += l * l
                count = float((2 * tex_r + 1) * (2 * tex_r + 1))
                mean = s / count
                signal = wp.sqrt(wp.max(s2 / count - mean * mean, 0.))
        else:
            a = float(.5)
            if source == 1:
                a = albedo[n, y, x]
            elif source == 2:
                shape = seg[n, y, x]
                if shape >= 0:
                    a = shades[shape]
                else:
                    a = 0.
            signal = a * cosine / wp.max(z * z, 1e-12)
        signal = wp.max(signal, 1e-12)

        holes = field(table, worlds, picks, 0, key, 2, cell, n, x0, y0, h, w)
        if signal * (1. + .2 * holes) < min_signal:
            out[n, y0, x0] = 0.
            return
        angle = wp.acos(wp.clamp(cosine, 0., 1.))
        t = wp.clamp((angle - graze0) / (graze1 - graze0), 0., 1.)
        graze = graze_p * t * t * (3. - 2. * t)
        sat = sat_p * wp.clamp(wp.log(signal / sat_signal) / wp.log(4.), 0., 1.)
        p_hole = 1. - (1. - hole_p) * (1. - graze) * (1. - sat)
        if .5 * (1. + wp.erf(holes / wp.sqrt(2.))) < p_hole:
            out[n, y0, x0] = 0.
            return

        near = z
        far = z
        dist = float(3.0e38)
        if radius == 1:  # unrolled: every neighbour's step towards the centre is the centre itself
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy = y + dy
                    xx = x + dx
                    if (dx != 0 or dy != 0) and yy >= 0 and yy < h and xx >= 0 and xx < w:
                        q = depth[n, yy, xx]
                        lo = wp.min(q, z)
                        hi = wp.max(q, z)
                        ref = hi
                        if lo > 0.:
                            ref = lo
                        if hi - lo > jump * ref:
                            dist = 1.
                            if lo > 0.:
                                near = wp.min(near, lo)
                            far = wp.max(far, hi)
        elif radius > 1:
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    yy = y + dy
                    xx = x + dx
                    if (dx != 0 or dy != 0) and yy >= 0 and yy < h and xx >= 0 and xx < w:
                        iy = yy
                        ix = xx
                        if dy > 0:
                            iy = yy - 1
                        elif dy < 0:
                            iy = yy + 1
                        if dx > 0:
                            ix = xx - 1
                        elif dx < 0:
                            ix = xx + 1
                        q = depth[n, yy, xx]
                        qi = float(0.)
                        if iy >= 0 and iy < h and ix >= 0 and ix < w:
                            qi = depth[n, iy, ix]
                        lo = wp.min(q, qi)
                        hi = wp.max(q, qi)
                        ref = hi
                        if lo > 0.:
                            ref = lo
                        if hi - lo > jump * ref:
                            dist = wp.min(dist, float(wp.max(wp.abs(dx), wp.abs(dy))))
                            if lo > 0.:
                                near = wp.min(near, lo)
                            far = wp.max(far, hi)
        if radius > 0:
            falloff = wp.max(1. - (dist - 1.) / float(radius), 0.)
            if falloff > 0.:  # 0 away from edges, where neither draw below can fire
                if uni(key, 6, pixel) < edge_hole * falloff:
                    out[n, y0, x0] = 0.
                    return
                if uni(key, 7, pixel) < edge_fly * falloff:
                    if stereo:
                        z = near
                    else:
                        other = far
                        if near < z:
                            other = near
                        z = z + (other - z) * uni(key, 8, pixel)

        if stereo:
            scale = worlds[n, 2]
            offset = worlds[n, 3]
            sig = sigma * wp.sqrt(wp.max(noise_signal / signal, 1.))
            error = wp.sqrt(1. - iid) * field(table, worlds, picks, 1, key, 0, cell, n, x0, y0, h, w)
            if iid > 0.:
                error = error + wp.sqrt(iid) * gauss(key, 4, pixel)
            disparity = fb / wp.max(z, 1e-12) / scale - offset + sig * error
            if out_p > 0.:
                region = field(table, worlds, picks, 2, key, 19, 4. * cell, n, x0, y0, h, w)
                if .5 * (1. + wp.erf(region / wp.sqrt(2.))) < out_p:
                    disparity = disparity + out_px * field(table, worlds, picks, 3, key, 21, 4. * cell, n, x0, y0, h, w)
            if step > 0.:
                disparity = wp.floor(disparity / step + .5) * step
            if disparity <= 0.:
                out[n, y0, x0] = 0.
                return
            z = fb / disparity
        else:
            z = z + sigma * field(table, worlds, picks, 1, key, 0, cell, n, x0, y0, h, w) / wp.sqrt(signal)
        if unit > 0.:
            z = wp.floor(z / unit + .5) * unit
        out[n, y0, x0] = wp.max(z, 0.)

    _KERNEL = sense, prepare
    return _KERNEL


class DepthSensorModel:
    def __init__(self, params, width, height, fx_render, *, device, seed=0):
        self.params = {**DEFAULTS, **params}
        self.fx_render = fx_render
        self.constants = resolve(params, width, fx_render)
        self.seed = int(seed) & 0x7FFFFFFF
        self.device = torch.device(device)
        v, u = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
        self.rays = torch.stack(((u - (width - 1) / 2) / fx_render, (v - (height - 1) / 2) / fx_render,
                                 torch.ones_like(u)), dim=0).float()

    def _key(self, generator):
        return torch.randint(0, 2**31 - 1, (1,), device=self.device, generator=generator, dtype=torch.int32)

    def from_render(self, depth, seg, shape_color, rgb, generator, reflectance=None):
        """Model output from a render pass: albedo per pixel = ``shape_albedo`` of the shape it shows (``reflectance`` =
        (ir, texture) per shape from ``shape_reflectance``; NaN = unset)."""
        luminance = linear_luminance(rgb.float() / 255) if self.constants['kind'] == 1 else None
        if self.device.type == 'cuda':
            return self._launch(depth, generator, seg=seg, colors=shape_color, luminance=luminance,
                                reflectance=reflectance_tables(shape_color.shape[0], reflectance, depth.device))
        shape = seg.long()
        albedo = shape_albedo(shape_color, reflectance)[shape.clamp_min(0)]
        return self(depth, generator=generator, albedo=torch.where(shape >= 0, albedo, 0.), luminance=luminance)

    def __call__(self, depth, *, generator, albedo=None, luminance=None):
        if self.device.type == 'cuda':
            return self._launch(depth, generator, albedo=albedo, luminance=luminance)
        key = int(self._key(generator))
        return reference(self.constants, self.rays, depth, key, self.seed, albedo=albedo, luminance=luminance)

    def _launch(self, depth, generator, *, albedo=None, seg=None, colors=None, reflectance=None, luminance=None,
                device=None):
        import warp as wp
        kernel, prepare = _kernel()
        c = self.constants
        device = device or depth.device
        wp_device = str(device) if device.type == 'cuda' else 'cpu'
        stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if device.type == 'cuda' else None
        empty3 = torch.zeros((1, 1, 1), device=device)
        source = 3 if luminance is not None else 1 if albedo is not None else 2 if seg is not None else 0
        keys = self._key(generator) if device.type == 'cuda' or generator is not None else None
        ir, texture = reflectance if source == 2 else (torch.zeros(0, device=device),) * 2
        colors = colors if source == 2 else torch.zeros(0, 3, device=device)
        shades = torch.empty(max(ir.shape[0], 1), device=device)
        worlds = torch.empty(depth.shape[0], 4, device=device)
        picks = torch.empty(depth.shape[0], 4, device=device, dtype=torch.int32)
        wp.launch(prepare, dim=max(ir.shape[0], depth.shape[0]), device=wp_device, stream=stream,
                  inputs=[wp.from_torch(colors.contiguous().float(), dtype=wp.vec3),
                          wp.from_torch(ir.contiguous().float()), wp.from_torch(texture.contiguous().float()),
                          wp.from_torch(keys, dtype=wp.int32), wp.uint32(self.seed), float(c['sys_scale']),
                          float(c['sys_disp']), wp.from_torch(shades[:ir.shape[0]]), wp.from_torch(worlds),
                          wp.from_torch(picks, dtype=wp.int32)])
        out = torch.empty_like(depth)
        args = [wp.from_torch(depth.contiguous()), wp.from_torch(albedo.contiguous() if albedo is not None else empty3),
                wp.from_torch((seg if seg is not None else empty3.int()).contiguous().int(), dtype=wp.int32),
                wp.from_torch(shades), wp.from_torch(worlds), wp.from_torch(picks, dtype=wp.int32),
                wp.from_torch(luminance.contiguous() if luminance is not None else empty3), wp.from_torch(tile(device)), source,
                wp.from_torch(keys, dtype=wp.int32), wp.uint32(self.seed), float(self.fx_render)]
        names = ('kind', 'fb', 'shift', 'left', 'cell', 'texture', 'jitter', 'radius', 'jump', 'edge_hole', 'edge_fly',
                 'min_z', 'max_z', 'cos_max', 'graze0', 'graze1', 'graze_p', 'hole_p', 'sat_signal', 'sat_p',
                 'min_signal', 'noise_signal', 'sigma', 'iid', 'step', 'unit', 'out_p', 'out_px', 'sys_scale',
                 'sys_disp')
        args += [int(c[k]) if k in ('kind', 'left', 'texture', 'radius') else float(c[k]) for k in names]
        args.append(wp.from_torch(out))
        wp.launch(kernel, dim=depth.shape, inputs=args, device=wp_device, stream=stream)
        return out
