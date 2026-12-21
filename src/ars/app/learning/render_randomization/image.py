# SPDX-License-Identifier: Apache-2.0
"""Image-space randomisation of batched camera images, on the device: defocus, motion blur, exposure / white
balance / saturation / gamma, sensor noise and grayscale in one Warp kernel over the rendered RGBA buffer, then JPEG
(torch). The rendered buffer is sRGB-encoded (Newton's default output); exposure, white balance and saturation act
on linear light (decode, scale, re-encode), gamma on the encoded value.

``SensorModel`` holds the per-world draws of the ``image`` group of ``task.randomization.render`` and applies them in
the order a camera forms an image (optics, sensor response, noise, compression). Intrinsic jitter is not an image
operation: the camera renders each world with its own intrinsics (CameraObservations). No host synchronisation per
frame: per-world choices are selected on the device, and the noise stream is seeded from a frame counter.
"""
import math

import torch
import warp as wp

# JPEG luminance and chrominance quantisation tables (ITU-T T.81 Annex K), row-major 8 x 8.
_Q_LUMA = (16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
           14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99)
_Q_CHROMA = (17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
             47, 66, 99, 99, 99, 99, 99, 99) + (99,) * 32


def uniform(low, high, shape, generator, device):
    return low + (high - low) * torch.rand(shape, generator=generator, device=device)


@wp.func
def _texel(color: wp.array3d(dtype=wp.uint32), w: int, x: int, y: int):
    c = color[w, wp.clamp(y, 0, color.shape[1] - 1), wp.clamp(x, 0, color.shape[2] - 1)]
    return wp.vec3f(float(c & wp.uint32(255)), float((c >> wp.uint32(8)) & wp.uint32(255)),
                    float((c >> wp.uint32(16)) & wp.uint32(255)))


@wp.func
def _bilinear(color: wp.array3d(dtype=wp.uint32), w: int, x: float, y: float):
    x0, y0 = wp.floor(x), wp.floor(y)
    fx, fy = x - x0, y - y0
    i, j = int(x0), int(y0)
    top = _texel(color, w, i, j) * (1. - fx) + _texel(color, w, i + 1, j) * fx
    bottom = _texel(color, w, i, j + 1) * (1. - fx) + _texel(color, w, i + 1, j + 1) * fx
    return top * (1. - fy) + bottom * fy


@wp.func
def _to_linear(c: float):
    if c <= .04045:
        return c / 12.92
    return wp.pow((c + .055) / 1.055, 2.4)


@wp.func
def _to_srgb(c: float):
    c = wp.clamp(c, 0., 1.)
    if c <= .0031308:
        return c * 12.92
    return 1.055 * wp.pow(c, 1. / 2.4) - .055


@wp.kernel
def _sensor(color: wp.array3d(dtype=wp.uint32), sigma: wp.array(dtype=float), streak: wp.array(dtype=wp.vec2f),
            exposure: wp.array(dtype=float), gain: wp.array(dtype=wp.vec3f), saturation: wp.array(dtype=float),
            gamma: wp.array(dtype=float),
            noise: wp.array(dtype=float), shot: wp.array(dtype=float), gray: wp.array(dtype=wp.int32), seed: int,
            out: wp.array4d(dtype=wp.uint8)):
    w, y, x = wp.tid()
    s = sigma[w]
    radius = 0
    if s > .25:  # below 0.25 px the side taps weigh < 4e-4
        radius = 2
    line = streak[w]
    taps = 1
    if wp.length(line) > .25:  # sub-quarter-pixel streaks skipped
        taps = 7
    total = wp.vec3f(0.)
    weight = float(0.)
    for t in range(taps):
        f = float(0.)
        if taps > 1:
            f = float(t) / float(taps - 1) - .5
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                k = float(1.)
                if radius > 0:
                    k = wp.exp(-.5 * float(dx * dx + dy * dy) / (s * s))
                if taps > 1:
                    total += k * _bilinear(color, w, float(x + dx) + f * line[0], float(y + dy) + f * line[1])
                else:
                    total += k * _texel(color, w, x + dx, y + dy)
                weight += k
    c = total / (255. * weight)
    g = gain[w]
    e = exposure[w]
    p = gamma[w]
    k = saturation[w]
    linear = wp.vec3f(_to_linear(c[0]) * e * g[0], _to_linear(c[1]) * e * g[1], _to_linear(c[2]) * e * g[2])
    if k != 1.:
        luma = .2126 * linear[0] + .7152 * linear[1] + .0722 * linear[2]
        linear = wp.vec3f(luma) + (linear - wp.vec3f(luma)) * k
    c = wp.vec3f(wp.pow(_to_srgb(linear[0]), p), wp.pow(_to_srgb(linear[1]), p), wp.pow(_to_srgb(linear[2]), p))
    n, a = noise[w], shot[w]
    if n > 0. or a > 0.:
        state = wp.rand_init(seed, (w * color.shape[1] + y) * color.shape[2] + x)
        c = wp.vec3f(c[0] + (n + a * wp.sqrt(c[0])) * wp.randn(state), c[1] + (n + a * wp.sqrt(c[1])) * wp.randn(state),
                     c[2] + (n + a * wp.sqrt(c[2])) * wp.randn(state))
    if gray[w] != 0:
        luma = .299 * c[0] + .587 * c[1] + .114 * c[2]
        c = wp.vec3f(luma, luma, luma)
    for i in range(3):
        out[w, y, x, i] = wp.uint8(int(wp.clamp(c[i], 0., 1.) * 255. + .5))


def _dct_matrix(device):
    k = torch.arange(8., device=device)
    matrix = torch.cos(math.pi * (2 * k[None] + 1) * k[:, None] / 16) * math.sqrt(2 / 8)
    matrix[0] /= math.sqrt(2)
    return matrix


def _quant_table(base, quality):
    """Per-world JPEG table (worlds, 64) for ``quality`` (worlds,) in [1, 100] (IJG scaling)."""
    scale = torch.where(quality < 50, 5000. / quality, 200. - 2 * quality)
    table = torch.tensor(base, dtype=torch.float32, device=quality.device).view(1, 64)
    return ((table * scale.view(-1, 1) + 50) / 100).floor().clamp(1, 255)


_RGB_TO_YCC = ((.299, .587, .114), (-.168736, -.331264, .5), (.5, -.418688, -.081312))
_YCC_TO_RGB = ((1., 0., 1.402), (1., -.344136, -.714136), (1., 1.772, 0.))


class JpegTables:
    """The constant matrices and the per-world quantisation tables of ``jpeg`` (built once, tables per quality)."""

    def __init__(self, quality):
        device = quality.device
        d = _dct_matrix(device)
        self.dct = torch.kron(d, d)  # 64 x 64 two-dimensional DCT of a row-major 8 x 8 block
        self.to_ycc = torch.tensor(_RGB_TO_YCC, device=device)
        self.to_rgb = torch.tensor(_YCC_TO_RGB, device=device)
        self.set_quality(quality)

    def set_quality(self, quality):
        self.luma, self.chroma = _quant_table(_Q_LUMA, quality)[:, None], _quant_table(_Q_CHROMA, quality)[:, None]


def _blocks_roundtrip(plane, table, dct):
    """DCT-quantise-dequantise-IDCT every 8x8 block of ``plane`` (worlds, C, H, W), H and W multiples of 8, with
    ``table`` (worlds, 1, 64) per world; each direction is one matrix product with the 64 x 64 DCT."""
    worlds, channels, height, width = plane.shape
    blocks = plane.reshape(worlds, channels, height // 8, 8, width // 8, 8).transpose(3, 4).reshape(worlds, -1, 64)
    coeffs = torch.round(blocks @ dct.T / table) * table
    blocks = coeffs @ dct
    return blocks.view(worlds, channels, height // 8, width // 8, 8, 8).transpose(3, 4).reshape(plane.shape)


def jpeg(images, quality, tables=None):
    """Baseline JPEG round trip of float ``images`` (worlds, 3, H, W) in [0, 1] (YCbCr, 4:2:0 chroma, IJG tables at
    ``quality`` (worlds,)), without entropy coding, which is lossless. ``tables``: a JpegTables to reuse."""
    tables = tables or JpegTables(quality)
    worlds, _, height, width = images.shape
    pad_h, pad_w = -height % 16, -width % 16
    x = torch.nn.functional.pad(images, (0, pad_w, 0, pad_h), mode='replicate') * 255.
    ycc = torch.einsum('ij,njhw->nihw', tables.to_ycc, x)
    y = _blocks_roundtrip(ycc[:, :1] - 128., tables.luma, tables.dct) + 128.
    small = torch.nn.functional.avg_pool2d(ycc[:, 1:], 2)
    small = _blocks_roundtrip(small, tables.chroma, tables.dct)
    chroma = torch.nn.functional.interpolate(small, scale_factor=2, mode='nearest')
    out = torch.einsum('ij,njhw->nihw', tables.to_rgb, torch.cat((y, chroma), 1)) / 255.
    return out[..., :height, :width].clamp(0., 1.)


class SensorModel:
    """Per-world draws of the ``image`` group and their application to a BatchedCamera's colour buffer; ``active``
    is False when the group is absent (the rendered image is used as it is)."""

    def __init__(self, image, worlds, generator, device):
        self.image, self.generator, self.device, self.worlds = image, generator, torch.device(device), worlds
        ones = lambda *shape: torch.ones((worlds,) + shape, device=device)
        zeros = lambda *shape: torch.zeros((worlds,) + shape, device=device)
        self.exposure, self.gain, self.saturation, self.gamma, self.defocus = ones(), ones(3), ones(), ones(), zeros()
        self.noise, self.shot, self.blur_s = zeros(), zeros(), zeros()
        self.quality = torch.full((worlds,), 95., device=device)
        self.compress = torch.zeros(worlds, dtype=torch.bool, device=device)
        self.gray = torch.zeros(worlds, dtype=torch.int32, device=device)
        self.active = bool(image)
        # noise stream: one seed from the training generator, then a counter per frame (no draw, no sync, per frame)
        self._seed = int(torch.randint(1 << 30, (1,), generator=generator, device=device)) if self.active else 0
        self._frame = 0
        self._out = None
        self._tables = None

    def reset_where(self, mask):
        g, dev, n, image = self.generator, self.device, self.worlds, self.image
        if not image:
            return
        def put(name, value):
            current = getattr(self, name)
            m = mask.view(-1, *([1] * (current.dim() - 1)))
            current.copy_(torch.where(m, value.to(current.dtype), current))
        put('exposure', uniform(*image['exposure'], (n,), g, dev))
        put('gain', 1. + uniform(-1., 1., (n, 3), g, dev) * image['white_balance'])
        put('saturation', uniform(*image['saturation'], (n,), g, dev))
        put('gamma', uniform(*image['gamma'], (n,), g, dev))
        put('defocus', uniform(*image['defocus_sigma_px'], (n,), g, dev))
        put('noise', uniform(*image['noise_std'], (n,), g, dev))
        put('shot', uniform(*image['shot_noise'], (n,), g, dev))
        put('blur_s', uniform(*image['motion_blur']['exposure_s'], (n,), g, dev))
        put('quality', uniform(*image['jpeg']['quality'], (n,), g, dev))
        if image['jpeg']['probability'] > 0:
            if self._tables is None:
                self._tables = JpegTables(self.quality)
            self._tables.set_quality(self.quality)
        put('compress', torch.rand(n, generator=g, device=dev) < image['jpeg']['probability'])
        put('gray', torch.rand(n, generator=g, device=dev) < image['grayscale_probability'])

    def __call__(self, color, image_velocity=None):
        """uint8 (worlds, H, W, 3) of the drawn sensor applied to ``color`` (Warp (worlds, H, W) packed RGBA uint32,
        BatchedCamera.color_buffer); ``image_velocity`` (worlds, 2) px/s of the optical centre (motion blur)."""
        worlds, height, width = color.shape
        if self._out is None or self._out.shape[1:3] != (height, width):
            self._out = torch.empty((worlds, height, width, 3), dtype=torch.uint8, device=self.device)
        image = self.image
        streak = torch.zeros((worlds, 2), device=self.device)
        if image_velocity is not None and image['motion_blur']['exposure_s'][1] > 0:
            streak = image_velocity * self.blur_s[:, None]
            length = streak.norm(dim=1, keepdim=True)
            limit = image['motion_blur']['max_px']
            streak = torch.where(length > limit, streak * limit / length.clamp_min(1e-6), streak)
        self._frame += 1
        f = lambda t, dtype=wp.float32: wp.from_torch(t.contiguous(), dtype=dtype)
        wp.launch(_sensor, dim=(worlds, height, width), device=str(color.device),
                  inputs=[color, f(self.defocus), f(streak, wp.vec2f), f(self.exposure), f(self.gain, wp.vec3f),
                          f(self.saturation), f(self.gamma), f(self.noise), f(self.shot), f(self.gray, wp.int32),
                          (self._seed + self._frame * 7919) % (1 << 31)],
                  outputs=[wp.from_torch(self._out, dtype=wp.uint8)])
        if image['jpeg']['probability'] <= 0:
            return self._out
        x = self._out.permute(0, 3, 1, 2).float() / 255.
        compressed = (jpeg(x, self.quality, self._tables) * 255. + .5).to(torch.uint8).permute(0, 2, 3, 1)
        return torch.where(self.compress.view(-1, 1, 1, 1), compressed, self._out)
