"""Tileable terry-cloth textures (albedo, normal map) for the cloth-grasp towel; deterministic, numpy + Pillow.

One tile is 10 mm of cloth: 14 x 12 pile loops, both pile warps of 7 x 6 per side (13 warp/cm, 17 weft/cm, Sekerden 2012),
overlapping so the pile hides the ground weave.
python textures.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N, TILE_MM = 224, 10.
COLOR = np.array([.34, .014, .03])  # linear RGB of the yarn: the crimson towel of caryx EA1-0002


def height():
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:N, 0:N] * TILE_MM / N
    h = np.zeros((N, N))
    tone = np.zeros((N, N))
    for i in range(14):
        for j in range(12):
            cx = (i + .5 + (j % 2) * .5 + rng.normal(0, .2)) * TILE_MM / 14
            cy = (j + .5 + rng.normal(0, .2)) * TILE_MM / 12
            a = rng.uniform(0, np.pi)
            dx = (x - cx + TILE_MM / 2) % TILE_MM - TILE_MM / 2  # periodic distance: the tile wraps
            dy = (y - cy + TILE_MM / 2) % TILE_MM - TILE_MM / 2
            u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
            r = np.sqrt((u / .55) ** 2 + (v / .38) ** 2)  # elliptic loop footprint, mm
            ring = np.exp(-((r - .8) / .35) ** 2)  # a loop is a raised ring of yarn
            bump = ring * rng.uniform(.6, 1.)
            tone = np.where(bump > h, rng.uniform(-.06, .06), tone)
            h = np.maximum(h, bump)
    fibre = np.real(np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * _lowpass(N, 40)))
    return h + .15 * fibre / np.abs(fibre).max(), tone


def _lowpass(n, cut):
    k = np.fft.fftfreq(n) * n
    kk = np.sqrt(k[:, None] ** 2 + k[None, :] ** 2)
    return np.exp(-(kk / cut) ** 2)


def srgb(linear):
    linear = np.clip(linear, 0, 1)
    return np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    h, tone = height()
    occlusion = .55 + .45 * (h - h.min()) / np.ptp(h)  # crevices between loops are darker
    albedo = COLOR[None, None] * occlusion[..., None] * (1 + tone[..., None])
    Image.fromarray((srgb(albedo) * 255 + .5).astype(np.uint8)).save(out / 'terry_albedo.png', optimize=True)
    px = TILE_MM / N  # mm per pixel; heights in units of ~1 mm loops
    gy, gx = np.gradient(h * .9, px)
    n = np.stack([-gx, gy, np.ones_like(h)], -1)  # OpenGL (+Y up): image rows run down
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(((n * .5 + .5) * 255 + .5).astype(np.uint8)).save(out / 'terry_normal.png', optimize=True)


if __name__ == '__main__':
    main(sys.argv[1])
