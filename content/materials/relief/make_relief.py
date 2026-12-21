"""Regenerate the tileable relief normal maps (tangent space, OpenGL green-up) from analytic height fields.

    python content/materials/relief/make_relief.py

knurl: diamond knurling (two crossed 45-degree ridge sets); weave: plain-weave fabric (alternating over/under yarns);
stipple: rubber grip dots on a hexagonal lattice. Heights are in tile units; TILT sets the steepest normal tilt.
"""
from pathlib import Path

import numpy as np
from PIL import Image

N = 128
TILT = np.tan(np.radians(40.))  # tangent of the steepest normal tilt


def knurl(u, v):
    ridge = lambda t: 1 - 2 * np.abs((t % 1) - .5)
    return np.minimum(ridge(4 * (u + v)), ridge(4 * (u - v)))


def weave(u, v):
    cells = 8
    i, j = np.floor(u * cells), np.floor(v * cells)
    fu, fv = (u * cells) % 1, (v * cells) % 1
    over = (i + j) % 2 == 0
    warp_yarn = np.sin(np.pi * fu) * np.where(over, 1., .5)
    weft_yarn = np.sin(np.pi * fv) * np.where(over, .5, 1.)
    return np.maximum(warp_yarn, weft_yarn)


def stipple(u, v):
    n = 6  # dots on a centred square lattice
    x, y = u * n, v * n
    r = np.minimum(np.hypot(x % 1 - .5, y % 1 - .5), np.hypot((x + .5) % 1 - .5, (y + .5) % 1 - .5))
    return np.clip(1 - (r / .25) ** 2, 0, 1) ** .5


def normal_map(height):
    gy, gx = np.gradient(height, 1. / N)
    k = TILT / np.percentile(np.hypot(gx, gy), 99)  # the steepest 1 % of the relief tilts by about TILT
    n = np.stack([-k * gx, k * gy, np.ones_like(height)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.uint8(np.round((n * .5 + .5) * 255))


if __name__ == '__main__':
    v, u = (np.mgrid[0:N, 0:N] + .5) / N
    for name, field in (('knurl', knurl), ('weave', weave), ('stipple', stipple)):
        h = field(u, v)
        # wrap the gradient: pad by one tile edge so the map tiles
        Image.fromarray(normal_map(np.pad(h, 1, mode='wrap'))[1:-1, 1:-1]).save(Path(__file__).with_name(f'{name}.png'), optimize=True)
