"""Tileable woven linen textures (two albedos, one normal map) for the cushion covers; deterministic, numpy + Pillow.

One tile is 256 px; every period divides it, so the tile wraps without a seam. The cover maps one tile to 0.16 m
(appearance.json).
python textures.py <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
COLORS = {'terracotta_linen.png': (.76, .42, .30), 'sage_linen.png': (.38, .62, .55)}  # sRGB yarn colours


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    y, x = np.mgrid[0:N, 0:N].astype(np.float64)
    rng = np.random.default_rng(42)
    warp, weft = np.sin(2 * np.pi * x / 8.), np.sin(2 * np.pi * y / 8.)
    cell = ((x // 8).astype(int) + (y // 8).astype(int)) & 1  # plain weave: warp over weft, then under
    weave = np.where(cell == 0, .55 * warp + .25 * weft, .25 * warp + .55 * weft)
    slub = (np.sin(2 * np.pi * x / 64. + .7) * .15 + np.sin(2 * np.pi * x / 32.) * .08
            + np.sin(2 * np.pi * y / 64. + 1.3) * .15 + np.sin(2 * np.pi * y / 16.) * .08)
    grain = rng.normal(0., .04, (N, N))
    height = .16 * weave + .10 * slub + grain
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 2.2
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 2.2
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)  # OpenGL (+Y up): image rows run down
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Image.fromarray(((n * .5 + .5) * 255 + .5).astype(np.uint8)).save(out / 'linen_normal.png', optimize=True)
    shade = np.clip(.88 + .18 * weave + .08 * slub + .5 * grain, .65, 1.12)[..., None]
    for name, rgb in COLORS.items():
        image = np.clip(np.asarray(rgb)[None, None] * shade * 255., 0, 255).astype(np.uint8)
        Image.fromarray(image).save(out / name, optimize=True)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / 'textures')
