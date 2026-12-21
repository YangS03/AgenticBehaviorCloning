"""Light facts of every map in content/environments/index.json, written into its entries (README there).

Per map, from the file's own linear values (luminance Y = Rec. 709 0.2126 R + 0.7152 G + 0.0722 B; Nyx scales them by
``environment.multiplier``): ``mean`` and ``p99`` over the sphere (each pixel weighted by its solid angle), ``max``
(the brightest pixel, e.g. a sun), and the direction of the brightest region above the horizon (the brightest
16 x 16 pixel block of the upper half: a light source or window, not a sunlit floor patch): ``peak_azimuth_deg`` (about world +Z from +X, counter-clockwise seen from above) and ``peak_elevation_deg`` (above the
horizon), both at ``rotation_deg`` 0 in the ARS convention (base.contracts.world_frame.env_direction). To turn the
peak toward azimuth A: ``rotation_deg = peak_azimuth_deg - A``.

    python tools/assets/hdri_facts.py [--check]    (from the repository root; --check only compares)

Only numpy and the repository's own .hdr reader. Same files, same output.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from ars.app.learning.render_randomization.background import read_hdr  # noqa: E402
from ars.base.contracts.world_frame import env_direction  # noqa: E402

INDEX = ROOT / "content/environments/index.json"
BLOCK = 16
FIELDS = ("peak_azimuth_deg", "peak_elevation_deg", "mean", "p99", "max")


def _round(value, digits=4):
    return float(f"{value:.{digits}g}")


def facts(path):
    rgb = read_hdr(path).astype(np.float64)
    y = rgb @ np.array([.2126, .7152, .0722])
    height, width = y.shape
    rows = (np.arange(height) + .5) / height
    weight = np.repeat(np.cos(np.pi * (.5 - rows))[:, None], width, 1)  # solid angle of a lat-long pixel
    order = np.argsort(y, axis=None)
    cumulative = np.cumsum(weight.ravel()[order])
    p99 = y.ravel()[order][np.searchsorted(cumulative, .99 * cumulative[-1])]
    blocks = y[:height // BLOCK * BLOCK, :width // BLOCK * BLOCK].reshape(height // BLOCK, BLOCK, width // BLOCK, BLOCK).mean((1, 3))
    upper = blocks[:blocks.shape[0] // 2]
    by, bx = np.unravel_index(np.argmax(upper), upper.shape)
    x, yy, z = env_direction((bx + .5) * BLOCK / width, (by + .5) * BLOCK / height)
    return dict(peak_azimuth_deg=round(math.degrees(math.atan2(yy, x)), 1),
                peak_elevation_deg=round(math.degrees(math.asin(max(-1., min(1., z)))), 1),
                mean=_round(float((y * weight).sum() / weight.sum())), p99=_round(float(p99)), max=_round(float(y.max())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="exit 1 when index.json differs from the computed facts")
    args = parser.parse_args()
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    changed = []
    for entry in index["environments"]:
        new = facts(INDEX.parent / entry["file"])
        if any(entry.get(k) != v for k, v in new.items()):
            changed.append(entry["id"])
        entry.update(new)
        print(entry["id"], json.dumps(new))
    if args.check:
        sys.exit(1 if changed else 0)
    INDEX.write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
