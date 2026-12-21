"""Shot planning (which views), WORKBENCH shading, the comparison sheet and per-object numbers."""
import math
from fnmatch import fnmatchcase

import numpy as np
from PIL import Image, ImageDraw

from ars.agent_workflows_verified.scene_tools.rendering import camera as cam_mod

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180),
           (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255),
           (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180)]


def object_color(index):
    return PALETTE[index % len(PALETTE)]


# ---------------------------------------------------------------- views

def orbit_cameras(name, lo, hi, n=4, elevation_deg=30.0, lens=35.0, resolution=(960, 540)):
    """n PERSP cameras on a circle around an AABB, all framing it (look_at its centre)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    centre = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 0.05)
    sensor_h = 36.0 * resolution[1] / resolution[0]
    half_v = math.atan(sensor_h / 2 / lens)
    dist = radius / math.sin(half_v) * 1.05
    cams = []
    for i in range(n):
        az = math.radians(-90.0 + 360.0 * i / n)  # first view from -Y (Blender "front")
        el = math.radians(elevation_deg)
        loc = centre + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        cams.append({**cam_mod.DEFAULTS, "name": f"orbit_{name}_{i}", "location": loc.tolist(),
                     "look_at": centre.tolist(), "lens": lens, "resolution_x": resolution[0],
                     "resolution_y": resolution[1], "clip_start": 0.01, "clip_end": dist * 4 + 10})
    return cams


def top_camera(lo, hi, max_side=1024):
    """ORTHO camera looking straight down (image up = world +Y) framing the AABB."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ex, ey = max(hi[0] - lo[0], 0.1) * 1.08, max(hi[1] - lo[1], 0.1) * 1.08
    if ex >= ey:
        rx, ry = max_side, max(1, int(round(max_side * ey / ex)))
    else:
        rx, ry = max(1, int(round(max_side * ex / ey))), max_side
    centre = (lo + hi) / 2
    height = float(hi[2]) + 1.0
    return {**cam_mod.DEFAULTS, "name": "top", "type": "ORTHO", "location": [float(centre[0]), float(centre[1]), height],
            "rotation_euler_deg": [0.0, 0.0, 0.0], "ortho_scale": float(max(ex, ey)), "resolution_x": rx,
            "resolution_y": ry, "clip_start": 0.01, "clip_end": height - float(lo[2]) + 1.0}


# ---------------------------------------------------------------- shading

def workbench(depth, ids, normals, view_dirs, colors, background=(48, 48, 52), albedo=None):
    """Blender-Workbench-like studio shading: albedo * (ambient + headlight + soft key), sRGB uint8. The albedo is
    colors[id] (linear), or the per-pixel ``albedo`` HxWx3 where given (textured geoms)."""
    H, W = ids.shape
    out = np.empty((H, W, 3), dtype=np.float64)
    out[:] = np.asarray(background, float) / 255.0
    hit = ids >= 0
    if hit.any():
        n = normals[hit]
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        v = -view_dirs.reshape(H, W, 3)[hit]
        n = np.where((n * v).sum(1, keepdims=True) < 0, -n, n)  # shade both sides
        key = np.array([0.3, -0.5, 0.81])
        key /= np.linalg.norm(key)
        shade = 0.22 + 0.48 * np.clip((n * v).sum(1), 0, 1) + 0.22 * np.clip(n @ key, 0, 1)
        out[hit] = (np.asarray(colors, float)[ids[hit]][:, :3] if albedo is None else albedo[hit]) * shade[:, None]
    lin = np.clip(out, 0, 1)
    srgb = np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055)
    srgb[~hit] = out[~hit]  # background given in sRGB already
    return (srgb * 255 + 0.5).astype(np.uint8)


def boundaries(obj_index):
    """Pixels on either side of a change of object index (4-neighbour)."""
    b = np.zeros(obj_index.shape, bool)
    d = obj_index[1:, :] != obj_index[:-1, :]
    b[1:, :] |= d
    b[:-1, :] |= d
    d = obj_index[:, 1:] != obj_index[:, :-1]
    b[:, 1:] |= d
    b[:, :-1] |= d
    return b


def outline(base_u8, obj_index):
    """Object outlines (one colour per object) drawn over a reference image."""
    out = base_u8.copy()
    edges = boundaries(obj_index)
    for k in np.unique(obj_index[edges]):
        if k < 0:
            continue
        sel = edges & (obj_index == k)
        out[sel] = object_color(int(k))
    return out


def label_objects(img, obj_index, names, pattern="*"):
    """Object names written on an image, each at the object pixel nearest the centroid of its visible pixels, in a
    box of the object's outline colour; ``pattern`` is a glob over object names."""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for k in sorted({int(x) for x in np.unique(obj_index) if x >= 0}):
        if not fnmatchcase(names[k], pattern):
            continue
        ys, xs = np.nonzero(obj_index == k)
        i = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        w = int(d.textlength(names[k])) + 6
        x0 = int(min(max(xs[i] - w // 2, 0), max(img.shape[1] - w, 0)))
        y0 = int(min(max(ys[i] - 7, 0), max(img.shape[0] - 14, 0)))
        d.rectangle([x0, y0, x0 + w, y0 + 13], fill=(0, 0, 0), outline=object_color(k))
        d.text((x0 + 3, y0 + 1), names[k], fill=(255, 255, 255))
    return np.asarray(im)


def depth_diff_image(model, scan, tol, obj_index):
    """Signed model-minus-scan depth on object pixels: grey = agree, blue = model in front of the scan, red = model
    behind it (saturated at 2*tol); dark = no object; black = object where the scan has no surface."""
    H, W = model.shape
    img = np.full((H, W, 3), 24, np.uint8)
    obj = obj_index >= 0
    img[obj & ~np.isfinite(scan)] = 0
    both = np.isfinite(model) & np.isfinite(scan) & obj
    x = np.clip(np.nan_to_num((model - scan) / (2 * tol)), -1, 1)
    grey, red, blue = np.array([170.0, 170.0, 170.0]), np.array([230.0, 30.0, 30.0]), np.array([30.0, 80.0, 240.0])
    a = np.abs(x)[..., None]
    rgb = np.where(x[..., None] > 0, grey * (1 - a) + red * a, grey * (1 - a) + blue * a)
    img[both] = rgb[both].astype(np.uint8)
    return img


def object_stats(model, scan, obj_index, names, tol):
    """Per object: visible pixels, scan coverage, median |model - scan| and the share beyond tol (both hit)."""
    rows = {}
    for k, name in enumerate(names):
        sel = obj_index == k
        n = int(sel.sum())
        if not n:
            continue
        both = sel & np.isfinite(scan) & np.isfinite(model)
        row = {"pixels": n, "scan_coverage": round(float(both.sum()) / n, 3)}
        if both.any():
            d = model[both] - scan[both]
            row.update(median_abs_m=round(float(np.median(np.abs(d))), 4), mean_signed_m=round(float(d.mean()), 4),
                       beyond_tol=round(float((np.abs(d) > tol).mean()), 3))
        rows[name] = row
    return rows


# ---------------------------------------------------------------- sheet

def _label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    w = int(d.textlength(text)) + 8
    d.rectangle([0, 0, w, 14], fill=(0, 0, 0))
    d.text((4, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


def sheet(tiles, legend, max_tile_width=720):
    """2-column grid of labelled tiles plus a legend strip (object colours and names)."""
    H, W = tiles[0][1].shape[:2]
    s = min(1.0, max_tile_width / W)
    tw, th = max(1, int(W * s)), max(1, int(H * s))
    cells = [_label(np.asarray(Image.fromarray(t).resize((tw, th), Image.Resampling.BILINEAR)), name) for name, t in tiles]
    while len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.concatenate(cells[i:i + 2], 1) for i in range(0, len(cells), 2)]
    grid = np.concatenate(rows, 0)
    per_row = max(1, (2 * tw) // 180)
    lh = 16 * ((len(legend) + per_row - 1) // per_row) + 4
    strip = Image.new("RGB", (grid.shape[1], max(lh, 20)), (20, 20, 20))
    d = ImageDraw.Draw(strip)
    for i, (k, name) in enumerate(legend):
        x, y = 4 + (i % per_row) * 180, 4 + (i // per_row) * 16
        d.rectangle([x, y + 2, x + 10, y + 12], fill=object_color(k))
        d.text((x + 14, y), name[:26], fill=(230, 230, 230))
    return np.concatenate([grid, np.asarray(strip)], 0)
