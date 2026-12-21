"""Texture coordinates for look-file textures (refs/look.md), one (u, v) per triangle corner.

UVs are metric: positions in the geom's own frame as written in the MJCF (a mesh in its file's coordinates)
divided by the texture's ``tile_m`` (metres covered by one repeat), plus ``offset`` (in repeats). v points up in
the image (OBJ convention: v = 0 is the bottom row). Corner UVs never change vertices or faces, so depth
comparisons and ray casting are unaffected.

Projections: "box" (the fallback for a "mesh" look texture on a geom without texture coordinates) picks, per triangle, the local axis its normal is closest to and projects onto the other two
(sides: v along +z; top and bottom: v along +y; never mirrored when seen from outside); "planar_xy|xz|yz" is
ARS's projection (u, v = first, second axis / size + offset); "mesh" uses the mesh's own texture coordinates,
with a look v2 ``transform`` (glTF KHR_texture_transform) applied as ARS does (base.contracts.render.appearance);
"mjcf" is an MJCF material texture on a primitive, mapped as MuJoCo does (base.contracts.render.mjcf_texture).
"""
import numpy as np
from PIL import Image

from ars.base.contracts.render import mjcf_texture
from ars.base.contracts.render.appearance import uv_transform

_PLANAR = {"planar_xy": (0, 1), "planar_xz": (0, 2), "planar_yz": (1, 2)}
_EYE = np.eye(3)


def _box(corners):
    """corners (F, 3, 3) -> (F, 3, 2) metric box-projection coordinates."""
    n = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    axis = np.argmax(np.abs(n), axis=1)
    sign = np.where(n[np.arange(len(n)), axis] < 0, -1.0, 1.0)
    normal = _EYE[axis] * sign[:, None]
    up = np.where((axis == 2)[:, None], _EYE[1], _EYE[2])  # top/bottom: +y; sides: +z
    right = np.cross(up, normal)  # seen from outside (looking along -normal), right x up is not mirrored
    return np.stack([np.einsum("fck,fk->fc", corners, right), np.einsum("fck,fk->fc", corners, up)], -1)


def corner_uvs(g, texture):
    """(F, 3, 2) UVs of geom ``g`` for a normalized look texture, or None when the projection is "mesh" and the
    geom has no texture coordinates."""
    local = g.local if g.local is not None else g.vertices
    corners = np.asarray(local, dtype=np.float64)[g.faces]
    projection = texture["projection"]
    if projection == "mjcf":
        uv = mjcf_texture.uvs(g.source, g.kind.upper(), g.source["size"], corners.tolist())
        return np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    if projection == "mesh":
        if g.texcoord is None:
            return None
        uv = np.asarray(g.texcoord, dtype=np.float64)
        if "transform" in texture:
            matrix = np.asarray(uv_transform(texture["transform"]), dtype=np.float64)
            uv = uv @ matrix[:, :2].T + matrix[:, 2]
    elif projection == "box":
        uv = _box(corners)
    else:
        a, b = _PLANAR[projection]
        uv = corners[:, :, [a, b]]
    if projection != "mesh":
        uv = uv / np.asarray(texture["tile_m"], dtype=np.float64)
    return uv + np.asarray(texture.get("offset", (0.0, 0.0)), dtype=np.float64)


_IMAGES = {}


def image_linear(path):
    """Texture as linear RGB float32 (H, W, 3), row 0 at the top; sRGB-decoded like Nyx and Blender do."""
    key = str(path)
    if key not in _IMAGES:
        c = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        _IMAGES[key] = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4).astype(np.float32)
    return _IMAGES[key]


def mean_linear(path):
    """Mean linear colour of a texture (what ARS shows when it cannot map the texture)."""
    return list(mjcf_texture.mean_color(str(path)))


def sample(path, uv):
    """Bilinear, repeating lookup of texture ``path`` at (N, 2) UVs -> (N, 3) linear RGB."""
    img = image_linear(path)
    H, W = img.shape[:2]
    x = (np.asarray(uv[:, 0], dtype=np.float64) % 1.0) * W - 0.5
    y = (1.0 - np.asarray(uv[:, 1], dtype=np.float64) % 1.0) * H - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, x1, y0, y1 = x0 % W, (x0 + 1) % W, y0 % H, (y0 + 1) % H
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bottom * fy
