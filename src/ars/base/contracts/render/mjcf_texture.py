"""MJCF material textures as MuJoCo 3.15's renderer maps them; every ARS renderer and the real2sim agent renders use
this one rule (README.md#mjcf-textures).

A record is what ARS keeps per geom (base.contracts.render.source_material.render_record): ``{fields, size, texrepeat,
texuniform}`` and, with a colour texture, its ``path`` (the absolute image file, None for a ``builtin``
procedural texture) and ``type`` 0 2d / 1 cube / 2 skybox (``mjtTexture``). Geom kinds are the upper-case names
Newton and MuJoCo share (BOX, PLANE, MESH, ...); ``size`` is the MJCF geom size.

MuJoCo 3.15.0 sources: builtin UVs in ``src/render/classic/render_context.c`` (plane grid, box faces, round
geoms), texrepeat/texuniform in ``render_gl3.c`` ``settexture`` (texuniform multiplies texrepeat by the drawn
geom's size[0], size[1]: the radius twice for spheres, capsules and cylinders), the colour in
``src/engine/engine_vis_visualize.c`` ``setMaterial`` (a geom rgba other than 0.5 0.5 0.5 1 replaces the
material rgba; the texture multiplies it).

Mapped: a 2d file texture on a plane, box, sphere, ellipsoid, capsule, cylinder or height field, and on a mesh
with texture coordinates (its own UVs, scaled like a glTF ``KHR_texture_transform``). Anything else (cube and
skybox textures, builtin textures, meshes without UVs) shows the texture's mean colour times rgba, or rgba alone
for builtin textures, which have no file.
"""
import math
from functools import lru_cache

from ars.base.contracts.render.appearance import TEXTURE_SLOTS

PRIMITIVES = ('PLANE', 'BOX', 'SPHERE', 'ELLIPSOID', 'CAPSULE', 'CYLINDER', 'HFIELD')
MESHES = ('MESH', 'CONVEX_MESH')
_ROUND = ('SPHERE', 'CAPSULE', 'CYLINDER')
DEFAULT_RGBA = (.5, .5, .5, 1.)


def rgba(geom_rgba, material_rgba):
    """The colour MuJoCo draws: the geom rgba unless it is the default, else the material rgba."""
    return list(material_rgba) if [float(c) for c in geom_rgba] == list(DEFAULT_RGBA) else list(geom_rgba)


def unsupported(texture, kind, mesh_uvs=False):
    """Why ARS cannot draw ``texture`` on a geom of ``kind`` the way MuJoCo does, or None when it can."""
    if texture['type'] != 0:
        return ('cube', 'skybox')[texture['type'] - 1] + ' texture'
    if texture['path'] is None:
        return 'builtin texture'
    if kind in MESHES and not mesh_uvs:
        return 'mesh without texture coordinates'
    return None if kind in PRIMITIVES + MESHES else f'{kind.lower()} geom'


def repeat(texture, kind, size):
    """Texture repeats along u and v (render_gl3.c settexture, explicit-UV branch)."""
    rep = [float(r) if r > 0 else 1. for r in texture['texrepeat']]
    if texture['texuniform']:
        drawn = (size[0], size[0]) if kind in _ROUND else (size[0], size[1])
        rep = [r * s if s > 0 else r for r, s in zip(rep, drawn)]
    return rep


def material(record, kind, mesh_uvs):
    """Material fields (base.contracts.render.appearance v2 names) of ``record``: its source fields with every texture
    slot mapped. Primitives take ``projection: mjcf`` (``uvs`` below); meshes keep their UVs with the repeat as a
    transform scale, and a mesh without UVs keeps no texture."""
    fields = dict(record['fields'])
    mapping = dict(projection='mjcf')
    if kind in MESHES:
        mapping = dict(projection='mesh', texcoord=0, transform=dict(scale=repeat(record, kind, record['size'])))
    for slot in fields.keys() & TEXTURE_SLOTS.keys():
        if kind in MESHES and not mesh_uvs:
            del fields[slot]
        else:
            fields[slot] = {**fields[slot], **mapping}
    return fields


def fallback(record):
    """``record`` for a colour texture ARS cannot map: no colour texture, the mean texture colour times the base
    colour instead."""
    fields = {k: v for k, v in record['fields'].items() if k != 'base_color_texture'}
    fields['base_color'] = fallback_color(record, fields['base_color'])
    return {**{k: v for k, v in record.items() if k not in ('path', 'type')}, 'fields': fields}


@lru_cache(maxsize=64)
def mean_color(path):
    """Mean linear RGB of an image file (sRGB-decoded per pixel, as renderers sample it)."""
    from PIL import Image
    with Image.open(path) as image:
        histogram = image.convert('RGB').histogram()
    lut = [i / 255. / 12.92 if i <= 10 else ((i / 255. + .055) / 1.055) ** 2.4 for i in range(256)]
    out = []
    for channel in range(3):
        counts = histogram[256 * channel:256 * (channel + 1)]
        out.append(sum(c * v for c, v in zip(counts, lut)) / max(sum(counts), 1))
    return tuple(out)


def fallback_color(texture, color):
    """What a shape shows when its texture is not mapped: mean texture colour times ``color`` (linear)."""
    if texture['path'] is None:
        return tuple(float(c) for c in color[:3])
    return tuple(float(c) * m for c, m in zip(color[:3], mean_color(texture['path'])))


def uvs(texture, kind, size, triangles):
    """Per-corner UVs in the OBJ convention (v up) for ``triangles`` (three (x, y, z) corners each, geom frame):
    MuJoCo's builtin UVs (image-row t) times the repeat, then v = 1 - t."""
    if kind == 'HFIELD':  # 2D texgen branch: s = .5 r x / size - .5, t = -.5 r y / size - .5
        rep = [float(r) * (1. if texture['texuniform'] else 1. / s) for r, s in zip(texture['texrepeat'], size[:2])]
        return [(.5 * rep[0] * p[0] - .5, 1. + .5 * rep[1] * p[1] + .5) for tri in triangles for p in tri]
    rep = repeat(texture, kind, size)
    shift = .5 if kind == 'PLANE' and min(size[:2]) <= 0 else 0.  # an infinite plane is translated by -0.5
    out = []
    for tri in triangles:
        for s, t in _builtin(kind, size, tri):
            out.append((s * rep[0] - shift, 1. - (t * rep[1] - shift)))
    return out


def _builtin(kind, size, tri):
    """MuJoCo's (s, t) at the corners of one triangle of a builtin geom."""
    if kind == 'BOX':
        a, b, c = tri
        n = _cross([b[i] - a[i] for i in range(3)], [c[i] - a[i] for i in range(3)])
        axis = max(range(3), key=lambda i: abs(n[i]))
        u, v = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
        return [(.5 + .5 * p[u] / size[u], .5 - .5 * p[v] / size[v]) for p in tri]
    if kind == 'PLANE':
        half = [s if s > 0 else 1. for s in size[:2]]
        base = [.5 if s > 0 else 0. for s in size[:2]]
        return [(base[0] + p[0] / (2 * half[0]), base[1] - p[1] / (2 * half[1])) for p in tri]
    radius = size[0]
    scale = size if kind == 'ELLIPSOID' else (radius, radius, radius)
    local = [[p[i] / scale[i] for i in range(3)] for p in tri]
    if kind == 'CYLINDER' and max(p[2] for p in tri) - min(p[2] for p in tri) < 1e-7:  # cap
        return [(.5 + .5 * q[0], .5 + .5 * q[1]) for q in local]
    s = [math.atan2(q[1], q[0]) % (2 * math.pi) / (2 * math.pi) for q in local]
    if max(s) - min(s) > .5:  # across the seam
        s = [x + 1. if x < .5 else x for x in s]
    pole = [math.hypot(q[0], q[1]) < 1e-7 for q in local]
    if any(pole):
        middle = sum(x for x, at in zip(s, pole) if not at) / 2.
        s = [middle if at else x for x, at in zip(s, pole)]
    if kind in ('SPHERE', 'ELLIPSOID'):
        t = [math.acos(min(1., max(-1., q[2]))) / math.pi for q in local]
    else:
        half = size[1]
        t = [.5 - p[2] / (2 * half) for p in tri]
        mean_z = sum(p[2] for p in tri) / 3.
        if kind == 'CAPSULE' and mean_z > half:
            t = [1. - 2 * math.asin(min(1., max(0., (p[2] - half) / radius))) / math.pi for p in tri]
        elif kind == 'CAPSULE' and mean_z < -half:
            t = [-2 * math.asin(min(0., max(-1., (p[2] + half) / radius))) / math.pi for p in tri]
    return list(zip(s, t))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
