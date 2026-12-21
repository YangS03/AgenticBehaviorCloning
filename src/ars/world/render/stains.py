"""Stain drawing shared by every renderer (Nyx, newton_warp, OVRTX).

A stain is an ``ars.world.physics.effects.common.wiping.contamination.SurfaceField`` mask. ``drawn_stains`` says which drawn shape shows which
field; ``StainTexture`` bakes a surface's base colour (and texture) x mask into an sRGB image for each new mask
revision. A renderer only draws ``field.geometry`` (atlas UVs) with that image and uploads it when ``bake`` says it
changed.

Wiping needs contacts, so a stain usually lives on a collision geom; asset packs pair that hidden geom with a
separate visual mesh, which is what cameras see. ``carried_stains`` gives each such visual shape a field of its own
that reads the stain through: every visual texel shows the mask of the nearest stained texels that face the same way
and lie within reach of it (inverse-distance blend). The mask is read again from the stained fields whenever one of
their revisions changes, so each rendered frame shows that frame's stain.

A polish surface (spec ``polish``) draws no stain colour: its bake is an ORM image (occlusion 1, roughness and
metallic of each texel's finish, SurfaceField.finish) that renderers with ORM textures (Nyx, OVRTX) draw with unit
roughness and metallic factors; newton_warp draws colour only.
"""
import weakref
import numpy as np

UV_TEXEL = .001   # m: atlas texel when a mesh's own UVs lie in [0, 1] (the atlas is then its texture space)
BOX_TEXEL = .002  # m: atlas texel of a box-projection atlas (shapes without usable UVs: none, tiled or overlapping)
UV_MAX = BOX_MAX = 1024  # atlas side caps
FACING = .5       # least cosine between a visual texel's normal and the normal of a stained texel it reads
NEIGHBOURS = 4    # stained texels blended per visual texel
CANDIDATES = 8    # nearest texels (in position and normal) searched for them
OVERLAP_MAX = .02  # UV atlases with more texels covered twice than this are not used (mirrored or shared islands)
REACH_MIN = .015  # m: least reach of a carried stain, so whether a stain is carried does not depend on texel size


class CarriedStain:
    """What one visual shape shows of stains on hidden shapes. Reads like a SurfaceField for the renderer's bake:
    ``spec`` (colour of the first stain), ``mask``/``revision`` (from the stained fields), ``xyz``/``area`` (texel
    positions in the visual shape frame, coverage) and ``geometry`` (the visual surface with atlas UVs), plus
    ``texture_uv``: the shape's own texture coordinates per texel when the atlas is not its texture space."""

    def __init__(self, sources, xyz, covered, geometry, texture_uv):
        self.sources = sources  # [(field, visual texels [p], stained texels [p, k], weights [p, k])]
        self.spec = sources[0][0].spec
        self.xyz, self.area, self.geometry, self.texture_uv = xyz, covered.astype(np.float64), geometry, texture_uv

    @property
    def revision(self):
        return tuple(field.revision for field, *_ in self.sources)

    def _read(self, attribute):
        out = np.zeros(self.area.size, dtype=np.float32)
        for field, texels, near, weight in self.sources:
            out[texels] = np.maximum(out[texels], (getattr(field, attribute).ravel()[near] * weight).sum(1))
        return out.reshape(self.area.shape)

    @property
    def mask(self):
        return self._read('mask')

    @property
    def color_map(self):
        if not any(getattr(field, 'color_map', None) is not None for field, *_ in self.sources):
            return None
        rgb = np.zeros((self.area.size, 3), dtype=np.float64)
        total = np.zeros(self.area.size, dtype=np.float64)
        for field, texels, near, weight in self.sources:
            cm = getattr(field, 'color_map', None)
            if cm is None:
                c = np.broadcast_to(np.asarray(field.spec.get('color', [.16, .06, .02]), dtype=np.float64), (*field.mask.shape, 3))
            else:
                c = np.asarray(cm, dtype=np.float64)
            m = field.mask.ravel()[near] * weight
            wsum = m.sum(1)
            c_flat = c.reshape(-1, 3)[near]
            rgb[texels] += (c_flat * m[..., None]).sum(1)
            total[texels] += wsum
        default = np.asarray(self.spec.get('color', [.16, .06, .02]), dtype=np.float64)
        out = np.where(total[:, None] > 1.e-8, rgb / np.maximum(total[:, None], 1.e-8), default)
        return out.reshape((*self.area.shape, 3)).astype(np.float32)

    @property
    def initial(self):
        return self._read('initial')

    @property
    def marked(self):
        return (self.area > 0) & (self.initial > 0)

    def finish(self, mask=None):
        from ars.world.physics.effects.common.wiping.contamination import SurfaceField
        return SurfaceField.finish(self, mask)


def _matrix(pose):
    """4 x 4 body_from_shape of a RenderShape local pose (px, py, pz, qx, qy, qz, qw)."""
    x, y, z, w = (float(v) for v in pose[3:7])
    m = np.eye(4)
    m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    m[:3, 3] = [float(v) for v in pose[:3]]
    return m


def _surface(meshes, shape):
    """Shape-frame triangle corners [m, 3, 3], corner normals [m, 3, 3] or None, corner mesh UVs [m, 3, 2] or None."""
    from ars.world.render.scene import display_mesh, has_mesh_uvs, tessellate
    if shape.type not in ('MESH', 'CONVEX_MESH'):
        vertices, faces = tessellate(shape.type, shape.scale, source=meshes.get(shape.index))
        return np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64).reshape(-1, 3)], None, None
    points, indices, normals, source = display_mesh(meshes, shape)
    scale = np.asarray(shape.scale, dtype=np.float64)
    faces = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    tri = (np.asarray(points, dtype=np.float64) * scale)[faces]
    normals = np.asarray(normals, dtype=np.float64)[faces] if normals is not None and np.allclose(scale, scale[0]) else None
    uvs = None
    if has_mesh_uvs(meshes, shape):
        uvs = np.asarray(meshes[shape.index].uvs, dtype=np.float64)
        uvs = (uvs if source is None else uvs[source])[faces]
    return tri, normals, uvs


def _raster(atlas_uv, values, n):
    """Per-corner ``values`` [m, 3, k] interpolated at the centres of the n x n atlas texels (row = v) covered by the
    triangles at atlas coordinates ``atlas_uv`` [m, 3, 2]: (values [n, n, k], covered [n, n], fraction covered twice)."""
    out = np.zeros((n, n, values.shape[2]))
    hits = np.zeros((n, n), dtype=np.int32)
    for coords, corner in zip(atlas_uv, values):
        edge = coords[1:] - coords[0]
        if abs(edge[0, 0] * edge[1, 1] - edge[0, 1] * edge[1, 0]) < 1.e-14:
            continue
        lo = np.maximum(0, np.ceil(n * coords.min(0) - .5).astype(int))
        hi = np.minimum(n, np.floor(n * coords.max(0) - .5).astype(int) + 1)
        if (hi <= lo).any():
            continue
        y, x = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        w = ((np.stack([x, y], axis=-1) + .5) / n - coords[0]) @ np.linalg.inv(edge)
        inside = (w.min(-1) >= -1.e-9) & (w.sum(-1) <= 1 + 1.e-9)
        ix = y[inside], x[inside]
        out[ix] = corner[0] + w[inside] @ (corner[1:] - corner[0])
        hits[ix] += 1
    covered = hits > 0
    return out, covered, float((hits > 1).sum()) / max(int(covered.sum()), 1)


def _box_uv(tri, normal, pad):
    """Six-way box projection at one scale: the dominant normal axis and its sign pick a cell, cells are shelf-packed
    ``pad`` metres apart. Returns (atlas UVs [m, 3, 2], atlas side [m])."""
    axis = np.argmax(abs(normal), axis=1)
    cell = 2 * axis + (normal[np.arange(len(axis)), axis] > 0)
    points = np.take_along_axis(tri, ((axis[:, None] + [1, 2]) % 3)[:, None, :], axis=2)
    lo, hi = np.full((6, 2), np.inf), np.full((6, 2), -np.inf)
    np.minimum.at(lo, cell, points.min(1))
    np.maximum.at(hi, cell, points.max(1))
    sizes = np.where(np.isfinite(lo), hi - lo + 2 * pad, 0.)
    width = max(sizes[:, 0].max(), np.sqrt(1.3 * sizes.prod(1).sum()))
    offsets = np.zeros((6, 2))
    x = y = row = 0.
    for k in np.argsort(-sizes[:, 1], kind='stable'):
        if x + sizes[k, 0] > width:
            x, y, row = 0., y + row, 0.
        offsets[k] = x, y
        x, row = x + sizes[k, 0], max(row, sizes[k, 1])
    side = max(width, y + row)
    lo = np.where(np.isfinite(lo), lo, 0.)
    return (points + (offsets - lo + pad)[cell][:, None, :]) / side, side


def _atlas(tri, normals, uvs):
    """Texel atlas of a visual surface: (positions and normals [n, n, 3], covered [n, n], atlas UVs [m, 3, 2],
    texture UVs [n, n, 2] or None when the atlas is the mesh's own texture space)."""
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    face = cross / np.maximum(twice[:, None], 1.e-30)
    corner_normals = normals if normals is not None else np.repeat(face[:, None], 3, axis=1)
    values = np.concatenate([tri, corner_normals], axis=2)

    if uvs is not None and uvs.min() >= -1.e-6 and uvs.max() <= 1 + 1.e-6:
        uv_area = abs(np.linalg.det(uvs[:, 1:] - uvs[:, :1])).sum() / 2
        n = int(np.clip(np.ceil(np.sqrt(twice.sum() / 2 / max(uv_area, 1.e-12)) / UV_TEXEL), 8, UV_MAX))
        out, covered, overlap = _raster(uvs, values, n)
        if overlap <= OVERLAP_MAX:
            return out[..., :3], out[..., 3:6], covered, uvs, None
    atlas_uv, side = _box_uv(tri, face, 2 * BOX_TEXEL)
    if uvs is not None:
        values = np.concatenate([values, uvs], axis=2)
    out, covered, _ = _raster(atlas_uv, values, int(np.clip(np.ceil(side / BOX_TEXEL), 8, BOX_MAX)))
    return out[..., :3], out[..., 3:6], covered, atlas_uv, (out[..., 6:8] if uvs is not None else None)


def _stained(field):
    """Live texel indices, their KD-tree over (position, reach x normal), the reach [m] and the shape-frame bounds
    (plus reach) of the stained texels. The normal term puts texels of a facing-away face (dense texels of a thin rim)
    behind the ones that face the same way."""
    from scipy.spatial import cKDTree
    area = field.area.ravel()
    live = np.flatnonzero(area > 0)
    if not len(live):
        return live, None, 0., None
    points = field.xyz.reshape(-1, 3)
    if getattr(field, 'can_deposit', False):
        stained = (field.area > 0) & field._active_selection
    else:
        stained = (field.area > 0) & (field.initial > 0)
    dirty = points[stained.ravel()]
    if not len(dirty):
        return live, None, 0., None
    # Texel sides at the stain (next texel along a row or column on the same face); the longer side bounds the gap
    # between a surface point and the nearest texel centre, also at the uncovered margin of an atlas cell.
    sides = [0.]
    for here, there in (((np.s_[:-1], np.s_[:]), (np.s_[1:], np.s_[:])), ((np.s_[:], np.s_[:-1]), (np.s_[:], np.s_[1:]))):
        pair = stained[here] & (field.area[there] > 0) & (field.normal[here] == field.normal[there]).all(-1)
        if pair.any():
            sides.append(float(np.median(np.linalg.norm(field.xyz[there] - field.xyz[here], axis=-1)[pair])))
    reach = max(1.2 * max(sides) + .003, REACH_MIN)
    bounds = dirty.min(0) - reach, dirty.max(0) + reach
    return live, cKDTree(np.hstack([points[live], reach * field.normal.reshape(-1, 3)[live]])), reach, bounds


def _read(field, stained, points, directions):
    """(visual texel rows, stained texels [p, k], weights [p, k]) of the texels at ``points`` (stained shape frame)."""
    live, tree, reach, _ = stained
    k = min(CANDIDATES, len(live))
    _, near = tree.query(np.hstack([points, reach * directions]), k=k, distance_upper_bound=2 * reach)
    near = near.reshape(len(points), k)
    found = near < len(live)
    near = live[np.minimum(near, len(live) - 1)]
    dist = np.linalg.norm(field.xyz.reshape(-1, 3)[near] - points[:, None], axis=-1)
    ok = found & (dist <= reach) & ((field.normal.reshape(-1, 3)[near] * directions[:, None]).sum(-1) >= FACING)
    ok &= np.cumsum(ok, axis=1) <= NEIGHBOURS  # the nearest that qualify
    weight = np.where(ok, 1 / np.maximum(dist, 1.e-6), 0.)
    total = weight.sum(1)
    weight = weight / np.maximum(total, 1.e-30)[:, None]
    active = field._active_selection.astype(np.float32) if getattr(field, 'can_deposit', False) else field.initial
    rows = np.flatnonzero((total > 0) & ((active.ravel()[near] * weight).sum(1) > 0))
    return rows, near[rows], weight[rows]


def _overlaps(points, bounds):
    return bool((points.max(0) >= bounds[0]).all() and (points.min(0) <= bounds[1]).all())


def carried_stains(description, fields, drawn):
    """``({visual shape index: CarriedStain}, [labels of stained shapes that no drawn shape shows])`` for the
    ``fields`` (shape index -> SurfaceField) of shapes that are not in ``drawn`` (the RenderShapes a renderer draws):
    every drawn shape of the same body whose surface lies on the stain carries it."""
    shapes = {s.index: s for s in description.shapes}
    shown = {s.index for s in drawn}
    hidden = {index: (field, _stained(field)) for index, field in fields.items() if index not in shown}
    hidden = {index: entry for index, entry in hidden.items() if entry[1][3] is not None}
    carried, used = {}, set()
    for shape in drawn:
        if shape.index in fields or shape.type == 'PLANE' and min(shape.scale[:2]) <= 0:
            continue
        sources = [(index, field, stained, np.linalg.inv(_matrix(shapes[index].local_pose)) @ _matrix(shape.local_pose))
                   for index, (field, stained) in hidden.items() if shapes[index].body == shape.body]
        if not sources:
            continue
        tri, normals, uvs = _surface(description.meshes, shape)
        corners = tri.reshape(-1, 3)
        sources = [s for s in sources if _overlaps(corners @ s[3][:3, :3].T + s[3][:3, 3], s[2][3])]
        if not sources:
            continue
        xyz, normal, covered, atlas_uv, texture_uv = _atlas(tri, normals, uvs)
        texels = np.flatnonzero(covered)
        points = xyz.reshape(-1, 3)[texels]
        directions = normal.reshape(-1, 3)[texels]
        directions = directions / np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1.e-30)
        reads = []
        for index, field, stained, m in sources:
            rows, near, weight = _read(field, stained, points @ m[:3, :3].T + m[:3, 3], directions @ m[:3, :3].T)
            if len(rows):
                reads.append((field, texels[rows], near, weight))
                used.add(index)
        if reads:
            geometry = (corners, np.arange(len(corners)).reshape(-1, 3),
                        normals.reshape(-1, 3) if normals is not None else None, atlas_uv.reshape(-1, 2))
            carried[shape.index] = CarriedStain(reads, xyz, covered, geometry, texture_uv)
    lost = sorted(shapes[index].label for index in fields if index not in shown and index not in used)
    return carried, lost


def drawn_stains(description, fields, drawn):
    """``({drawn shape index: field}, [labels of stained shapes that no drawn shape shows])``: the drawn stained
    shapes' own fields, plus the stains of hidden shapes as the drawn shapes of their body carry them."""
    shown = {s.index for s in drawn}
    own = {index: field for index, field in fields.items() if index in shown}
    if len(own) == len(fields):
        return own, []
    # Placing carried stains takes ~0.3 s; each RenderScene keeps its last placement for the renderers made from it.
    key = (tuple(fields.items()), tuple(sorted(shown)))
    try:
        cached = _DRAWN.get(description)
    except TypeError:  # not weakly referenceable (test stand-ins): no cache
        carried, lost = carried_stains(description, fields, drawn)
        return {**own, **carried}, lost
    if cached is None or cached[0] != key:
        carried, lost = carried_stains(description, fields, drawn)
        cached = _DRAWN[description] = key, {**own, **carried}, lost
    return dict(cached[1]), list(cached[2])


_DRAWN = weakref.WeakKeyDictionary()


def _gutter_fill(field):
    """Index of each texel's nearest live texel. Empty texels around a chart copy their neighbour's dirt, so texture
    filtering at a chart edge does not read clean gutter (a staircase at the atlas texel pitch)."""
    from scipy.ndimage import distance_transform_edt
    return tuple(distance_transform_edt(field.area <= 0, return_distances=False, return_indices=True))


def _texture_rgb(source, meshes, shape):
    from PIL import Image
    if source['path'].startswith('embedded:'):  # scene.mesh_material without a PNG cache: the mesh's own image
        from ars.world.render.scene import _uint8_image
        image = Image.fromarray(_uint8_image(meshes[shape.index].texture))
    else:
        image = Image.open(source['path'])
    return np.asarray(image.convert('RGB'), dtype=float) / 255


def stain_albedo(field, material, meshes, shape):
    """Linear base colour [n, n, 3] at the atlas texels of a stained surface: ``material``'s base colour times its
    base colour texture, sampled through a planar projection, the shape's texture UVs (``CarriedStain.texture_uv``)
    or the atlas UVs as mesh UVs."""
    from ars.base.contracts.render.appearance import uv_transform
    from ars.world.render.scene import planar_uv
    albedo = np.broadcast_to(material['base_color'], (*field.mask.shape, 3))
    source = material.get('base_color_texture')
    if source:
        image = _texture_rgb(source, meshes, shape)
        h, w = image.shape[:2]
        y, x = np.indices(field.mask.shape)
        uv = np.stack([(x+.5)/len(x), (y+.5)/len(y)], axis=-1)
        if source['projection'].startswith('planar_'):
            uv = planar_uv(field.xyz.reshape(-1,3),source['projection'],source['size'],source['offset']).reshape(uv.shape)
        elif getattr(field, 'texture_uv', None) is not None:  # atlas is not the mesh's texture space
            uv = field.texture_uv
        if 'transform' in source:
            matrix = np.asarray(uv_transform(source['transform']))
            uv = uv @ matrix[:,:2].T + matrix[:,2]
        albedo = albedo * image[((1-uv[...,1])*h).astype(int)%h, (uv[...,0]*w).astype(int)%w]**2.2
    return albedo


class StainTexture:
    """The base colour texture of a stained surface, baked again for each new mask revision (recorded or live):
    ``image`` is uint8 sRGB [n, n, 3] with rows top-down (atlas v up). Only texels whose mask changed are blended
    again; an unchanged mask changes nothing. Empty gutter texels take their nearest live texel's mask
    (``_gutter_fill``)."""

    def __init__(self, field, albedo, finish=(.5, 0.)):
        self.field, self.revision, self.mask, self.image = field, None, None, None
        self.color_baked = None
        # polish: (roughness, metallic) factors of the material outside the marked area; ``orm`` is baked with the image
        self.polish, self.finish, self.orm = field.spec.get('polish'), tuple(float(v) for v in finish), None
        self.fill = _gutter_fill(field)
        self.albedo = np.ascontiguousarray(np.broadcast_to(albedo, (*field.mask.shape, 3))[::-1], dtype=np.float64)
        self.color = np.asarray(field.spec.get('color', [.16, .06, .02]), dtype=np.float64)

    @property
    def stale(self):
        return self.field.revision != self.revision

    def bake(self):
        """Blend the field's current mask into ``image``; True when the image changed."""
        self.revision = self.field.revision
        # gutter texels copy their nearest live texel; image rows run top-down
        mask = np.asarray(self.field.mask, dtype=np.float64)[self.fill][::-1]
        if self.polish is not None:
            return self._bake_polish(mask)
        color_map = getattr(self.field, 'color_map', None)
        color = np.asarray(color_map, dtype=np.float64)[self.fill][::-1] if color_map is not None else None
        if self.mask is None:
            self.image = self._srgb(self.albedo, mask, color)
        else:
            changed = mask != self.mask
            if color is not None:
                changed = changed | (self.color_baked is None) | (color != self.color_baked).any(-1)
            if not changed.any():
                return False
            self.image[changed] = self._srgb(self.albedo[changed], mask[changed],
                                             color[changed] if color is not None else None)
        self.mask = mask
        self.color_baked = color
        return True

    def render_rgb(self):
        if self.stale:
            self.bake()
        return self.image

    def _bake_polish(self, mask):
        """Colour stays the albedo; ``orm`` takes each marked texel's finish (unchanged texels keep theirs)."""
        if self.mask is not None and not (mask != self.mask).any():
            return False
        if self.image is None:
            self.image = self._srgb(self.albedo, np.zeros(mask.shape))
            self.marked = self.field.marked[self.fill][::-1]
        roughness, metallic = self.field.finish(mask)  # elementwise: the filled, top-down mask gives the image rows
        orm = np.ones((*mask.shape, 3))
        orm[..., 1] = np.where(self.marked, roughness, self.finish[0])
        orm[..., 2] = np.where(self.marked, metallic, self.finish[1])
        self.orm, self.mask = np.uint8(np.rint(255 * np.clip(orm, 0, 1))), mask
        return True

    def _srgb(self, albedo, amount, color=None):
        stain = self.color if color is None else color
        rgb = albedo*(1-amount[..., None]) + stain*amount[..., None]
        return np.uint8(255*np.clip(rgb, 0, 1)**(1/2.2))
