"""Shape-local contamination in a UV atlas. Distances and areas are in SI units.

A polish surface (``polish`` in its spec, base.contracts.scene.surfaces) uses the same mask as its unpolished amount:
a texel's finish is the dull one at mask 1 and the polished one at mask 0 (linear in between), on the marked texels
(initial mask > 0) only."""
from dataclasses import dataclass
from functools import cached_property
import base64
import io

import numpy as np


@dataclass(frozen=True)
class Stroke:
    point: np.ndarray
    slip: np.ndarray
    normal: np.ndarray
    load: float


ATLAS_TEXEL_MAX = .005


from ars.world.physics.effects.common.atlas import TexelAtlas, uv_grid_atlas


def _charts(vertices, faces, group):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    welded = np.unique(np.round(vertices / 1e-7).astype(np.int64), axis=0, return_inverse=True)[1]
    edges = {}
    left, right = [], []
    for i, (a, b, c) in enumerate(welded.ravel()[faces]):
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            owners = edges.setdefault((min(u, v), max(u, v)), [])
            left.extend(owners)
            right.extend([i] * len(owners))
            owners.append(i)
    i, j = np.asarray(left, dtype=int), np.asarray(right, dtype=int)
    same = group[i] == group[j]
    graph = coo_matrix((np.ones(same.sum()), (i[same], j[same])), shape=(len(group), len(group)))
    count, chart = connected_components(graph, directed=False)
    chart = chart.astype(np.int64)
    pairs = np.r_[np.arange(count, dtype=np.int64) * (count + 1),
                  chart[i] * count + chart[j], chart[j] * count + chart[i]]
    return chart, np.unique(pairs)


def _chart_uv(tri, axis, chart, pad):
    axes = (axis[:, None] + [1, 2]) % 3
    points = np.take_along_axis(tri, axes[:, None, :], axis=2)
    count = int(chart.max()) + 1
    lo = np.full((count, 2), np.inf)
    hi = np.full((count, 2), -np.inf)
    np.minimum.at(lo, chart, points.min(1))
    np.maximum.at(hi, chart, points.max(1))
    sizes = hi - lo + 2 * pad
    width = max(sizes[:, 0].max(), np.sqrt(1.3 * sizes.prod(1).sum()))
    offsets = np.empty_like(lo)
    x = y = row_height = 0.
    for k in np.argsort(-sizes[:, 1], kind='stable'):
        w, h = sizes[k]
        if x + w > width:
            x, y, row_height = 0., y + row_height, 0.
        offsets[k] = x, y
        x += w
        row_height = max(row_height, h)
    return (points + (offsets - lo + pad)[chart, None]) / max(width, y + row_height)


def texel_atlas(vertices, faces, uv=None, texel=.01):
    vertices = np.asarray(vertices, dtype=float)
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(twice_area[:, None], 1.e-30)
    axis = np.argmax(abs(normals), axis=1)
    chart, pairs = _charts(vertices, faces, 2 * axis + (normals[np.arange(len(axis)), axis] > 0))
    uv = _chart_uv(tri, axis, chart, texel) if uv is None else np.asarray(uv)[faces]
    uv_area = abs(np.linalg.det(uv[:, 1:] - uv[:, :1])) / 2
    n = int(np.clip(np.ceil(np.sqrt(twice_area.sum() / (2 * max(uv_area.sum(), 1.e-8))) / texel), 6, 512))
    area = np.zeros((n, n))
    xyz = np.zeros((n, n, 3))
    normal = np.zeros_like(xyz)
    face = np.full((n, n), -1, dtype=int)
    for i, (t, coords, norm, a, ua) in enumerate(zip(tri, uv, normals, twice_area, uv_area)):
        if ua < 1.e-12 or a == 0:
            continue
        lo = np.maximum(0, np.ceil(n * coords.min(0) - .5).astype(int))
        hi = np.minimum(n, np.floor(n * coords.max(0) - .5).astype(int) + 1)
        y, x = np.mgrid[lo[1]:max(lo[1], hi[1]), lo[0]:max(lo[0], hi[0])]
        xy = (np.stack([x, y], axis=-1) + .5) / n
        w = (xy - coords[0]) @ np.linalg.inv(coords[1:] - coords[0])
        inside = (w.min(-1) >= -1.e-9) & (w.sum(-1) <= 1 + 1.e-9)
        ix = y[inside], x[inside]
        xyz[ix] = t[0] + w[inside] @ (t[1:] - t[0])
        face[ix] = i
        normal[ix] = norm
        area[ix] = a / (2 * ua * n*n)
    return TexelAtlas(n, xyz, normal, area, face, tri.reshape(-1, 3), uv.reshape(-1, 2), chart, pairs)


class SurfaceField:
    def __init__(self, spec, vertices, faces, uv=None, device='cpu'):
        self.spec = spec
        from ars.world.physics.effects.common.wiping.stain_shapes import rasterize, texel_size
        mask = spec.get("mask", 1.)
        texel = texel_size(mask) if isinstance(mask, dict) else .01
        self.atlas = atlas = texel_atlas(vertices, faces, uv, min(texel, ATLAS_TEXEL_MAX))
        n = atlas.n
        self.xyz, self.normal, self.area = atlas.xyz, atlas.normal, atlas.area
        self.geometry = atlas.corners, np.arange(len(atlas.corners)).reshape(-1, 3), None, atlas.uv
        if isinstance(mask, dict):
            initial = rasterize(mask, atlas)
        else:
            initial = np.asarray(mask, dtype=np.float32)
        if initial.ndim == 2:
            row, col = np.indices((n, n))
            initial = initial[row * initial.shape[0] // n, col * initial.shape[1] // n]
        self.regions = {name: self.selection(bounds) for name, bounds in spec.get("regions", {}).items()}
        self._active_selection = self.selection(spec.get("region"))
        self.can_deposit = any(rule.get("mode") == "deposit" for rule in spec.get("liquids", ()))
        self.can_consume = any(
            rule.get("mode") == "deposit" and rule.get("consume", True) for rule in spec.get("liquids", ())
        )
        self.initial = np.asarray(initial * self._active_selection, dtype=np.float32)
        import warp as wp
        from ars.world.physics.effects.common.wiping.wipe_kernels import Atlas

        self.device = device
        indices = np.flatnonzero(self._active_selection if self.can_deposit else self.initial).astype(np.int32)
        wp.init()
        self.grid = wp.HashGrid(32, 32, 32, device=device)
        self.wipe_atlas = atlas = Atlas()
        atlas.grid = self.grid.id
        atlas.indices = wp.array(indices, dtype=int, device=device)
        atlas.points = wp.array(self.xyz.reshape(-1, 3)[indices], dtype=wp.vec3, device=device)
        atlas.normals = wp.array(self.normal.reshape(-1, 3)[indices], dtype=wp.vec3, device=device)
        atlas.mask = wp.array(self.initial.ravel(), dtype=float, device=device)
        atlas.revision = wp.zeros(1, dtype=int, device=device)
        self.grid.build(atlas.points, .02)
        if self.can_deposit:
            self._color_default = np.asarray(spec.get("color", [.16, .06, .02]), dtype=np.float32)
            base = np.broadcast_to(self._color_default, (n * n, 3)).copy()
            self.color_array = wp.array(base, dtype=wp.vec3, device=device)
        else:
            self._color_default = None
            self.color_array = None
        if self.can_consume:
            self.texel_area = wp.array(self.area.ravel().astype(np.float32), dtype=float, device=device)
            self.absorbed_vol = wp.zeros(n * n, dtype=float, device=device)
        else:
            self.texel_area = None
            self.absorbed_vol = None

    @property
    def has_color_map(self):
        return self.color_array is not None

    @property
    def color_map(self):
        if self.color_array is None:
            return None
        return self.color_array.numpy().reshape((*self.initial.shape, 3))

    @property
    def mask(self):
        return self.wipe_atlas.mask.numpy().reshape(self.initial.shape)

    @property
    def revision(self):
        return int(self.wipe_atlas.revision.numpy()[0])

    def reset_color(self):
        if self.color_array is not None:
            base = np.broadcast_to(self._color_default, (self.initial.size, 3)).copy()
            self.color_array.assign(base)
        if self.absorbed_vol is not None:
            self.absorbed_vol.zero_()

    def restore(self, mask, color=None, absorbed_vol=None):
        self.wipe_atlas.mask.assign(mask.ravel())
        if color is not None and self.color_array is not None:
            self.color_array.assign(np.asarray(color, dtype=np.float32).reshape(-1, 3))
        if absorbed_vol is not None and self.absorbed_vol is not None:
            self.absorbed_vol.assign(np.asarray(absorbed_vol, dtype=np.float32).ravel())
        self.wipe_atlas.revision.assign([self.revision + 1])

    def selection(self, bounds):
        selected = self.area > 0
        if bounds is not None:
            selected &= ((self.xyz >= bounds[0]) & (self.xyz <= bounds[1])).all(-1)
        return selected

    def wipe(self, stroke, tool):
        import warp as wp
        from ars.world.physics.effects.common.wiping.wipe_kernels import single_stroke
        wp.launch(single_stroke, 1, inputs=[self.wipe_atlas, wp.vec3(stroke.point), wp.vec3(stroke.slip),
                  wp.vec3(stroke.normal), float(stroke.load), tool_vector(tool)], device=self.device)

    @property
    def marked(self):
        """Texels a tool can change (the stain or the polishable area)."""
        return (self.area > 0) & (self.initial > 0)

    def finish(self, mask=None):
        """(roughness, metallic) [n, n] of a polish surface at ``mask`` (current when None); marked texels only."""
        polish = self.spec["polish"]
        polished = 1 - np.clip(self.mask if mask is None else mask, 0, 1)
        lerp = lambda pair: pair[0] + (pair[1] - pair[0]) * polished
        return lerp(polish["roughness"]), lerp(polish.get("metallic", (0., 0.)))

    def gloss_at_least(self, region=None, *, mask=None, steps=100):
        """[steps + 1] fractions of the marked area (of ``region``) whose gloss (1 - roughness) is >= k / steps."""
        weights = self.area * self.marked * (1 if region is None else self.regions[region])
        total = weights.sum()
        if not total:
            return [0.] * (steps + 1)
        gloss = (1 - self.finish(mask)[0]).ravel()
        order = np.argsort(gloss)
        above = np.cumsum(weights.ravel()[order][::-1])[::-1]  # weight with gloss >= the sorted value
        at = np.searchsorted(gloss[order], np.arange(steps + 1) / steps - 1.e-9)
        return [min(1., float(above[i] / total)) if i < len(above) else 0. for i in at]

    def friction_line(self, base):
        """(a, b): a polish surface's shape slides with friction a + b p at mean polish p (1 - remaining): between the
        declared [dull, polished] pair, or ``base`` (the dull shape's coefficient) scaled by the builder's roughness
        gain, which is linear in roughness."""
        from ars.world.physics.core.builders.surface_materials import roughness_gain
        polish = self.spec["polish"]
        if "friction" in polish:
            lo, hi = polish["friction"]
            return float(lo), float(hi - lo)
        dull, shiny = polish["roughness"]
        return base, base * (roughness_gain(shiny) - roughness_gain(dull)) / roughness_gain(dull)

    def remaining(self, region=None, *, mask=None):
        weights = self.area if region is None else self.area * self.regions[region]
        current = self.mask if mask is None else mask
        total = (weights * self.initial).sum()
        if total:
            return float((weights * current).sum() / total)
        if self.can_deposit:
            denom = (weights * self._active_selection).sum()
            return float((weights * current).sum() / denom) if denom else 0.
        return 0.

    def stained_area(self, region=None, *, mask=None):
        weights = self.area if region is None else self.area * self.regions[region]
        return float((weights * (self.mask if mask is None else mask)).sum())

    def thumbnail(self):
        from PIL import Image
        image = Image.fromarray(np.uint8(np.flipud(self.mask) * 255))
        image.thumbnail((48, 48))
        output = io.BytesIO()
        image.save(output, "PNG")
        return base64.b64encode(output.getvalue()).decode("ascii")


def tool_vector(tool):
    import warp as wp
    return wp.vec4(tool["min_load"], tool["reference_load"], tool["rate"], tool["radius"])

