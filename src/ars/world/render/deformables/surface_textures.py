"""Surface pictures a physics effect redraws as the scene runs (``Effect.render()['surface_textures']``: key displays,
writing), for every renderer and without naming effects. A provider gives ``revision``, ``uv_bounds`` (rest metres),
``render_rgb(base_albedo)`` (sRGB uint8, row 0 = v max) and, for a rigid shape, ``projection`` (planar, shape frame)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def collect_surface_textures(execution) -> dict:
    """Gather ``{surface_name: SurfaceTextureProvider}`` from every active effect that publishes dynamic textures."""
    out = {}
    for eff in getattr(execution, 'effects', ()):
        rendered = eff.render()
        if isinstance(rendered, dict) and rendered.get('surface_textures'):
            out.update(rendered['surface_textures'])
    return out


def texture_uv_spec(provider) -> dict:
    """Planar UV spec mapping ``provider.uv_bounds`` rest metres cleanly onto [0, 1] x [0, 1]; the provider's
    ``projection`` (planar_xy, planar_xz or planar_yz of the shape frame) when it names one, planar_xy otherwise."""
    (u0, v0), (u1, v1) = provider.uv_bounds
    du = max(float(u1) - float(u0), 1e-6)
    dv = max(float(v1) - float(v0), 1e-6)
    return {'projection': getattr(provider, 'projection', None) or 'planar_xy', 'size': [du, dv],
            'offset': [-float(u0) / du, -float(v0) / dv]}


def load_base_albedo(rule: dict | None, size: int) -> np.ndarray | None:
    """Load optional static appearance texture as linear [H, W, 3] float32 base albedo for dynamic compositing."""
    if not rule:
        return None
    tex = rule.get('base_color_texture')
    if not tex or not tex.get('path') or str(tex['path']).startswith('embedded:'):
        return None
    path = Path(tex['path'])
    if not path.is_file():
        return None
    from PIL import Image
    img = Image.open(path).convert('RGB')
    if img.size != (size, size):
        img = img.resize((size, size))
    arr = (np.asarray(img, dtype=np.float32) / 255.0) ** 2.2
    bc = rule.get('base_color')
    if bc is not None:
        arr *= np.asarray(bc, dtype=np.float32).reshape(1, 1, 3)
    return arr

def base_albedo(provider, rule):
    """The static texture of appearance ``rule`` under ``provider``'s picture, at the picture's resolution."""
    return load_base_albedo(rule, getattr(getattr(provider, 'canvas', None), 'n', 256))


class SurfaceTexture:
    """The live image of one provider (rows top-down), drawn again for each new revision (as ``stains.StainTexture``)."""

    def __init__(self, provider, base_albedo=None):
        self.provider, self.base_albedo, self.revision, self.image = provider, base_albedo, None, None

    @property
    def stale(self):
        return self.provider.revision != self.revision

    def bake(self):
        self.revision, self.image = self.provider.revision, self.provider.render_rgb(self.base_albedo)
        return True
