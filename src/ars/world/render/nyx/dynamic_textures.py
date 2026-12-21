"""Dynamic surface textures (``render.deformables.surface_textures``) in Nyx."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ars.world.render.deformables.surface_textures import base_albedo, texture_uv_spec


def _image(provider, base_albedo):
    """The PNG pixels of a provider image (row 0 = v max): atlas (mesh UV) textures are stored bottom row first; a
    planar projection maps image row 0 to the top of the face, so its image is stored as is."""
    image = provider.render_rgb(base_albedo)
    return image if getattr(provider, 'projection', None) else image[::-1]


def shape_texture(label: str, slot: int, dyn_tex: dict, material: dict, folder: Path, layout: list) -> dict:
    """The material of rigid shape ``label`` with its dynamic texture, for a provider that names a planar
    ``projection`` (its image in the shape frame); other shapes keep ``material``. The first image is written once
    so the projection's texture coordinates exist; Nyx dynamic textures (``DynamicAlbedo``, added to ``layout``) then
    follow the provider's revision; ``emission`` > 0 also makes the image glow (a dynamic emission texture)."""
    provider = dyn_tex.get(label)
    if provider is None or not getattr(provider, 'projection', None):
        return material
    from PIL import Image
    path = folder / f'dyn-shape-{slot}.png'
    Image.fromarray(_image(provider, None)).save(path, compress_level=1)
    layout.append(DynamicAlbedo(slot, provider, lambda: _image(provider, None)))
    texture = dict(path=str(path), **texture_uv_spec(provider))
    out = {k: v for k, v in material.items() if not k.endswith('_texture')}
    out.update(base_color=(1.0, 1.0, 1.0), metallic=0.0, roughness=0.45, base_color_texture=texture)
    if getattr(provider, 'emission', 0.0) > 0.0:
        layout.append(DynamicAlbedo(slot, provider, lambda: _image(provider, None), kind='Emission'))
        out.update(emission_color=(1.0, 1.0, 1.0), emission_strength=float(provider.emission),
                   emission_texture=dict(texture))
    return out


class DynamicAlbedo:
    """One instance's sRGB texels and their Nyx staging buffer (``kind``: the Nyx dynamic texture type, Albedo or
    Emission)."""

    def __init__(self, slot, source, render_rgb, kind='Albedo'):
        self.slot = slot
        self.kind = kind
        self.source = source
        self.render_rgb = render_rgb
        self.revision = source.revision
        self.pixels = render_rgb().copy()
        self.rgba = None
        self.upload_version = 0

    def describe(self, npr, scene_desc, index):
        texture = npr.DynamicTextureDesc()
        texture.target = scene_desc.get_reference(self.slot)
        texture.type = getattr(npr.EDynamicTextureType, self.kind)
        texture.height, texture.width = self.pixels.shape[:2]
        scene_desc.set_dynamic_texture(index, texture)

    def bind(self, imported):
        import torch
        self.rgba = imported.tensor((*self.pixels.shape[:2], 4), torch.uint8)
        self.rgba[..., 3] = 255
        self._upload()

    def _upload(self):
        import torch
        self.rgba[..., :3].copy_(torch.from_numpy(self.pixels))
        self.upload_version += 1

    def refresh(self):
        revision = self.source.revision
        if revision != self.revision:
            pixels = self.render_rgb()
            if not np.array_equal(self.pixels, pixels):
                self.pixels = pixels.copy()
                self._upload()
            self.revision = revision


def bind_and_strip(name, slot, dyn_tex, rule, layout, base_mat):
    if name not in dyn_tex:
        return base_mat, rule
    provider = dyn_tex[name]
    base = base_albedo(provider, rule)
    if base is not None and hasattr(provider, 'with_base_albedo'):
        provider = provider.with_base_albedo(base)
        base = None
    layout.append(DynamicAlbedo(slot, provider, lambda: provider.render_rgb(base)[::-1]))
    return (dict(base_color=(1., 1., 1.), metallic=0., roughness=0.86),
            {k: v for k, v in rule.items() if k not in ('base_color', 'base_color_texture')})
