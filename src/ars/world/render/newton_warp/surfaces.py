"""Dynamic surfaces newton_warp's own triangle mesh lacks: those a physics effect owns outside the Newton state (cloth,
soft bodies, films, cords, peel strips), particle cables and articulated skins, as ``render.deformables.Surfaces`` lays
them out for every renderer."""
import copy
from dataclasses import replace

import numpy as np
import warp as wp

from ars.world.render.deformables import DEFAULT_COLOR, Surfaces, copy_particle_positions
from ars.world.render.deformables.surface_textures import SurfaceTexture, base_albedo, texture_uv_spec


def display_color(rgb):
    """Linear RGB as the sRGB colour the camera reads."""
    rgb = np.clip(np.asarray(rgb, float), 0., 1.)
    return np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)


def extra_surfaces(model, description, profile, textures=()):
    """The surfaces of ``description`` ``model``'s own triangles and splats do not draw (rod capsules are shapes), or
    None. Clear ones (``transmission`` >= 0.5) are left out: the camera has no transparency, so they would hide what is
    behind them. ``textures`` ({name: provider}, ``render.deformables.surface_textures``) are the live pictures on them."""
    from ars.base.contracts.render.appearance import effective_material, material_for
    strands = tuple(s for s in description.strands if s[1] != 'body')
    surfaces = Surfaces(replace(description, particle_splats=(), particle_surfaces=(), strands=strands), model.device,
                        texture_of=lambda name, color: texture_uv_spec(textures[name]) if name in textures else None,
                        appearance=profile)
    rows, faces, colors, pictures = [], [], [], []
    first = model.particle_count
    for (name, count, triangles, _, color), offset in zip(surfaces.rows, surfaces.offsets() + first):
        declared = surfaces.materials.get(name)
        material = effective_material(material_for(profile, name), color or DEFAULT_COLOR, declared)
        if material['transmission'] >= .5:
            continue
        rows.append((name, int(offset), int(offset) + count, color, declared))
        faces.append(np.asarray(triangles, np.int32).reshape(-1, 3) + int(offset))
        if name in textures:  # the picture holds the colour
            pictures.append((SurfaceTexture(textures[name], base_albedo(textures[name], material_for(profile, name))),
                             len(rows) - 1))
            material = dict(material, base_color=(1., 1., 1.))
        colors.append(np.tile(display_color(material['base_color'][:3]), (len(faces[-1]), 1)))
    return ExtraSurfaces(model, surfaces, rows, faces, np.concatenate(colors), pictures) if rows else None


class ExtraSurfaces:
    """``surfaces`` appended to the camera's copy of the model as further particles and triangles; ``rows`` are the drawn
    ones, (name, first particle, end, linear RGB or None, declared material) in that numbering, ``pictures`` the live
    ones among them, (SurfaceTexture, row)."""

    def __init__(self, model, surfaces, rows, faces, colors, pictures):
        self.model, self.surfaces, self.rows, self.colors, self.pictures = model, surfaces, rows, colors, pictures
        self.faces, self.face_offsets = np.concatenate(faces), np.cumsum([0] + [len(f) for f in faces])
        self.first = model.particle_count
        self.positions = wp.zeros(self.first + surfaces.vertex_count, dtype=wp.vec3, device=model.device)

    def extend(self, view):
        """Add the surfaces to ``view``, the camera's shallow copy of the model. The model's own triangles stay white;
        the added particles are inactive (only their triangles are drawn)."""
        count, device = self.surfaces.vertex_count, self.model.device
        own = view.tri_indices.numpy().reshape(-1, 3) if view.tri_count else np.zeros((0, 3), np.int32)

        def extended(array, fill, dtype):
            old = array.numpy() if self.first else np.zeros(0)
            return wp.array(np.concatenate([old, np.full(count, fill)]), dtype=dtype, device=device)
        view.particle_radius = extended(view.particle_radius, 0., float)
        view.particle_flags = extended(view.particle_flags, 0, wp.int32)
        view.particle_world = extended(view.particle_world, -1, wp.int32)
        view.particle_q, view.particle_count = self.positions, len(self.positions)
        view.tri_indices = wp.array(np.concatenate([own, self.faces]), dtype=wp.int32, device=device)
        view.tri_count = len(own) + len(self.faces)
        view.tri_color = wp.array(np.concatenate([np.ones_like(own, float), self.colors]), dtype=wp.vec3, device=device)

    def texture_map(self, slots):
        """(UV per particle, texture id per triangle) of the extended model with ``slots``, one texture id per picture."""
        uvs = np.zeros((len(self.positions), 2), np.float32)
        uvs[self.first:] = np.concatenate([uv for *_, uv, _ in self.surfaces.rows])
        ids = np.full(len(self.faces), -1, np.int32)
        for (_, row), slot in zip(self.pictures, slots):
            ids[self.face_offsets[row]:self.face_offsets[row + 1]] = slot
        own = self.model.tri_count
        return uvs, np.concatenate([np.full(own, -1, np.int32), ids])

    def write(self, state, effects):
        """Refresh the positions from ``state`` and the surface effects' vertex blocks (``Effect.render()`` each)."""
        if self.first:
            copy_particle_positions(state, self.positions[:self.first])
        self.surfaces.write(self.model, state, self.positions[self.first:], dict(enumerate(effects)))

    def seen(self, state):
        """``state`` as the camera reads it: with the positions of the last ``write``."""
        seen = copy.copy(state)
        seen.particle_q = self.positions
        return seen
