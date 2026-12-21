# SPDX-License-Identifier: Apache-2.0
"""Synchronized RGB-D Newton adapter; no scene discovery or physics ownership."""
from __future__ import annotations
from types import SimpleNamespace
import weakref
import numpy as np
from ars.world.render.cameras import xform_from_matrix
from ars.world.render.poses import optical_to_back
from ars.world.render.scene import display_mesh
from ars.world.render.deformables.surface_textures import SurfaceTexture, texture_uv_spec

_RENDER_MESHES = weakref.WeakKeyDictionary()  # source newton.Mesh -> {display geometry?: render copy or None}


def _render_mesh(model, index, display):
    """Render copy of shape ``index``'s ``newton.Mesh`` for the tiled camera, or None when Newton can take it as
    loaded: ``(mesh, geometry)``. ``display`` uses ``display_mesh`` triangles (crease-split vertices with their
    normals, UVs following ``source``); ``geometry`` says the copy's vertex indexing differs, so the camera must
    ray-trace the copy's own Warp mesh (same triangles, same face order). Cached per source mesh; physics keeps
    ``model.shape_source``."""
    import newton
    sources = model.shape_source
    mesh = sources[index]
    copies = _RENDER_MESHES.setdefault(mesh, {})
    if display not in copies:
        vertices, indices, normals, source = (display_mesh(sources, SimpleNamespace(index=index)) if display
                                              else (mesh.vertices, mesh.indices, mesh.normals, None))
        uvs = mesh.uvs
        if source is not None:
            uvs = uvs[source] if uvs is not None and len(uvs) == len(mesh.vertices) else None
        if source is None:
            copies[display] = None
        else:
            copy = newton.Mesh(vertices, indices, normals=normals, uvs=uvs, texture=mesh.texture, compute_inertia=False,
                               texture_transform=mesh.texture_transform, is_solid=mesh.is_solid)
            copies[display] = (copy, source is not None)
    return copies[display]


def _stains(description, fields):
    """``{drawn shape index: StainTexture}`` of the stain ``fields`` (``world.render.stains``) over the colour and
    texture newton_warp draws; stains it cannot draw are reported once on stderr."""
    import sys
    from ars.base.contracts.render.appearance import effective_material
    from ars.base.contracts.render.scene import srgb_to_linear
    from ars.world.render.scene import mesh_material
    from ars.world.render.stains import StainTexture, drawn_stains, stain_albedo
    shapes = {s.index: s for s in description.shapes}
    drawn, lost = drawn_stains(description, fields, description.visual_shapes())
    out = {}
    for index, field in drawn.items():
        shape = shapes[index]
        if shape.type == 'PLANE' and min(shape.scale[:2]) <= 0:  # its atlas mesh would replace the unbounded plane
            lost.append(shape.label)
            continue
        # the colour newton_warp draws: it reads every shape colour as sRGB
        material = effective_material(None, srgb_to_linear(shape.color[:3]), mesh_material(description.meshes, shape))
        out[index] = StainTexture(field, stain_albedo(field, material, description.meshes, shape))
    for label in lost:
        sys.stderr.write(f'ARS render newton_warp: contamination: stain on {label} not drawn\n')
    return out


def pinhole_rays(sensor, width, height, calibration, device):
    """Camera-space rays of an OpenCV pinhole (fx, fy, cx, cy in pixels) for ``sensor`` (Newton right/up/back axes)."""
    fx, fy, cx, cy = calibration
    return sensor.compute_camera_rays_pinhole(width, height, device=device,
        focal_length=1., horizontal_aperture=width/fx, vertical_aperture=height/fy,
        horizontal_aperture_offset=(width*.5-.5-cx)/fx,
        vertical_aperture_offset=(cy+.5-height*.5)/fy)


def _picture_geometry(description, shape, provider):
    """``shape``'s surface (vertices, faces, normals or None, uvs of ``provider``'s projection) in the shape frame."""
    from ars.world.render.scene import planar_uv, tessellate
    if shape.type in ('MESH', 'CONVEX_MESH'):
        vertices, faces, normals, _ = display_mesh(description.meshes, shape)
        vertices = vertices * np.asarray(shape.scale)
    else:
        vertices, faces = tessellate(shape.type, shape.scale, source=description.meshes.get(shape.index))
        normals = None
    spec = texture_uv_spec(provider)
    return vertices, faces, normals, planar_uv(vertices, spec['projection'], spec['size'], spec['offset'])


def _render_model(model, description=None, geometry=()):
    """``model`` as the camera reads it: a shallow copy of the live ``newton.Model`` (arrays shared, nothing copied)
    with render copies in ``shape_source`` (and their Warp meshes in ``shape_source_ptr``) for visible MESH shapes
    (``display_mesh``); every visibility follows RenderScene when supplied;
    shapes with a live texture (``geometry``: shape index -> (vertices, faces, normals, uvs)) are white meshes, textured by
    ``NewtonTiledRenderer``. The copy is a real ``Model``, so the Model methods SensorCamera and the BVH build/refit
    call on it (``_mark_inactive_bvh_shapes`` fills the leaf mask the render kernel reads) act on the copy. Without
    ``description`` it shares the live model's shape BVH; with it the copy builds its own."""
    import copy
    import newton
    import warp as wp
    view, device = copy.copy(model), model.device
    sources, own = list(model.shape_source), {}  # own: render copies the camera traces as their own Warp mesh
    flags = model.shape_flags.numpy()
    kinds = model.shape_type.numpy().copy()
    mesh_kind, visible = int(newton.GeoType.MESH), int(newton.ShapeFlags.VISIBLE)
    if description is not None:
        flags = flags.copy()
        flags &= ~visible
        for shape in description.shapes:
            if shape.visual:
                flags[shape.index] |= visible
        view.shape_flags = wp.array(flags, dtype=wp.int32, device=device)
    for index, mesh in enumerate(sources):
        if not isinstance(mesh, newton.Mesh):
            continue
        render_copy = _render_mesh(model, index, bool(kinds[index] == mesh_kind and flags[index] & visible))
        if render_copy is not None:
            sources[index] = render_copy[0]
            if render_copy[1]:
                own[index] = render_copy[0]
    if description is not None:
        from ars.world.render.scene import mesh_material, mjcf_mesh, mjcf_mesh_uv
        scales, colors = model.shape_scale.numpy().copy(), model.shape_color.numpy().copy()
        for shape in description.shapes:
            material = mesh_material(description.meshes, shape)
            if shape.material is None or shape.material.get('path') is None or 'base_color_texture' not in material:
                continue
            if shape.type in ('MESH', 'CONVEX_MESH'):
                vertices, indices, normals, remap = display_mesh(description.meshes, shape)
                vertices = vertices * np.asarray(shape.scale)
                uvs = description.meshes[shape.index].uvs
                if uvs is not None and remap is not None:
                    uvs = uvs[remap]
                uvs = mjcf_mesh_uv(uvs, shape)
            else:
                vertices, indices, normals, uvs = mjcf_mesh(description.meshes, shape)
            sources[shape.index] = own[shape.index] = newton.Mesh(
                vertices, indices.reshape(-1), normals=normals, uvs=uvs,
                texture=material['base_color_texture']['path'], compute_inertia=False)
            kinds[shape.index] = mesh_kind
            scales[shape.index] = (1., 1., 1.)
            colors[shape.index] = material['base_color']
        for index in geometry:  # the live texture carries the colour (stains: base colour x mask, world.render.stains)
            vertices, faces, normals, uvs = geometry[index]
            sources[index] = own[index] = newton.Mesh(vertices, np.asarray(faces).reshape(-1), normals=normals,
                                                      uvs=uvs, compute_inertia=False)
            kinds[index] = mesh_kind
            scales[index] = colors[index] = (1., 1., 1.)
        view.shape_type = wp.array(kinds, dtype=wp.int32, device=device)
        view.shape_scale = wp.array(scales, dtype=wp.vec3, device=device)
        view.shape_color = wp.array(colors, dtype=wp.vec3, device=device)
    view.shape_source = sources
    if own:
        pointers = model.shape_source_ptr.numpy().copy()
        for index, mesh in own.items():
            pointers[index] = int(mesh.finalize(device))
        view.shape_source_ptr = wp.array(pointers, dtype=wp.uint64, device=device)
    if description is not None:
        view.bvh_build_shapes(model.state())
    return view


class NewtonTiledRenderer:
    """One SensorCamera and its default light over a borrowed model; owns no scene or physics.

    Several instances may coexist (each camera observation builds its own); none assumes it is the
    only renderer on the device. ``cache=True`` keeps ray and output buffers for the last image
    size and intrinsics, which is what a long-lived viewport stream wants. The camera sees the render copies of
    ``_render_model`` (crease normals for meshes whose files had none, RGBA textures); physics is untouched.
    ``fields`` (shape index -> SurfaceField) are drawn as stain textures that follow each frame's mask, ``textures``
    ({shape label: provider}, ``render.deformables.surface_textures``) as the pictures effects redraw. ``extra``
    (``newton_warp.surfaces.ExtraSurfaces``) adds the surfaces the model does not hold.
    """

    def __init__(self, model, description=None, fields=None, extra=None, textures=()):
        import warp as wp
        from newton.sensors import SensorCamera
        if model.world_count > 1:
            raise ValueError('MULTI_WORLD_UNSUPPORTED')
        self.model = model
        stains = _stains(description, fields) if fields else {}
        geometry = {i: s.field.geometry for i, s in stains.items()}
        for shape in description.visual_shapes() if textures else ():
            provider = textures.get(shape.label)
            if getattr(provider, 'projection', None):
                stains[shape.index] = SurfaceTexture(provider)
                geometry[shape.index] = _picture_geometry(description, shape, provider)
        self.render_model = _render_model(model, description, geometry)
        self.shape_color = self.render_model.shape_color  # what an active sensor sees: the shape under a live texture
        if geometry:
            colors, own = self.shape_color.numpy(), model.shape_color.numpy()
            colors[list(geometry)] = own[list(geometry)]
            self.shape_color = wp.array(colors, dtype=wp.vec3, device=model.device)
        self.draw_particles = bool(description and description.particle_splats)
        if self.draw_particles:
            from ars.world.physics.core.particles.render_radii import splat_radii
            self.splat_radius, self._live_radii = splat_radii(model, description.particle_splats)
            self.render_model.particle_radius = wp.clone(self.splat_radius)
        self.extra = extra
        if extra is not None:
            extra.extend(self.render_model)
        if self.draw_particles or extra is not None:
            self.render_model.bvh_build_particles(self.seen(model.state()))
        self.sensor = SensorCamera(self.render_model, default_render_config=SensorCamera.RenderConfig(
            enable_textures=True, enable_shadows=True, enable_particles=self.draw_particles))
        self.sensor.create_default_light(enable_shadows=True, direction=wp.vec3f(-1., 1., -1.))
        self._stains = self._live_textures(stains, [] if extra is None else extra.pictures)
        self._cached = None
        self._downsampled = None

    def _live_textures(self, stains, pictures):
        """Append each live texture to the camera's material table and retain its upload buffer."""
        import warp as wp
        if not stains and not pictures:
            return []
        context = self.sensor._render_context
        ids, out = context._shape_texture_ids.numpy(), []
        entries = context._texture_data_source
        device = context.device
        for index, stain in (*stains.items(), *((None, texture) for texture, _ in pictures)):
            stain.bake()
            rgba = np.full((*stain.image.shape[:2], 4), 255, np.uint8)
            rgba[..., :3] = stain.image
            texture = wp.Texture2D(rgba, filter_mode=wp.TextureFilterMode.LINEAR, address_mode=wp.TextureAddressMode.CLAMP,
                                   normalized_coords=True, dtype=wp.uint8, num_channels=4, device=device)
            entry = context._texture_data.dtype()
            entry.texture, entry.repeat = texture, wp.vec2f(1., 1.)
            if index is not None:
                ids[index] = len(entries)
            entries.append(entry)
            out.append((stain, rgba, texture))
        context._texture_data = wp.array(entries, dtype=context._texture_data.dtype, device=device)
        context._shape_texture_ids = wp.array(ids, dtype=wp.int32, device=device)
        context._render_state.has_shape_textures = True
        if pictures:
            uvs, faces = self.extra.texture_map(range(len(entries) - len(pictures), len(entries)))
            context._triangle_mesh_uvs = wp.array(uvs, dtype=wp.vec2f, device=device)
            context._triangle_mesh_texture_ids = wp.array(faces, dtype=wp.int32, device=device)
            context._render_state.has_triangle_mesh_textures = True
        return out

    def refresh_stains(self):
        """Upload the live textures that changed since the last upload (recorded or live mask, or picture)."""
        for stain, rgba, texture in self._stains:
            if stain.stale and stain.bake():
                rgba[..., :3] = stain.image
                texture.copy_from(rgba)

    def seen(self, state):
        """``state`` as the sensor reads it (the particle positions of the camera's own model)."""
        return state if self.extra is None else self.extra.seen(state)

    def refit(self, state, effects=()):
        """Follow ``state`` and, for ``extra``, the surface effects' ``Effect.render()`` values ``effects``."""
        if self.extra is not None:
            self.extra.write(state, effects)
        self.render_model.bvh_refit_shapes(state)
        if self.draw_particles:
            self._live_radii(self.render_model.particle_radius)
        if self.draw_particles or self.extra is not None:
            self.render_model.bvh_refit_particles(self.seen(state))

    def _buffers(self, width, height, calibration, depth, cache, lens):
        key = (width, height, tuple(calibration), depth, None if lens is None else (*lens['k'], lens['fov_deg']))
        if cache and self._cached is not None and self._cached[0] == key:
            return self._cached[1]
        device = self.model.device
        if lens is None:
            rays = pinhole_rays(self.sensor, width, height, calibration, device)
        else:
            from ars.world.render.newton_warp.fisheye import fisheye_rays
            rays = fisheye_rays(self.sensor, width, height, calibration, lens, device)
        buffers = [rays, None, None]
        if cache:
            buffers[1] = self.sensor.allocate_image_color(1, width, height)
            buffers[2] = self.sensor.allocate_image_depth_forward(1, width, height) if depth else None
            self._cached = (key, buffers)
        return buffers

    def update(self, state, width, height, calibration, optical, *, depth=True, cache=False, supersample_2x=False, shape_indices=None, lens=None):
        """Render one pinhole (or, with ``lens``, fisheye) view into device outputs; returns ``(colors, depths or None)``."""
        import warp as wp
        self.refresh_stains()
        output_width, output_height = width, height
        if supersample_2x:
            fx, fy, cx, cy = calibration
            width, height = width * 2, height * 2
            calibration = (fx * 2, fy * 2, (cx + .5) * 2 - .5, (cy + .5) * 2 - .5)
        rays, colors, depths = self._buffers(width, height, calibration, depth, cache, lens)
        # Public optical axes are right/down/forward; Newton expects right/up/back.
        host = xform_from_matrix(optical_to_back(optical)).astype(np.float32).reshape(1, 7)
        transforms = wp.array(host, dtype=wp.transformf, device=self.model.device)
        if colors is None:
            colors = self.sensor.allocate_image_color(1, width, height)
            depths = self.sensor.allocate_image_depth_forward(1, width, height) if depth else None
        outputs = dict(color_image=colors)
        if shape_indices is not None:outputs['shape_index_image'] = shape_indices
        if depths is not None:
            outputs['forward_depth_image'] = depths
        self.sensor.update(self.seen(state), camera_transforms=transforms, camera_rays=rays, **outputs)
        if lens is not None:
            from ars.world.render.newton_warp.fisheye import outside_circle
            wp.launch(outside_circle, dim=(height, width), inputs=[rays, colors, depths, shape_indices], device=colors.device)
        if supersample_2x:
            from ars.world.render.newton_warp.supersample import box_color, box_depth
            key = (output_width, output_height, depth)
            if cache and self._downsampled is not None and self._downsampled[0] == key:
                _, small_colors, small_depths = self._downsampled
            else:
                small_colors = self.sensor.allocate_image_color(1, output_width, output_height)
                small_depths = self.sensor.allocate_image_depth_forward(1, output_width, output_height) if depth else None
                if cache:
                    self._downsampled = (key, small_colors, small_depths)
            wp.launch(box_color, dim=(output_height, output_width), inputs=[colors, small_colors], device=colors.device)
            if depth:
                wp.launch(box_depth, dim=(output_height, output_width), inputs=[depths, small_depths], device=depths.device)
            colors, depths = small_colors, small_depths
        return colors, depths

    def render(self, state, width, height, calibration, optical, *, depth=True, cache=False, supersample_2x=False, segment=False, lens=None):
        """RGB8 (and optical-axis depth in m, misses 0) for one view; outputs are host copies. Behind the lens plane of a
        fisheye wider than 180 degrees the depth is 0 as well."""
        indices = self.sensor.allocate_image_shape_index(1, width, height) if segment else None
        colors, depths = self.update(state, width, height, calibration, optical, depth=depth, cache=cache,
                                     supersample_2x=supersample_2x, shape_indices=indices, lens=lens)
        rgb = colors.numpy()[0].view(np.uint8).reshape(height, width, 4)[..., :3].copy()
        result = dict(rgb=rgb)
        if segment:result['segment'] = indices.numpy()[0].astype(np.int32)
        if depths is not None:
            values = np.asarray(depths.numpy()[0], dtype=np.float32).copy()
            values[~np.isfinite(values) | (values < 0)] = 0.
            result['depth'] = values
        return result

    def close(self):
        self._cached = None
        self._downsampled = None
        self.sensor = None
        self.render_model = None


def render_many(model, state, cameras, description=None, *, supersample_2x=False):
    """Render Newton RGB-D views sequentially at one borrowed state."""
    import warp as wp
    results = {}
    renderer = NewtonTiledRenderer(model, description)
    renderer.refit(state)
    for camera, optical in cameras:
        results[camera.id] = renderer.render(state, camera.width, camera.height, camera.calibration(), optical, supersample_2x=supersample_2x)
    wp.synchronize_device(model.device)
    return results
