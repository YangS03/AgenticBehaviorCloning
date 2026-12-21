"""Viewport stream backend ``newton_warp``: one long-lived NewtonTiledRenderer, captured on the owner thread."""
import copy
from dataclasses import replace

import numpy as np
from ars.base.contracts.render.scene import ribbon_layout
from ars.world.render.contract import pinhole_view
from ars.world.render.newton_warp.surfaces import display_color, extra_surfaces
from ars.world.render.newton_warp.tiled import NewtonTiledRenderer


class NewtonStreamRenderer:
    """Viewport stream backend ``newton_warp`` over one long-lived NewtonTiledRenderer.

    ``capture`` renders on the owner thread (it needs the live state buffers) and reads the RGBA
    image back into a resident pinned buffer, returning one contiguous copy; dropping alpha is left
    to ``finish`` on the encoder thread. Pixels equal ``render(...)['rgb']`` for the same view.
    ``effects()`` gives the surface effects' ``Effect.render()`` values and ``profile`` the appearance profile of the
    surfaces they own (``newton_warp.surfaces``); ``textures`` ({name: provider}) are the pictures effects redraw.
    """
    id = 'newton_warp'

    def __init__(self, model, description=None, fields=None, effects=tuple, profile=None, textures=()):
        self.model, self.description, self.fields, self.effects, self.profile = model, description, fields, effects, profile
        self.textures = textures
        self._build()
        self._host = None
        self.notes = {}

    def _build(self):
        extra = None if self.profile is None else extra_surfaces(self.model, self.description, self.profile, self.textures)
        self.tiled = NewtonTiledRenderer(self.model, self.description, self.fields, extra, self.textures)

    def refit(self, state):
        effects = self.effects()
        ribbons = ribbon_layout(effects)
        if ribbons and [r[::2] for r in ribbons] != [r[::2] for r in self.description.ribbons]:  # strips grew: their surfaces are laid out again
            self.tiled.close()
            self.description = replace(self.description, ribbons=ribbons)
            self._build()
        self.tiled.refit(state, effects)

    def capture(self, state, view):
        return self.render(state, [pinhole_view(view)], frozenset({'color'}))

    def render(self, state, views, outputs):
        view, = views
        if 'depth_z' in outputs or 'segment' in outputs:
            self.refit(state)
            image = self.tiled.render(state, view['width'], view['height'],
                                      tuple(view[k] for k in ('fx', 'fy', 'cx', 'cy')),
                                      view['world_from_optical'],
                                      lens=view.get('lens'), segment='segment' in outputs, supersample_2x=view['options'].get('supersample_2x', False) and 'segment' not in outputs)
            return [dict(color=image['rgb'], depth_z=image['depth'], **({'segment': image['segment']} if 'segment' in outputs else {}))]
        return [dict(color=self._capture(state, view))]

    def _capture(self, state, view):
        import warp as wp
        i, width, height = view, view['width'], view['height']
        self.refit(state)
        colors, _ = self.tiled.update(state, width, height, (i['fx'], i['fy'], i['cx'], i['cy']),
                                      view['world_from_optical'], depth=False, cache=True,
                                      lens=view.get('lens'), supersample_2x=view.get('options', {}).get('supersample_2x', False))
        if self._host is None or self._host.shape != colors.shape:
            self._host = wp.empty(colors.shape, dtype=colors.dtype, device='cpu', pinned=colors.device.is_cuda)
        wp.copy(self._host, colors)
        wp.synchronize_device(self.tiled.model.device)
        return self._host.numpy()[0].view(np.uint8).reshape(height, width, 4).copy()

    def nearest_span(self, state, spans, points):
        """Index of the particle span (start, end) whose nearest drawn particle is closest to each world point."""
        import warp as wp
        from scipy.spatial import cKDTree
        from ars.world.render.deformables import copy_particle_positions
        count = self.model.particle_count  # further ones are vertices of the extra surfaces
        particles = np.concatenate([np.arange(start, end) for start, end in spans])
        owner = np.repeat(np.arange(len(spans)), [end - start for start, end in spans])
        if self.tiled.draw_particles:  # the splat radius of an inactive particle is 0
            drawn = (particles >= count) | (self.tiled.render_model.particle_radius.numpy()[particles] > 0)
            particles, owner = particles[drawn], owner[drawn]
        positions = wp.empty_like(self.tiled.render_model.particle_q)
        copy_particle_positions(self.tiled.seen(state), positions)
        return owner[cKDTree(positions.numpy()[particles]).query(points)[1]]

    def lidar_scan(self, state, spec, stream, world_from_lidar, frame, reflectance, surfaces=()):
        """One scan of LiDAR `stream` of sensor pack `spec` at `world_from_lidar` (4x4) against this renderer's scene
        with the shapes' `reflectance` (scene.shape_reflectance) and the `surfaces`' (scene.particle_reflectance;
        newton_warp.lidar.NewtonLidar): numpy `range`, `reflectivity`, `range_ideal`,
        `shape`, beam `direction` (LiDAR frame), `ring`, `time` and `beams`."""
        import warp as wp
        from ars.world.render.cameras import xform_from_matrix
        from ars.world.render.newton_warp.lidar import NewtonLidar
        from ars.world.render.sensor.depth import shape_albedo
        albedo = shape_albedo(wp.to_torch(self.tiled.shape_color).cpu(), reflectance)
        self.refit(state)
        lidar = NewtonLidar.from_pack(self._graded(surfaces), spec, stream, frame=frame, albedo=albedo,
                                      outputs=('range', 'reflectivity', 'range_ideal', 'shape'))
        lidar.scan(self.tiled.seen(state), wp.array(xform_from_matrix(world_from_lidar)[None].astype(np.float32),
                                                    dtype=wp.transformf, device=lidar.device))
        return dict({key: value.numpy()[0] for key, value in lidar.buffers.items()}, direction=lidar.direction.cpu().numpy(),
                    ring=lidar.pattern['ring'], time=lidar.pattern['time'], beams=int(lidar.beams))

    def _graded(self, surfaces):
        """The camera's model with every triangle in the grey of its set's albedo, which a LiDAR reads as luminance."""
        import warp as wp
        model = copy.copy(self.tiled.render_model)
        if model.tri_count:
            albedo = np.ones(model.particle_count)
            for start, end, value in surfaces:
                albedo[start:end] = value
            grey = albedo[model.tri_indices.numpy().reshape(-1, 3)[:, 0]]
            model.tri_color = wp.array(display_color(np.repeat(grey[:, None], 3, axis=1)), dtype=wp.vec3, device=model.device)
        return model

    @property
    def extra_rows(self):
        return () if self.tiled.extra is None else self.tiled.extra.rows

    def set_object_states(self, states):
        pass

    def finish(self, job):
        return [dict(frame, color=np.ascontiguousarray(frame['color'][..., :3])) for frame in job]

    def close(self):
        self._host = None
        self.tiled.close()
