# SPDX-License-Identifier: Apache-2.0
"""One pinhole view per world of a batched Newton model (RL camera observations); no scene discovery or physics.

``BatchedCamera`` renders the same display path as ``NewtonTiledRenderer`` (``tiled._render_model``: display meshes,
MJCF textures, RenderScene visibility) with one SensorCamera over all worlds: view ``w`` is world ``w`` seen from its
own camera pose and its own pinhole intrinsics (generated in the render kernel, no ray table). Outputs stay on the
device and are exposed as zero-copy torch views. Per-world appearance (shape colours, shape textures, render-only
shape poses), camera poses and intrinsics, and per-block lights are set through the tensors and methods below; what
to vary is the caller's (app.learning.render_randomization).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from ars.world.render.cameras import xform_from_matrix


@wp.kernel
def _view_transforms(body_q: wp.array(dtype=wp.transformf), bodies: wp.array(dtype=wp.int32),
                     mounts: wp.array(dtype=wp.transformf), offsets: wp.array(dtype=wp.transformf), use_offsets: int,
                     out: wp.array(dtype=wp.transformf)):
    w = wp.tid()
    pose = mounts[w]  # body (or world) from optical
    if use_offsets != 0:
        pose = wp.transform_multiply(pose, offsets[w])
    body = bodies[w]
    if body >= 0:
        pose = wp.transform_multiply(body_q[body], pose)
    # optical right/down/forward -> Newton camera right/up/back: 180 degrees about the optical x axis
    out[w] = wp.transform_multiply(pose, wp.transformf(wp.vec3f(0., 0., 0.), wp.quatf(1., 0., 0., 0.)))


@wp.kernel
def _pinholes(calibration: wp.array(dtype=wp.vec4f), width: float, height: float, out: wp.array(dtype=wp.vec4f)):
    # OpenCV (fx, fy, cx, cy) -> Newton's (aperture, offset) / focal: pixel x looks along (x - cx) / fx
    w = wp.tid()
    c = calibration[w]
    out[w] = wp.vec4f(width / c[0], height / c[1], (.5 * width - .5 - c[2]) / c[0], (c[3] + .5 - .5 * height) / c[1])


@dataclass(frozen=True)
class SceneIndex:
    """Labels and world/body membership of the described shapes and of every body (lists and numpy arrays, indexed
    by model shape / body index; undescribed slots such as sites have an empty label): what callers that pick shapes
    and bodies by label need. Bodies and shapes of world ``w`` have ``*_world == w``; world-fixed shapes have
    ``shape_body == -1``, shapes shared by all worlds ``shape_world == -1``. ``body_parent``: the parent body of each
    body in the joint tree (-1: the world)."""
    shape_label: list
    shape_body: np.ndarray
    shape_world: np.ndarray
    body_label: list
    body_world: np.ndarray
    body_parent: np.ndarray

    @classmethod
    def of(cls, description, model):
        """From an ``ars.render-scene.v1`` description (world.render.scene.render_scene) and the Newton model."""
        count = max((s.index for s in description.shapes), default=-1) + 1
        labels, body, world = [''] * count, np.full(count, -1, np.int32), np.full(count, -1, np.int32)
        for s in description.shapes:
            labels[s.index], body[s.index], world[s.index] = s.label, s.body, s.world
        body_world = np.asarray(description.body_worlds or [-1] * len(description.body_labels), np.int32)
        parent = np.full(int(model.body_count), -1, np.int32)
        parent[model.joint_child.numpy()] = model.joint_parent.numpy()
        return cls(labels, body, world, list(description.body_labels), body_world, parent)


class BatchedCamera:
    """Views of one camera in every world of a batched execution.

    ``bodies`` (int32 per world, -1 = world-fixed) and ``body_from_optical`` (4x4 OpenCV optical axes, the same in
    every world) come from ``world.render.cameras.bind_world_cameras``; ``calibration`` is (fx, fy, cx, cy) at
    ``width`` x ``height``. Tensors after construction: ``rgb`` (worlds, height, width, 3) uint8, ``depth`` (worlds,
    height, width) float32 metres along the view axis (0 = miss) when ``depth``, ``seg`` (worlds, height, width) int32
    shape index (-1 = miss) when ``segment``; ``mounts`` (worlds, 7) body- (or world-) from-optical poses (px, py, pz,
    qx, qy, qz, qw), ``calibration`` (worlds, 4) the (fx, fy, cx, cy) each world renders with, ``views`` (worlds, 7)
    the last rendered world-from-camera poses in Newton's right/up/back axes, ``shape_color`` (shapes, 3) sRGB,
    ``shape_transform`` (shapes, 7) body-local poses and ``shape_texture`` (shapes,) int32 texture ids, all read at
    the next ``render``; ``index`` is the scene's SceneIndex. Warp handles for post-processing kernels:
    ``color_buffer`` (worlds, height, width) packed RGBA uint32, ``seg_buffer``, ``view_buffer`` (transformf per
    world) and ``pinhole_buffer`` (vec4f per world, Newton's aperture/offset over focal, as last rendered).
    """

    def __init__(self, execution, description, bodies, body_from_optical, width, height, calibration, *, depth=False,
                 segment=False, shadows=True):
        import torch
        from newton.sensors import SensorCamera
        from ars.world.render.newton_warp.tiled import _render_model
        self._execution, model = execution, execution.model
        device = description.device
        self.worlds, self.width, self.height = int(description.world_count), int(width), int(height)
        if len(bodies) != self.worlds:
            raise ValueError('one mount body per world required')
        self.index = SceneIndex.of(description, model)
        self.render_model = _render_model(model, description)
        self.render_model.shape_transform = wp.clone(model.shape_transform)  # render-only poses (distractors)
        self.render_model.shape_color = wp.clone(model.shape_color)  # per-world colours stay off the live model
        # TILED: a warp shades neighbouring pixels of one view. The default (pixel priority) puts the same pixel of 32
        # views in a warp, which diverges when the worlds' cameras differ (3.6x slower with per-world look_at poses,
        # 256 worlds at 224x126), and is no faster when they agree.
        self._configs = {flag: SensorCamera.RenderConfig(enable_textures=True, enable_shadows=flag, enable_particles=False,
                                                         render_order=SensorCamera.RenderOrder.TILED)
                         for flag in (True, False)}
        self._shadows = bool(shadows)
        self.sensor = SensorCamera(self.render_model, default_render_config=self._configs[shadows])
        self.sensor.create_default_light(enable_shadows=shadows, direction=wp.vec3f(-1., 1., -1.))
        context = self.sensor._render_context
        self._default_light = {name: getattr(context, name) for name in _LIGHT_ARRAYS}
        self._lights = {}  # id(light dict) -> (light, {context attribute: array}) of the current blocks
        self._bodies = wp.array(np.asarray(bodies, np.int32), dtype=wp.int32, device=device)
        mount = np.asarray(xform_from_matrix(body_from_optical), np.float32)
        self._mounts = wp.array(np.tile(mount, (self.worlds, 1)), dtype=wp.transformf, device=device)
        self.view_buffer = wp.zeros(self.worlds, dtype=wp.transformf, device=device)
        self._world_ids = wp.array(np.arange(self.worlds, dtype=np.int32), dtype=wp.int32, device=device)
        self._no_bundle = wp.full(self.worlds, -1, dtype=wp.int32, device=device)  # every view: pinhole from intrinsics
        self._no_rays = wp.zeros((self.height, self.width, 1, 2), dtype=wp.vec3f, device=device)  # shape check only
        self._calibration = wp.array(np.tile(np.asarray(calibration, np.float32), (self.worlds, 1)), dtype=wp.vec4f,
                                     device=device)
        self.pinhole_buffer = wp.zeros(self.worlds, dtype=wp.vec4f, device=device)
        self.color_buffer = self.sensor.allocate_image_color(self.worlds, self.width, self.height)
        self._depth = self.sensor.allocate_image_depth_forward(self.worlds, self.width, self.height) if depth else None
        self.seg_buffer = self.sensor.allocate_image_shape_index(self.worlds, self.width, self.height) if segment else None
        self.rgb = wp.to_torch(self.color_buffer).view(torch.uint8).view(self.worlds, self.height, self.width, 4)[..., :3]
        self.depth = wp.to_torch(self._depth) if depth else None
        self.seg = wp.to_torch(self.seg_buffer).view(torch.int32) if segment else None
        self.mounts = wp.to_torch(self._mounts).view(self.worlds, 7)
        self.calibration = wp.to_torch(self._calibration).view(self.worlds, 4)
        self.views = wp.to_torch(self.view_buffer).view(self.worlds, 7)  # world from camera (right/up/back)
        self.shape_color = wp.to_torch(self.render_model.shape_color)
        self.shape_transform = wp.to_torch(self.render_model.shape_transform)
        self._textures = []
        self._blocks = [((0, self.worlds), None)]
        self.shape_texture = None if context._shape_texture_ids is None else wp.to_torch(context._shape_texture_ids)

    # ---------------------------------------------------------------- appearance hooks
    def add_textures(self, images, repeats):
        """Append RGB uint8 ``images`` (each tiled ``repeats[i]`` times per UV unit / cube-projected metre) to the
        camera's texture table; returns their texture ids for ``shape_texture``."""
        import torch
        from newton._src.render.types import TextureData
        context = self.sensor._render_context
        device = context.device
        entries, ids = list(context._texture_data_source), []
        for image, repeat in zip(images, repeats, strict=True):
            rgba = np.full((*image.shape[:2], 4), 255, np.uint8)
            rgba[..., :3] = image
            texture = wp.Texture2D(rgba, filter_mode=wp.TextureFilterMode.LINEAR, address_mode=wp.TextureAddressMode.WRAP,
                                   normalized_coords=True, dtype=wp.uint8, num_channels=4, device=device)
            entry = TextureData()
            entry.texture, entry.repeat = texture, wp.vec2f(float(repeat), float(repeat))
            ids.append(len(entries))
            entries.append(entry)
            self._textures.append(texture)
        context._texture_data_source = entries
        context._texture_data = wp.array(entries, dtype=TextureData, device=device)
        if context._shape_texture_ids is None:
            context._shape_texture_ids = wp.full(self.render_model.shape_count, -1, dtype=wp.int32, device=device)
        context._render_state.has_shape_textures = True
        self.shape_texture = wp.to_torch(context._shape_texture_ids)
        return torch.tensor(ids, dtype=torch.int32, device=self.shape_texture.device)

    def set_lights(self, blocks):
        """Light blocks: ``blocks`` is a list of dicts covering contiguous world ranges in order, each with ``worlds``
        (lo, hi) and ``light`` (direction (3,), color (3,) linear RGB, ambient (sky (3,), ground (3,)), shadows bool;
        None = the default light). One render launch per block; a light's device arrays are built once and reused
        while the same dict is passed."""
        edge, out, lights = 0, [], {}
        for b in blocks:
            lo, hi = (int(v) for v in b['worlds'])
            if lo != edge or hi < lo:
                raise ValueError('blocks must cover the worlds in order without gaps')
            edge, light = hi, b.get('light')
            if light is not None:
                lights[id(light)] = self._lights.get(id(light)) or (light, self._light_arrays(light))
            out.append(((lo, hi), light))
        if edge != self.worlds:
            raise ValueError('blocks must cover every world')
        self._blocks, self._lights = out, lights

    def _light_arrays(self, light):
        context = self.sensor._render_context
        device = context.device
        from newton._src.render.types import LightType
        sky, ground = ([float(v) for v in c] for c in light['ambient'])
        return {'_lights_active': wp.array([True], dtype=wp.bool, device=device),
                '_lights_type': wp.array([int(LightType.DIRECTIONAL)], dtype=wp.int32, device=device),
                '_lights_cast_shadow': wp.array([bool(light['shadows'])], dtype=wp.bool, device=device),
                '_lights_position': wp.zeros(1, dtype=wp.vec3f, device=device),
                '_lights_orientation': wp.array([wp.vec3f(*[float(v) for v in light['direction']])], dtype=wp.vec3f,
                                                device=device),
                '_lights_color': wp.array([wp.vec3f(*[float(v) for v in light['color']])], dtype=wp.vec3f, device=device),
                '_ambient_lighting': wp.array([sky, ground, list(context._up_vector())], dtype=wp.vec3f, device=device)}

    # ---------------------------------------------------------------- rendering
    def render(self, state=None, offsets=None):
        """Render every world at ``state`` (default: the execution's current state) into ``rgb``/``depth``/``seg``.
        ``offsets`` (worlds, 7) float32 torch
        (px, py, pz, qx, qy, qz, qw): per-world pose change in the optical frame after the mount (extrinsic jitter)."""
        state = self._execution.state_0 if state is None else state
        device = self.render_model.device
        use = offsets is not None
        wp.launch(_view_transforms, dim=self.worlds, device=device,
                  inputs=[state.body_q, self._bodies, self._mounts,
                          wp.from_torch(offsets.contiguous(), dtype=wp.transformf) if use else self.view_buffer,
                          int(use)], outputs=[self.view_buffer])
        wp.launch(_pinholes, dim=self.worlds, device=device,
                  inputs=[self._calibration, float(self.width), float(self.height)], outputs=[self.pinhole_buffer])
        self.render_model.bvh_refit_shapes(state)
        context = self.sensor._render_context
        for (lo, hi), light in self._blocks:
            if hi <= lo:
                continue
            arrays = self._default_light if light is None else self._lights[id(light)][1]
            for name, array in arrays.items():
                setattr(context, name, array)
            outputs = dict(color_image=self.color_buffer[lo:hi])
            if self._depth is not None:
                outputs['forward_depth_image'] = self._depth[lo:hi]
            if self.seg_buffer is not None:
                outputs['shape_index_image'] = self.seg_buffer[lo:hi]
            config = self._configs[self._shadows if light is None else bool(light['shadows'])]
            context.render(state, camera_transforms=self.view_buffer[lo:hi], camera_rays=self._no_rays,
                           world_indices=self._world_ids[lo:hi], view_ray_bundle=self._no_bundle[lo:hi],
                           view_pinhole=self.pinhole_buffer[lo:hi], image_size=(self.width, self.height), sample_count=1,
                           clear_data=self.sensor.default_clear_data, config=config, **outputs)

    def close(self):
        self.sensor = self.render_model = self._execution = None
        self.rgb = self.depth = self.seg = None


_LIGHT_ARRAYS = ('_lights_active', '_lights_type', '_lights_cast_shadow', '_lights_position', '_lights_orientation',
                 '_lights_color', '_ambient_lighting')
