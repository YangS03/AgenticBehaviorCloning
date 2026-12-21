# SPDX-License-Identifier: Apache-2.0
"""Camera observations of an RL task: ``camera.<id>.rgb|depth|depth_ideal|seg`` fields over all worlds of a batched execution.

``CameraObservations`` binds the ``task.observation.cameras`` rows (ars.camera-rig.v1, optional ``size``) to one
``world.render.newton_warp.batched.BatchedCamera`` each, applies ``task.randomization.render`` (app.learning.
render_randomization) and keeps the last ``image_age_steps`` frames so the policy can see delayed images. Images stay
on the device: rgb (worlds, H, W, 3) uint8, depth (worlds, H, W) float32 metres, seg (worlds, H, W) int32.
"""
from pathlib import Path

import torch

KINDS = ('rgb', 'depth', 'depth_ideal', 'seg')


def camera_fields(fields):
    """{camera id: set of kinds} named by ``camera.<id>.<kind>`` fields (others ignored)."""
    out = {}
    for field in fields:
        parts = field.split('.')
        if parts[0] == 'camera':
            if len(parts) != 3 or parts[2] not in KINDS:
                raise ValueError(f'observation field {field!r}: expected camera.<id>.{"|".join(KINDS)}')
            out.setdefault(parts[1], set()).add(parts[2])
    return out


def scaled_calibration(camera, size):
    """(width, height, (fx, fy, cx, cy)) of ``camera`` resized to ``size`` [w, h] (None = native)."""
    if camera.lens:
        raise ValueError(f'camera {camera.id}: RL camera observations draw pinhole cameras; it is a fisheye')
    fx, fy, cx, cy = camera.calibration()
    if size is None:
        return camera.width, camera.height, (fx, fy, cx, cy)
    width, height = size
    sx, sy = width / camera.width, height / camera.height
    return width, height, (fx * sx, fy * sy, (cx + .5) * sx - .5, (cy + .5) * sy - .5)


class CameraObservations:
    """Rendered, randomised, delayed images of the cameras ``fields`` name."""

    def __init__(self, execution, rows, fields, render, *, seed, device, environments_root=None, show_collision=False):
        """``show_collision`` (debug only, never for training data): also draw every collider over the visual geoms."""
        from ars.base.contracts.render.camera import CameraRig
        from ars.world.render.cameras import bind_world_cameras
        from ars.world.render.registry import batched_camera
        from ars.world.render.scene import render_scene
        from ars.app.learning.render_randomization.image import SensorModel
        from ars.app.learning.render_randomization.scene import SceneAppearance
        from ars.app.learning.render_randomization.viewpoint import LookAtSampler, MountJitter
        self.execution, self.device = execution, torch.device(device)
        self.render_spec = render = render or {}
        wanted = camera_fields(fields)
        rows = {row['id']: row for row in rows}
        missing = sorted(set(wanted) - set(rows))
        if missing:
            raise ValueError(f'observation fields name cameras not in observation.cameras: {missing}')
        unknown = sorted(set(render.get('cameras', {})) - set(rows))
        if unknown:
            raise ValueError(f'task.randomization.render.cameras: unknown cameras {unknown}')
        description = render_scene(execution)
        if show_collision:
            from dataclasses import replace
            description = replace(description, shapes=tuple(replace(s, visual=s.visual or s.collision)
                                                            for s in description.shapes))
        self.worlds = int(description.world_count)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed) * 7919 + 17)
        self.cameras, self.kinds, self.jitter, self.look_at, self.sensors = {}, wanted, {}, {}, {}
        self.depth_models, self.reflectance = {}, None
        self.nominal = {}  # camera id -> (4,) (fx, fy, cx, cy) at the rendered size
        models = execution.config.model_robots
        for camera_id, kinds in wanted.items():
            row = {k: v for k, v in rows[camera_id].items() if k != 'size'}
            camera = CameraRig.from_dict({'schema': 'ars.camera-rig.v1', 'cameras': [row]}, models).cameras[0]
            width, height, calibration = scaled_calibration(camera, rows[camera_id].get('size'))
            bodies, body_from_optical = bind_world_cameras(execution, camera)
            spec = render.get('cameras', {}).get(camera_id)
            if spec and 'look_at' in spec and (bodies >= 0).any():
                raise ValueError(f'render.cameras.{camera_id}.look_at needs a world-fixed camera (mount kind world)')
            modeled = camera.resolved_model is not None and 'depth' in kinds
            if modeled:
                from ars.world.render.sensor.depth import DepthSensorModel
                self.depth_models[camera_id] = DepthSensorModel(camera.resolved_model, width, height, calibration[0],
                                                               device=self.device, seed=seed)
            self.cameras[camera_id] = batched_camera(execution, description, bodies, body_from_optical, width, height,
                                                     calibration, depth=bool(kinds & {'depth', 'depth_ideal'}),
                                                     segment=modeled or 'seg' in kinds or 'background' in render)
            self.nominal[camera_id] = torch.tensor(calibration, dtype=torch.float32, device=self.device)
            if spec and 'look_at' in spec:
                self.look_at[camera_id] = LookAtSampler(spec['look_at'], self.cameras[camera_id].index, width, height,
                                                        self.worlds, self.generator, self.device)
            elif spec:
                self.jitter[camera_id] = MountJitter(spec, self.worlds, self.generator, self.device)
            self.sensors[camera_id] = SensorModel(render.get('image'), self.worlds, self.generator, self.device)
        root = Path(__file__).resolve().parents[4]  # the ARS checkout
        self.scene = None
        if any(k in render for k in ('colors', 'textures', 'distractors', 'lighting')):
            self.scene = SceneAppearance(render, self.cameras.values(), self.generator, seed=seed, root=root)
        if self.depth_models:
            from ars.world.render.scene import shape_reflectance
            self.reflectance = shape_reflectance(execution, description, self.device,
                                                 self.scene.recoloured if self.scene is not None else ())
        self.background = None
        if 'background' in render:
            from ars.app.learning.render_randomization.background import Backgrounds
            self.background = Backgrounds(render['background'], environments_root or root / 'content/environments',
                                          self.worlds, self.generator, self.device,
                                          index=next(iter(self.cameras.values())).index)
        age = render.get('latency', {}).get('image_age_steps', [0, 0])
        self.max_age = age[1]
        self.age = torch.zeros(self.worlds, dtype=torch.long, device=self.device)
        self._age_range = age
        self.history = {}  # (camera, kind) -> (max_age + 1, worlds, ...) ring, newest at index ``self._head``
        self._head = 0
        self._fresh = torch.ones(self.worlds, dtype=torch.bool, device=self.device)  # reset since the last capture
        self.images = {}
        self._previous_views = {}
        self._blur = render.get('image', {}).get('motion_blur', {}).get('exposure_s', [0, 0])[1] > 0

    # ---------------------------------------------------------------- episode boundaries
    def reset_where(self, mask, body_q):
        """New per-world draws for the worlds in ``mask`` at the episode's start state ``body_q``."""
        for jitter in self.jitter.values():
            jitter.reset_where(mask)
        for camera_id, camera in self.cameras.items():
            sampler = self.look_at.get(camera_id)
            if sampler is not None:
                sampler.sample_where(mask, body_q, camera.mounts, camera.calibration)
            self._intrinsics_where(camera_id, mask)
        for sensor in self.sensors.values():
            sensor.reset_where(mask)
        if self.scene is not None:
            self.scene.reset_where(mask)
        if self.background is not None:
            self.background.reset_where(mask)
        lo, hi = self._age_range
        age = torch.randint(lo, hi + 1, (self.worlds,), generator=self.generator, device=self.device)
        self.age.copy_(torch.where(mask, age, self.age))
        self._fresh |= mask

    def _intrinsics_where(self, camera_id, mask):
        """(fx, fy, cx, cy) per world for the worlds in ``mask``: the nominal (or look_at-drawn) intrinsics with the
        camera's focal_scale / principal_px jitter."""
        camera, n = self.cameras[camera_id], self.worlds
        base = camera.calibration if camera_id in self.look_at else self.nominal[camera_id].expand(n, 4)
        spec = self.render_spec.get('cameras', {}).get(camera_id)
        if spec and (spec['focal_scale'] > 0 or spec['principal_px'] > 0):
            u = lambda: 2 * torch.rand((n, 2), generator=self.generator, device=self.device) - 1
            base = torch.cat((base[:, :2] * (1 + u() * spec['focal_scale']), base[:, 2:] + u() * spec['principal_px']), 1)
        camera.calibration.copy_(torch.where(mask[:, None], base, camera.calibration))

    # ---------------------------------------------------------------- per policy step
    def capture(self, steps=1, seconds=None):
        """Render every camera at the execution's current state, randomise, push into the delay rings; returns {field: tensor} of the
        images each world's policy sees now (``image_age_steps`` old; a reset world sees its first frame).
        ``steps`` policy steps (``seconds`` of sim time, for motion blur) passed since the previous capture."""
        if self.scene is not None:
            self.scene.advance(steps)
        self._head = (self._head + 1) % (self.max_age + 1)
        out = {}
        for camera_id, camera in self.cameras.items():
            if self.scene is not None and self.scene.lights:
                camera.set_lights([dict(worlds=w, light=light) for w, light in zip(self.scene.light_slices, self.scene.lights)])
            jitter = self.jitter.get(camera_id)
            camera.render(offsets=jitter.offsets if jitter is not None and jitter.active else None)
            frames = {'depth_ideal': camera.depth}
            if 'depth' in self.kinds[camera_id]:
                model = self.depth_models.get(camera_id)
                frames['depth'] = (model.from_render(camera.depth, camera.seg, camera.shape_color, camera.rgb,
                                                     self.generator, self.reflectance) if model else camera.depth)
            frames['rgb'] = self._rgb(camera_id, camera, seconds)
            if 'seg' in self.kinds[camera_id]:
                frames['seg'] = camera.seg
            for kind in self.kinds[camera_id]:
                out[f'camera.{camera_id}.{kind}'] = self._delayed((camera_id, kind), frames[kind])
        self._fresh.zero_()
        self.images = out
        return out

    def _image_velocity(self, camera_id, camera, seconds):
        """px/s of the image point ``motion_blur.depth_m`` ahead of the camera, from its pose at the previous capture
        (zero for worlds that just reset)."""
        from ars.app.learning.render_randomization.viewpoint import quat_rotate
        now = camera.views.clone()
        previous = self._previous_views.get(camera_id)
        self._previous_views[camera_id] = now
        if previous is None or not seconds:
            return None
        depth = self.render_spec['image']['motion_blur']['depth_m']
        forward = quat_rotate(now[:, 3:], now.new_tensor([0., 0., -1.]).expand(len(now), 3))
        point = now[:, :3] + depth * forward
        inverse = torch.cat((-previous[:, 3:6], previous[:, 6:]), 1)
        local = quat_rotate(inverse, point - previous[:, :3])  # previous camera, right/up/back
        z = (-local[:, 2]).clamp_min(1e-3)
        fx, fy = camera.calibration[:, 0], camera.calibration[:, 1]
        shift = torch.stack((fx * local[:, 0] / z, -fy * local[:, 1] / z), 1)  # px from the principal point
        return torch.where(self._fresh[:, None], torch.zeros_like(shift), shift / seconds)

    def _rgb(self, camera_id, camera, seconds):
        """uint8 (worlds, H, W, 3) after the background composite and the sensor model (blur, ISP, noise, JPEG), both
        on the camera's colour buffer."""
        sensor = self.sensors[camera_id]
        if self.background is not None:
            self.background.composite(camera)
        if not sensor.active:
            return camera.rgb
        velocity = self._image_velocity(camera_id, camera, seconds) if self._blur else None
        return sensor(camera.color_buffer, velocity)

    def _delayed(self, key, frame):
        """A copy of the frame ``age`` captures ago per world (the next render overwrites the camera buffers)."""
        if self.max_age == 0:
            return frame.clone()
        ring = self.history.get(key)
        if ring is None:
            ring = self.history[key] = frame.unsqueeze(0).repeat(self.max_age + 1, *([1] * frame.dim()))
        ring[self._head] = frame
        # a world that just reset has no older frames of this episode: its whole ring is the first frame
        ring.copy_(torch.where(self._fresh.view(-1, *([1] * (frame.dim() - 1))), frame.unsqueeze(0), ring))
        slots = (self._head - self.age) % (self.max_age + 1)
        return ring[slots, torch.arange(self.worlds, device=self.device)]

    def stats(self):
        return {f'camera.{i}.look_at_acceptance': s.acceptance for i, s in self.look_at.items()} | \
            {f'camera.{i}.look_at_fallbacks': s.fallbacks for i, s in self.look_at.items()} | \
            {f'camera.{i}.look_at_rejections': s.rejections for i, s in self.look_at.items()}

    def close(self):
        for camera in self.cameras.values():
            camera.close()
        self.cameras, self.images, self.history = {}, {}, {}
