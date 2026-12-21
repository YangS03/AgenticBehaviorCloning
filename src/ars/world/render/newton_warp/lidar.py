# SPDX-License-Identifier: Apache-2.0
"""A LiDAR in every world of a Newton model, on the GPU: Newton's SensorCamera traces explicit ray bundles (the BVH
ray tracer of the camera path) and one Warp kernel turns the hits into sensor output.

The step path is Warp launches only: no host copies or synchronisation, so a scan can be captured in a CUDA graph.
Per scan: one kernel interpolates the sensor pose of every slice in every world, (non-repetitive patterns) one kernel
generates the frame's beams, then per slice one SensorCamera trace and one fused returns kernel (footprint merge,
return selection, detection, noise, quantisation, privileged channels), and one kernel advances the frame counter.

The frame's beams are split into `slices` groups in firing order; slice k is traced from the sensor pose interpolated
between `pose_start` and `pose_end` at the slice's mid time (and, if given, against `states[k]`), so a moving sensor
sees the rolling-sweep distortion of a real one. Points are expressed in the LiDAR frame at each beam's own fire
time, as a raw driver reports them (deskewing is the consumer's job). Slicing also bounds the trace buffers: the
slice count is raised until they fit `max_trace_bytes`. Each beam is traced as 1, 5 or 9 sub-rays over its
divergence footprint. Reflectivity is the caller's per-shape `albedo` (of a scene:
`shape_albedo(model.shape_color, shape_reflectance(...))`, the depth cameras' albedo, which knows the looks). Without it
and on particles and soft surfaces, it is the linear luminance of the display albedo.

The kernel implements the measurement model of ars.world.render.sensor.lidar.LidarModel (the CPU reference used by the
unit tests); random numbers come from Warp's counter-based generator keyed by `seed`, the frame counter and the beam.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

from ars.world.render.sensor.lidar import GOLDEN, beam_samples, scan_pattern

# LiDAR frame (+X forward, +Y left, +Z up) -> Newton camera frame (+X right, +Y up, looks along -Z): columns are the
# camera axes expressed in the LiDAR frame.
SENSOR_FROM_CAMERA = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
MODES = {'strongest': 0, 'first': 1, 'last': 2}
OUTPUTS = ('range', 'reflectivity', 'signal', 'range_ideal', 'shape')
vec9 = wp.types.vector(length=9, dtype=wp.float32)


@wp.func
def _subray(d: wp.vec3f, offset: wp.vec2f) -> wp.vec3f:
    """Beam `d` rotated by |offset| towards offset[0] * horizontal + offset[1] * vertical (as beam_samples)."""
    h = wp.vec3f(-d[1], d[0], 0.0)
    h = h / wp.max(wp.length(h), 1.0e-12)
    angle = wp.length(offset)
    if angle == 0.0:
        return d
    side = (offset[0] * h + offset[1] * wp.cross(d, h)) / angle
    return d * wp.cos(angle) + side * wp.sin(angle)


@wp.func
def _linear(c: wp.uint32) -> float:
    x = float(c) / 255.0
    if x <= 0.04045:
        return x / 12.92
    return wp.pow((x + 0.055) / 1.055, 2.4)


@wp.func
def _luminance(p: wp.uint32) -> float:
    """Linear Rec. 709 luminance of a packed sRGBA albedo (R in the low byte)."""
    m = wp.uint32(255)
    return (0.2126 * _linear(p & m) + 0.7152 * _linear((p >> wp.uint32(8)) & m)
            + 0.0722 * _linear((p >> wp.uint32(16)) & m))


@wp.kernel
def _nonrepetitive_beams(frame: wp.array(dtype=wp.int32), count: int, golden: wp.float64, step: wp.float64,
                         sin_low: wp.float64, sin_high: wp.float64, out: wp.array(dtype=wp.vec3f)):
    """Beams of the current frame of ars.world.render.sensor.lidar.scan_pattern's non-repetitive pattern."""
    k = wp.tid()
    f = wp.float64(frame[0])
    shift = f * golden - wp.floor(f * golden)
    azimuth = wp.float64(2.0 * wp.pi) * (wp.float64(k) + shift) / wp.float64(count)
    base = f * step - wp.floor(f * step)
    u = base + wp.float64(k) * golden
    u = u - wp.floor(u)
    s = sin_low + u * (sin_high - sin_low)
    c = wp.sqrt(wp.max(wp.float64(1.0) - s * s, wp.float64(0.0)))
    out[k] = wp.vec3f(wp.float32(c * wp.cos(azimuth)), wp.float32(c * wp.sin(azimuth)), wp.float32(s))


@wp.kernel
def _bundles(directions: wp.array(dtype=wp.vec3f), offsets: wp.array(dtype=wp.vec2f), lo: wp.array(dtype=wp.int32),
             hi: wp.array(dtype=wp.int32), samples: int, camera_from_sensor: wp.mat33f, rays: wp.array4d(dtype=wp.vec3f)):
    """Camera-space ray bundles of every slice: column c of slice k is sub-ray c % samples of beam lo + c // samples
    (the slice's last beam repeated as padding)."""
    k, c = wp.tid()
    beam = wp.min(lo[k] + c // samples, hi[k] - 1)
    rays[k, c, 0, 0] = wp.vec3f(0.0, 0.0, 0.0)
    rays[k, c, 0, 1] = camera_from_sensor * _subray(directions[beam], offsets[c % samples])


@wp.kernel
def _slice_poses(start: wp.array(dtype=wp.transformf), end: wp.array(dtype=wp.transformf), mid: wp.array(dtype=float),
                 camera_rotation: wp.quatf, sensor: wp.array2d(dtype=wp.transformf), camera: wp.array2d(dtype=wp.transformf)):
    """Sensor pose of every slice and world: linear position, normalised-lerp rotation (short arc) at the slice's mid time."""
    k, w = wp.tid()
    s = mid[k]
    a = start[w]
    b = end[w]
    qa = wp.transform_get_rotation(a)
    qb = wp.transform_get_rotation(b)
    if wp.dot(qa, qb) < 0.0:
        qb = qb * -1.0
    q = wp.normalize(qa * (1.0 - s) + qb * s)
    p = wp.transform_get_translation(a) * (1.0 - s) + wp.transform_get_translation(b) * s
    sensor[k, w] = wp.transform(p, q)
    camera[k, w] = wp.transform(p, q * camera_rotation)


@wp.kernel
def _returns(depth: wp.array3d(dtype=float), normal: wp.array3d(dtype=wp.vec3f), albedo: wp.array3d(dtype=wp.uint32),
             shape_index: wp.array3d(dtype=wp.uint32), shades: wp.array(dtype=float), directions: wp.array(dtype=wp.vec3f),
             offsets: wp.array(dtype=wp.vec2f), weights: wp.array(dtype=float), sensor: wp.array2d(dtype=wp.transformf),
             k: int, lo: int, samples: int, beams: int, min_range: float, merge: float, r1: float, rho1: float,
             q: float, logit0: float, width: float, sigma_floor: float, sigma_c: float, resolution: float, mode: int,
             seed: int, frame: wp.array(dtype=wp.int32), out_range: wp.array2d(dtype=float),
             out_reflectivity: wp.array2d(dtype=float), out_signal: wp.array2d(dtype=float),
             out_ideal: wp.array2d(dtype=float), out_shape: wp.array2d(dtype=wp.int32)):
    """One beam of one world: the measurement model of ars.world.render.sensor.lidar.LidarModel on the traced sub-rays."""
    w, j = wp.tid()
    beam = lo + j
    rotation = wp.transform_get_rotation(sensor[k, w])
    d = directions[beam]
    r = vec9()
    e = vec9()
    rho = vec9()
    for s in range(samples):
        col = j * samples + s
        dist = depth[w, 0, col]
        if dist > 0.0:
            ray = wp.quat_rotate(rotation, _subray(d, offsets[s]))
            cosine = wp.min(wp.abs(wp.dot(normal[w, 0, col], ray)), 1.0)
            lum = float(0.0)
            if shades.shape[0] > 0 and shape_index[w, 0, col] < wp.uint32(shades.shape[0]):
                lum = shades[wp.int32(shape_index[w, 0, col])]
            else:
                lum = _luminance(albedo[w, 0, col])
            r[s] = dist
            rho[s] = lum
            e[s] = weights[s] * lum * cosine / (dist * dist)
    # Sub-rays within `merge` of a seed form that seed's return (energy-weighted range: mixed points).
    found = int(0)
    best_key = float(0.0)
    signal = float(0.0)
    range_m = float(0.0)
    reflect = float(0.0)
    for s in range(samples):
        if r[s] > 0.0:
            total = float(0.0)
            rr = float(0.0)
            rh = float(0.0)
            for t in range(samples):
                if r[t] > 0.0 and wp.abs(r[s] - r[t]) < merge:
                    total += e[t]
                    rr += e[t] * r[t]
                    rh += e[t] * rho[t]
            if total > 0.0:
                merged = rr / total
                key = total
                if mode == 1:
                    key = -merged
                if mode == 2:
                    key = merged
                if found == 0 or key > best_key:
                    found = 1
                    best_key = key
                    signal = total
                    range_m = merged
                    reflect = rh / total
    state = wp.rand_init(seed + frame[0] * 1000003, w * beams + beam)
    u = wp.randf(state)
    noise = wp.randn(state)
    valid = int(0)
    measured = float(0.0)
    if found == 1 and range_m >= min_range:
        r_max = r1 * wp.pow(wp.max(signal * range_m * range_m, 1.0e-12) / rho1, q)
        z = logit0 - wp.log(wp.max(range_m, 1.0e-9) / r_max) / width
        if u < 1.0 / (1.0 + wp.exp(-z)):
            sigma = wp.sqrt(sigma_floor * sigma_floor + wp.pow(sigma_c / wp.max(signal, 1.0e-12), 2.0))
            measured = range_m + sigma * noise
            if resolution > 0.0:
                measured = wp.round(measured / resolution) * resolution
            if measured > 0.0:
                valid = 1
    if out_range.shape[0] > 0:
        out_range[w, beam] = wp.where(valid == 1, measured, 0.0)
    if out_reflectivity.shape[0] > 0:
        out_reflectivity[w, beam] = wp.where(valid == 1, reflect, 0.0)
    if out_signal.shape[0] > 0:
        out_signal[w, beam] = wp.where(valid == 1, signal, 0.0)
    ideal = depth[w, 0, j * samples]
    if out_ideal.shape[0] > 0:
        out_ideal[w, beam] = ideal
    if out_shape.shape[0] > 0:
        out_shape[w, beam] = wp.where(ideal > 0.0, wp.int32(shape_index[w, 0, j * samples]), -1)


@wp.kernel
def _advance(frame: wp.array(dtype=wp.int32)):
    frame[0] = frame[0] + 1


class NewtonLidar:
    """One LiDAR stream (`scan`, `model` plain values from ars.base.contracts.robots.lidar.lidar_model) in each of the
    `worlds` worlds of `model` (view w traces world w).

    `albedo` (torch, one value per model shape) is the near-infrared albedo of the shapes; None reads the display colours.
    `outputs` picks the per-beam (worlds, beams) buffers to fill (subset of OUTPUTS; fewer outputs, less memory).
    `scan()` writes them in place and returns zero-copy torch views: the next scan overwrites them."""

    def __init__(self, model, scan, lidar_model, *, worlds=1, slices=16, frame=0, seed=0, albedo=None, outputs=OUTPUTS,
                 max_trace_bytes=512 << 20, render_order=None):
        from newton.sensors import SensorCamera
        unknown = set(outputs) - set(OUTPUTS)
        if unknown:
            raise ValueError(f'unknown LiDAR outputs {sorted(unknown)}; choose from {OUTPUTS}')
        self.model, self.worlds, self.device = model, int(worlds), wp.get_device(model.device)
        self.scan_spec, self.lidar_model, self.seed = scan, lidar_model, int(seed)
        self.pattern = scan_pattern(scan, frame=frame)
        beams = len(self.pattern['time'])
        rays, weights = beam_samples(self.pattern['direction'][:1], lidar_model['divergence_deg'], int(lidar_model['beam_samples']))
        self.beams, self.samples = beams, rays.shape[1]
        h, v = (math.radians(x) / 2 for x in lidar_model['divergence_deg'])
        s = math.sqrt(.5)
        offsets = [(0., 0.), (h, 0.), (-h, 0.), (0., v), (0., -v), (h * s, v * s), (-h * s, v * s), (h * s, -v * s), (-h * s, -v * s)]
        trace_shapes = 'shape' in outputs or albedo is not None
        trace_bytes = self.worlds * beams * self.samples * (4 + 12 + 4 + (4 if trace_shapes else 0))
        self.slices = min(beams, max(1, int(slices), math.ceil(trace_bytes / max_trace_bytes)))
        bounds = np.linspace(0, beams, self.slices + 1).round().astype(int)
        self._bounds = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
        width = max(b - a for a, b in self._bounds) * self.samples
        dev = self.device
        self._offsets = wp.array(np.asarray(offsets[:self.samples], np.float32), dtype=wp.vec2f, device=dev)
        self._weights = wp.array(weights, dtype=float, device=dev)
        self._lo = wp.array(bounds[:-1].astype(np.int32), dtype=wp.int32, device=dev)
        self._hi = wp.array(bounds[1:].astype(np.int32), dtype=wp.int32, device=dev)
        self._mid = wp.array(np.array([self.pattern['time'][a:b].mean() / self.pattern['period'] for a, b in self._bounds],
                                      np.float32), dtype=float, device=dev)
        self._frame = wp.array([int(frame)], dtype=wp.int32, device=dev)
        self._directions = wp.array(self.pattern['direction'], dtype=wp.vec3f, device=dev)
        self._rays = wp.zeros((self.slices, width, 1, 2), dtype=wp.vec3f, device=dev)
        self._ray_views = [self._rays[k].reshape((1, width, 1, 2)) for k in range(self.slices)]
        self._camera_from_sensor = wp.mat33f(*SENSOR_FROM_CAMERA.T.astype(np.float32).ravel())
        from scipy.spatial.transform import Rotation
        self._camera_rotation = wp.quatf(*Rotation.from_matrix(SENSOR_FROM_CAMERA).as_quat().astype(np.float32))
        self._sensor_pose = wp.zeros((self.slices, self.worlds), dtype=wp.transformf, device=dev)
        self._camera_pose = wp.zeros((self.slices, self.worlds), dtype=wp.transformf, device=dev)
        self.sensor = SensorCamera(model, load_textures=False)
        config = self.sensor.default_render_config
        config.max_distance = 1.5 * max(lidar_model['max_range_m'].values())
        config.enable_textures, config.enable_shadows, config.enable_ambient_lighting = False, False, False
        # View priority: 1.6x faster than pixel priority and 3.8x faster than tiled for LiDAR bundles (256 worlds, VLP-16).
        config.render_order = SensorCamera.RenderOrder.VIEW_PRIORITY if render_order is None else render_order
        self._depth = self.sensor.allocate_image_depth(self.worlds, width, 1)
        self._normal = self.sensor.allocate_image_normal(self.worlds, width, 1)
        self._albedo = self.sensor.allocate_image_albedo(self.worlds, width, 1)
        self._shape_image = self.sensor.allocate_image_shape_index(self.worlds, width, 1) if trace_shapes else None
        self._shades = wp.array(np.zeros(0) if albedo is None else albedo.cpu().numpy(), dtype=float, device=dev)
        empty_f = wp.zeros((0, 0), dtype=float, device=dev)
        empty_i = wp.zeros((0, 0), dtype=wp.int32, device=dev)
        self.buffers = {name: wp.zeros((self.worlds, beams), dtype=wp.int32 if name == 'shape' else float, device=dev)
                        for name in outputs}
        self._out = [self.buffers.get(name, empty_i if name == 'shape' else empty_f) for name in OUTPUTS]
        self._empty_shape = wp.zeros((0, 0, 0), dtype=wp.uint32, device=dev)
        self._world_ids = wp.array(np.arange(self.worlds, dtype=np.int32), dtype=wp.int32, device=dev)
        p = lidar_model
        self._params = [float(p['min_range_m']), float(p['return_merge_m']), float(p['r1']), float(p['rho1']), float(p['q']),
                        math.log(p['detection_at_max'] / (1. - p['detection_at_max'])), float(p['detection_width']),
                        float(p['sigma_floor_m']), float(p['sigma_c']), float(p['range_resolution_m']), MODES[p['return_mode']]]
        self._nonrepetitive = scan['kind'] == 'nonrepetitive'
        if self._nonrepetitive:
            low, high = np.radians(np.asarray(scan['elevation_fov_deg'], float))
            g = (beams * GOLDEN) % 1.
            self._pattern_args = [beams, wp.float64(GOLDEN), wp.float64(g), wp.float64(math.sin(low)), wp.float64(math.sin(high))]
        else:
            self._launch_bundles()
        import torch
        self._torch = {name: wp.to_torch(array) for name, array in self.buffers.items()}
        torch_device = wp.device_to_torch(dev)
        self.time = torch.as_tensor(self.pattern['time'], device=torch_device, dtype=torch.float32)
        self.ring = torch.as_tensor(self.pattern['ring'], device=torch_device)
        self.direction = wp.to_torch(self._directions)  # current frame's beams (LiDAR frame)

    def _launch_bundles(self):
        wp.launch(_bundles, dim=(self.slices, self._rays.shape[1]), device=self.device,
                  inputs=[self._directions, self._offsets, self._lo, self._hi, self.samples, self._camera_from_sensor, self._rays])

    def set_frame(self, frame):
        """Set the frame counter (it advances by one per scan; it keys the noise and the non-repetitive pattern)."""
        self._frame.assign(np.array([int(frame)], np.int32))

    def _pose(self, pose):
        if isinstance(pose, wp.array):
            return pose
        import torch
        pose = pose.to(wp.device_to_torch(self.device), torch.float32).contiguous()
        return wp.from_torch(pose, dtype=wp.transformf)

    def scan(self, state, pose_start, pose_end=None, *, states=None):
        """Trace one frame. `pose_start`/`pose_end`: (worlds, 7) world-from-LiDAR poses (px py pz qx qy qz qw) at the
        frame start and end, as torch tensors on the model device or wp.transformf arrays (end defaults to start: a
        static sensor). `states`: one Newton state per slice (scene motion during the sweep), else `state` for
        every slice. Torch inputs run on torch's current stream, Warp arrays on Warp's current stream (graph capture).

        Returns zero-copy torch views of the chosen outputs: `range` (N, R) float32 (0 = no return), `reflectivity`,
        `signal`, privileged `range_ideal` and `shape` (N, R) int32 (-1 = miss); plus `time` (R,) and `ring` (R,).
        Points: `points(out)`."""
        torch_inputs = not isinstance(pose_start, wp.array)
        if torch_inputs:
            import torch
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(wp.device_to_torch(self.device)))):
                return self._scan(state, pose_start, pose_end, states)
        return self._scan(state, pose_start, pose_end, states)

    def _scan(self, state, pose_start, pose_end, states):
        dev = self.device
        start = self._pose(pose_start)
        end = start if pose_end is None else self._pose(pose_end)
        if self._nonrepetitive:
            wp.launch(_nonrepetitive_beams, dim=self.beams, device=dev, inputs=[self._frame, *self._pattern_args, self._directions])
            self._launch_bundles()
        wp.launch(_slice_poses, dim=(self.slices, self.worlds), device=dev,
                  inputs=[start, end, self._mid, self._camera_rotation, self._sensor_pose, self._camera_pose])
        refitted = None
        for k, (lo, hi) in enumerate(self._bounds):
            current = state if states is None else states[k]
            if current is not refitted:
                self.model.bvh_refit_shapes(current)
                refitted = current
            self.sensor.update(current, self._camera_pose[k], self._ray_views[k], depth_image=self._depth,
                               normal_image=self._normal, albedo_image=self._albedo, shape_index_image=self._shape_image,
                               world_indices=self._world_ids, sync_deformables=k == 0 or states is not None)
            wp.launch(_returns, dim=(self.worlds, hi - lo), device=dev,
                      inputs=[self._depth, self._normal, self._albedo,
                              self._shape_image if self._shape_image is not None else self._empty_shape,
                              self._shades, self._directions, self._offsets, self._weights, self._sensor_pose, k, lo, self.samples,
                              self.beams, *self._params, self.seed, self._frame, *self._out])
        wp.launch(_advance, dim=1, device=dev, inputs=[self._frame])
        return dict(self._torch, time=self.time, ring=self.ring)

    @property
    def nbytes(self):
        """Device memory of the trace buffers, ray bundles, poses and outputs."""
        arrays = [self._rays, self._depth, self._normal, self._albedo, self._shape_image, self._sensor_pose, self._camera_pose,
                  self._directions, *self.buffers.values()]
        return sum(a.capacity for a in arrays if a is not None)

    def points(self, out):
        """(N, R, 3) points in the LiDAR frame of the last scan (zeros where there is no return)."""
        return self.direction[None] * out['range'][..., None]

    def range_image(self, values):
        """(N, R) beam values of a spinning pattern as (N, channels, columns)."""
        if self.pattern['image'] is None:
            raise ValueError('only spinning patterns have a range image')
        channels, columns = self.pattern['image']
        return values.reshape(values.shape[0], columns, channels).transpose(1, 2)

    @classmethod
    def from_pack(cls, model, spec, stream, **kwargs):
        from ars.base.contracts.robots.lidar import lidar_model
        scan, measurement = lidar_model(spec, stream)
        return cls(model, scan, measurement, **kwargs)
