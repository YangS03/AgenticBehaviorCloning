"""LiDAR scan patterns and the measurement model applied to ray-cast returns (torch, batched over worlds).

`scan_pattern` turns a pack's `scan` block (ars.base.contracts.robots.lidar) into per-beam directions, fire times and
rings in the LiDAR frame; `beam_samples` spreads each beam over its divergence footprint; `LidarModel` turns the
per-sub-ray ranges, incidence cosines and reflectivities of a cast (any backend, e.g. newton_warp.lidar) into what a
real sensor reports: one return per beam formed from the footprint (mixed points where surfaces lie within
`return_merge_m`), a detection probability from the return signal fitted to the datasheet max ranges, range noise
whose sigma falls with the signal, range quantisation, and 0 for no return (the depth convention of depth_sensor).
"""
import math

import numpy as np
import torch

GOLDEN = (math.sqrt(5.) - 1.) / 2.


def _directions(azimuth_deg, elevation_deg):
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def scan_pattern(scan, *, frame=0):
    """Beams of one frame in firing order: `direction` (R, 3) float32 unit vectors in the LiDAR frame, `time` (R,)
    float64 seconds from the frame start, `ring` (R,) int16, `azimuth_deg`/`elevation_deg` (R,), `period` seconds and
    `image` (channels, columns) for spinning patterns (beam index = column * channels + channel), else None.

    Non-repetitive: point i of the sensor's life (i = frame * points_per_frame + k) fires at k / pps; the azimuth turns
    once per frame (offset by a golden-ratio fraction of a step each frame) and sin(elevation) follows the golden-ratio
    sequence over the elevation field of view, so successive frames never repeat and integrated coverage densifies."""
    period = 1. / float(scan['frame_rate_hz'])
    if scan['kind'] == 'spinning':
        elevation = np.asarray(scan['elevations_deg'], float)
        channels, columns = len(elevation), int(scan['columns'])
        start, end = (float(v) for v in scan['azimuth_fov_deg'])
        full = end - start >= 360. - 1e-9
        step = (end - start) / (columns if full else max(columns - 1, 1))
        column = np.arange(columns)
        azimuth = start + step * column if scan['direction'] == 'ccw' else (start if full else end) - step * column
        azimuth = azimuth[:, None] + np.asarray(scan.get('azimuth_offsets_deg', np.zeros(channels)), float)[None]
        time = column[:, None] * period / columns + np.asarray(scan.get('channel_time_offsets_s', np.zeros(channels)), float)[None]
        elevation = np.broadcast_to(elevation[None], (columns, channels))
        ring = np.broadcast_to(np.arange(channels, dtype=np.int16)[None], (columns, channels))
        image = (channels, columns)
    else:
        count = int(round(float(scan['points_per_second']) * period))
        k = np.arange(count)
        index = frame * count + k
        time = k / float(scan['points_per_second'])
        azimuth = 360. * (k + (frame * GOLDEN) % 1.) / count
        low, high = np.radians(np.asarray(scan['elevation_fov_deg'], float))
        u = (index * GOLDEN) % 1.
        elevation = np.degrees(np.arcsin(np.sin(low) + u * (np.sin(high) - np.sin(low))))
        ring, image = np.zeros(count, np.int16), None
    azimuth, elevation = np.ravel(azimuth), np.ravel(elevation)
    return {'direction': _directions(azimuth, elevation).astype(np.float32), 'time': np.ravel(time).astype(np.float64),
            'ring': np.ravel(ring).astype(np.int16), 'azimuth_deg': (azimuth + 180.) % 360. - 180., 'elevation_deg': elevation,
            'period': period, 'image': image}


def beam_samples(direction, divergence_deg, samples):
    """Sub-ray directions (R, S, 3) and weights (S,) summing to 1: the beam centre (weight 1) and S-1 rays on the
    full-width-at-half-maximum ellipse (weight 0.5, the Gaussian beam's intensity there)."""
    d = np.asarray(direction, float)
    h, v = (math.radians(x) / 2 for x in divergence_deg)
    offsets = [(0., 0.)]
    if samples >= 5:
        offsets += [(h, 0.), (-h, 0.), (0., v), (0., -v)]
    if samples == 9:
        s = math.sqrt(.5)
        offsets += [(h * s, v * s), (-h * s, v * s), (h * s, -v * s), (-h * s, -v * s)]
    horizontal = np.stack([-d[:, 1], d[:, 0], np.zeros(len(d))], -1)
    horizontal /= np.maximum(np.linalg.norm(horizontal, axis=-1, keepdims=True), 1e-12)
    vertical = np.cross(d, horizontal)
    rays = []
    for a, b in offsets:  # rotate the beam by hypot(a, b) towards a * horizontal + b * vertical
        angle = math.hypot(a, b)
        side = (a * horizontal + b * vertical) / angle if angle else 0.
        rays.append(d * math.cos(angle) + side * math.sin(angle))
    rays = np.stack(rays, 1)
    weights = np.array([1.] + [.5] * (len(offsets) - 1))
    return rays.astype(np.float32), (weights / weights.sum()).astype(np.float32)


class LidarModel:
    """Measurement model of one LiDAR stream (`model` from ars.base.contracts.robots.lidar.lidar_model)."""

    def __init__(self, model, weights):
        self.p = model
        self.weights = torch.as_tensor(np.asarray(weights, np.float32))

    def detection_probability(self, range_m, rho_eff):
        """Probability of a return from a surface of effective reflectivity rho * cos(incidence) at `range_m`."""
        p = self.p
        r_max = p['r1'] * (rho_eff.clamp_min(1e-12) / p['rho1']) ** p['q']
        logit = math.log(p['detection_at_max'] / (1. - p['detection_at_max']))
        return torch.sigmoid(logit - torch.log(range_m.clamp_min(1e-9) / r_max) / p['detection_width'])

    def sigma(self, signal):
        """Range noise std (m) of a return with signal rho * cos / r^2."""
        return torch.sqrt(self.p['sigma_floor_m'] ** 2 + (self.p['sigma_c'] / signal.clamp_min(1e-12)) ** 2)

    def __call__(self, ranges, cosine, reflectivity, *, generator):
        """`ranges`, `cosine`, `reflectivity`: (N, R, S) per sub-ray (range 0 = miss). Returns `range` (N, R) float32
        (0 = no return), `reflectivity` and `signal` of the return (0 where none) and `range_ideal` (centre ray)."""
        p = self.p
        if self.weights.device != ranges.device:
            self.weights = self.weights.to(ranges.device)
        w = self.weights
        hit = ranges > 0
        r = torch.where(hit, ranges, torch.ones_like(ranges))
        energy = torch.where(hit, w * reflectivity.clamp(0, 1) * cosine.abs().clamp(0, 1) / r ** 2, torch.zeros_like(r))
        # Sub-rays within return_merge_m of a seed form that seed's return (energy-weighted range: mixed points).
        same = ((r[..., :, None] - r[..., None, :]).abs() < p['return_merge_m']) & hit[..., None, :] & hit[..., :, None]
        share = same * energy[..., None, :]
        signal = share.sum(-1)
        weight = signal.clamp_min(1e-30)
        merged = (share * r[..., None, :]).sum(-1) / weight
        rho = (share * reflectivity[..., None, :]).sum(-1) / weight
        live = signal > 0
        mode = p['return_mode']
        if mode == 'strongest':
            seed = signal.argmax(-1, keepdim=True)
        else:
            key = torch.where(live, merged, torch.full_like(merged, math.inf if mode == 'first' else -math.inf))
            seed = (key.argmin if mode == 'first' else key.argmax)(-1, keepdim=True)
        pick = lambda x: x.gather(-1, seed)[..., 0]
        signal, range_m, rho, live = pick(signal), pick(merged), pick(rho), pick(live)
        u = torch.rand(range_m.shape, device=ranges.device, generator=generator)
        e = torch.randn(range_m.shape, device=ranges.device, generator=generator)
        detected = live & (u < self.detection_probability(range_m, signal * range_m ** 2))
        measured = range_m + self.sigma(signal) * e
        if p['range_resolution_m'] > 0:
            measured = torch.round(measured / p['range_resolution_m']) * p['range_resolution_m']
        valid = detected & (range_m >= p['min_range_m']) & (measured > 0)  # blind zone on the true distance
        zero = torch.zeros_like(measured)
        return {'range': torch.where(valid, measured, zero).float(), 'reflectivity': torch.where(valid, rho, zero).float(),
                'signal': torch.where(valid, signal, zero).float(), 'range_ideal': ranges[..., 0].float()}
