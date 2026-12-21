# SPDX-License-Identifier: Apache-2.0
"""Per-world camera poses of ``task.randomization.render.cameras``: jitter about a calibrated mount
(``MountJitter``) and whole-pose draws of a world-fixed camera around a target body (``LookAtSampler``).

Poses are (px, py, pz, qx, qy, qz, qw) in OpenCV optical axes (right, down, forward), as BatchedCamera reads them:
``MountJitter.offsets`` is passed to ``BatchedCamera.render``; ``LookAtSampler`` writes ``BatchedCamera.mounts`` and
``BatchedCamera.calibration`` of a camera whose mount bodies are -1 (world-fixed).
"""
from fnmatch import fnmatch
import math

import torch
import warp as wp


def quat_from_matrix(m):
    """Unit xyzw quaternions of rotation matrices ``m`` (n, 3, 3) (Shepperd's method)."""
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    trace = m00 + m11 + m22
    candidates = torch.stack((
        torch.stack((m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1], 1 + trace), 1),
        torch.stack((1 + m00 - m11 - m22, m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] - m[:, 1, 2]), 1),
        torch.stack((m[:, 0, 1] + m[:, 1, 0], 1 - m00 + m11 - m22, m[:, 1, 2] + m[:, 2, 1], m[:, 0, 2] - m[:, 2, 0]), 1),
        torch.stack((m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m00 - m11 + m22, m[:, 1, 0] - m[:, 0, 1]), 1)), 1)
    best = torch.stack((trace, m00, m11, m22), 1).argmax(1)
    q = candidates[torch.arange(len(m), device=m.device), best]
    return q / q.norm(dim=1, keepdim=True)


def quat_rotate(q, v):
    """Rotate ``v`` (..., 3) by xyzw quaternions ``q`` (..., 4)."""
    xyz, w = q[..., :3], q[..., 3:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_from_rpy(rpy):
    """xyzw quaternions of rotations about the fixed x, y then z axes by ``rpy`` (n, 3) radians (scipy 'xyz')."""
    half = rpy / 2
    cr, cp, cy = half.cos().unbind(1)
    sr, sp, sy = half.sin().unbind(1)
    return torch.stack((sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy), 1)


def _uniform(low, high, shape, generator, device):
    return low + (high - low) * torch.rand(shape, generator=generator, device=device)


class MountJitter:
    """Per-world optical-frame offsets (``position_m``, ``rotation_deg`` per axis, +-) redrawn at reset."""

    def __init__(self, spec, worlds, generator, device):
        self.spec, self.generator, self.device = spec, generator, device
        self.offsets = torch.zeros((worlds, 7), device=device)
        self.offsets[:, 6] = 1.
        self.active = spec['position_m'] > 0 or spec['rotation_deg'] > 0

    def reset_where(self, mask):
        n = len(self.offsets)
        position = _uniform(-1., 1., (n, 3), self.generator, self.device) * self.spec['position_m']
        rotation = quat_from_rpy(_uniform(-1., 1., (n, 3), self.generator, self.device)
                                 * math.radians(self.spec['rotation_deg']))
        self.offsets.copy_(torch.where(mask[:, None], torch.cat((position, rotation), 1), self.offsets))


def _body(labels, worlds_of, pattern, worlds):
    """Index of the body matching ``pattern`` (exact label, else fnmatch) in each world."""
    found = [i for i, label in enumerate(labels) if label == pattern] or \
        [i for i, label in enumerate(labels) if fnmatch(label, pattern)]
    per_world = {}
    for i in found:
        per_world.setdefault(int(worlds_of[i]), []).append(i)
    if sorted(per_world) != list(range(worlds)) or any(len(v) != 1 for v in per_world.values()):
        raise ValueError(f'body {pattern!r}: expected exactly one match per world, found {[labels[i] for i in found][:4]}')
    return [per_world[w][0] for w in range(worlds)]


def _bodies(labels, worlds_of, patterns, worlds):
    """(worlds, m) indices of the bodies matching any of ``patterns`` (fnmatch), the same count in every world."""
    per_world = [[] for _ in range(worlds)]
    for i, label in enumerate(labels):
        if 0 <= worlds_of[i] < worlds and any(fnmatch(label, p) for p in patterns):
            per_world[int(worlds_of[i])].append(i)
    if not per_world[0] or len({len(v) for v in per_world}) > 1:
        raise ValueError(f'bodies {patterns}: expected the same non-zero number of matches in every world')
    return per_world


@wp.func
def _segment_distance(p1: wp.vec3f, q1: wp.vec3f, p2: wp.vec3f, q2: wp.vec3f):
    """Distance between the segments p1-q1 and p2-q2 (the second may be a point)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e = wp.max(wp.dot(d1, d1), 1e-12), wp.dot(d2, d2)
    b, c, f = wp.dot(d1, d2), wp.dot(d1, r), wp.dot(d2, r)
    s = wp.clamp(-c / a, 0., 1.)
    t = float(0.)
    if e > 1e-12:
        denom = a * e - b * b
        s = float(0.)
        if denom > 1e-12:
            s = wp.clamp((b * f - c * e) / denom, 0., 1.)
        t = (b * s + f) / e
        if t < 0.:
            t = 0.
            s = wp.clamp(-c / a, 0., 1.)
        elif t > 1.:
            t = 1.
            s = wp.clamp((b - c) / a, 0., 1.)
    return wp.length(p1 + d1 * s - p2 - d2 * t)


@wp.kernel
def _hidden(samples: wp.array2d(dtype=wp.vec3f), eye: wp.array2d(dtype=wp.vec3f), start: wp.array2d(dtype=wp.vec3f),
            end: wp.array2d(dtype=wp.vec3f), radius: float, weight: float, out: wp.array2d(dtype=float)):
    w, c, i = wp.tid()
    hit = int(0)
    for j in range(start.shape[1]):
        if _segment_distance(samples[w, i], eye[w, c], start[w, j], end[w, j]) < radius:
            hit = 1
    if hit == 1:
        wp.atomic_add(out, w, c, weight)


def occluded_fraction(samples, eye, start, end, radius):
    """(n, k) fraction of the points ``samples`` (n, g, 3) whose segment to ``eye`` (n, k, 3) passes within
    ``radius`` of a capsule ``start`` - ``end`` (n, m, 3) (one launch over n x k x g)."""
    n, k, g = eye.shape[0], eye.shape[1], samples.shape[1]
    out = torch.zeros((n, k), dtype=torch.float32, device=eye.device)
    v = lambda t: wp.from_torch(t.float().contiguous(), dtype=wp.vec3f)
    wp.launch(_hidden, dim=(n, k, g), device=str(eye.device),
              inputs=[v(samples), v(eye), v(start), v(end), float(radius), 1. / g], outputs=[wp.from_torch(out)])
    return out


def box_grid(points, count):
    """Points spanning the axis-aligned box of ``points`` (p, 3): ``count`` per axis with extent, one on a flat axis."""
    lo, hi = points.amin(0), points.amax(0)
    axes = [torch.linspace(float(l), float(h), count if h - l > 1e-6 else 1) for l, h in zip(lo, hi)]
    return torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3).to(points)


class LookAtSampler:
    """Draws the pose and intrinsics of a world-fixed camera per world (``look_at`` of render.cameras).

    Per candidate: azimuth, elevation, roll, horizontal FOV and aim point. The camera looks along the drawn direction
    at the aim point, so a point at ``l0`` in the camera frame of distance 0 is at ``l0 + (-tx, -ty, d)`` when the
    camera moves back by ``d`` and sideways by (tx, ty) along its image axes; "every point ``margin_px`` inside" is
    linear in (tx, ty, d). With ``framing`` (``edge_band`` > 0) the camera takes the smallest such ``d`` (a pair bound:
    the points' spread must fit at that depth) and a sideways shift that pushes the points against a randomly chosen
    edge of the free axis, so they fill the frame; the candidate counts when ``edge_points`` of them lie within
    ``edge_band`` (a fraction of the width / height) of an image edge and ``d`` is within ``distance_m``. Without
    framing the distance is drawn in ``distance_m`` (no shift) and a candidate counts when every point is inside. The
    first counting candidate is kept, else the best one (``fallbacks``).
    A stand must not be hit by the robot: with ``keep_out`` a candidate also needs its optical centre at least
    ``radius_m`` from the ``keep_out.body`` origin and, with ``side_m``, at least ``side_m`` past the target centre on
    the side away from that body (horizontal half-space). With ``occlusion`` the robot may hide at most
    ``max_fraction`` of a ``grid`` of points spanning the box of ``keep_in_view.points_m`` (target frame): a point is
    hidden when its ray to the camera passes within ``radius_m`` of a capsule from an ``occlusion.bodies`` body origin
    to its parent's origin (``index.body_parent``; a body whose parent does not match is a sphere). Fallbacks prefer
    a candidate clear of the robot, then one under ``max_fraction``, then the framing score less 10 x the hidden
    fraction.
    ``acceptance`` is the fraction of candidates that counted, ``rejections`` per rule the candidates that failed it.
    No host synchronisation: every world is drawn, the masked ones written."""

    RULES = ('framing', 'reach', 'side', 'occlusion')

    def __init__(self, spec, index, width, height, worlds, generator, device):
        self.spec, self.width, self.height = spec, int(width), int(height)
        self.worlds, self.generator, self.device = worlds, generator, device
        labels, worlds_of = index.body_label, index.body_world
        self.target = torch.tensor(_body(labels, worlds_of, spec['target']['body'], worlds), device=device)
        self.away = None if spec['away_from'] is None else \
            torch.tensor(_body(labels, worlds_of, spec['away_from'], worlds), device=device)
        self.offset = torch.tensor(spec['target']['offset_m'], dtype=torch.float32, device=device)
        keep = spec['keep_in_view']
        self.points = torch.tensor(keep['points_m'], dtype=torch.float32, device=device).view(-1, 3)
        self.framing = keep['edge_band'] > 0 and len(self.points) > 0
        keep_out = spec.get('keep_out')
        self.keep_out = None if keep_out is None else \
            torch.tensor(_body(labels, worlds_of, keep_out['body'], worlds), device=device)
        occlusion = spec.get('occlusion')
        self.occluders = None
        if occlusion is not None:
            per_world = _bodies(labels, worlds_of, occlusion['bodies'], worlds)
            parents = [int(p) for p in index.body_parent]
            ends = [[parents[i] if parents[i] in set(row) else i for i in row] for row in per_world]
            self.occluders = (torch.tensor(per_world, device=device), torch.tensor(ends, device=device))
            self.samples = box_grid(self.points, occlusion['grid'])
        self._tried = torch.zeros((), dtype=torch.long, device=device)
        self._accepted = torch.zeros((), dtype=torch.long, device=device)
        self._fallbacks = torch.zeros((), dtype=torch.long, device=device)
        self._rejected = torch.zeros(len(self.RULES), dtype=torch.long, device=device)

    @property
    def rejections(self):
        return dict(zip(self.RULES, (int(v) for v in self._rejected)))

    def occluded_fraction(self, body_q, target_q, eye):
        """(n, k) fraction of the occlusion sample points hidden by the occluder capsules from ``eye`` (n, k, 3);
        ``body_q`` (bodies, 7) model order, ``target_q`` (n, 7)."""
        starts, ends = self.occluders
        n, g = len(target_q), len(self.samples)
        samples = target_q[:, None, :3] + quat_rotate(target_q[:, None, 3:].expand(n, g, 4), self.samples.expand(n, g, 3))
        return occluded_fraction(samples, eye, body_q[starts, :3], body_q[ends, :3], self.spec['occlusion']['radius_m'])

    @property
    def acceptance(self):
        return int(self._accepted) / max(int(self._tried), 1)

    @property
    def fallbacks(self):
        return int(self._fallbacks)

    def sample_where(self, mask, body_q, mounts, calibration):
        """Write new world-from-optical poses into ``mounts`` (worlds, 7) and (fx, fy, cx, cy) into ``calibration``
        (worlds, 4) for the worlds in ``mask``; ``body_q`` (worlds, bodies, 7) torch, as ``observe_tensors`` gives
        it, is the state the episode starts from."""
        spec, g, dev, n = self.spec, self.generator, self.device, self.worlds
        k = spec['candidates'] if len(self.points) else 1
        body_q = body_q.reshape(-1, 7)  # model body index = world * bodies + local index
        target_q = body_q[self.target].float()  # (n, 7)
        centre = target_q[:, :3] + quat_rotate(target_q[:, 3:], self.offset.expand(n, 3))
        if self.away is not None:
            away = centre - body_q[self.away, :3].float()
            heading = torch.atan2(away[:, 1], away[:, 0])
        else:
            heading = torch.zeros(n, device=dev)
        u = lambda r: _uniform(math.radians(r[0]), math.radians(r[1]), (n, k), g, dev)
        azimuth, elevation, roll = heading[:, None] + u(spec['azimuth_deg']), u(spec['elevation_deg']), u(spec['roll_deg'])
        fov = u(spec['fov_deg'])
        focal = self.width / 2 / torch.tan(fov / 2)  # (n, k) px, square pixels
        direction = torch.stack((elevation.cos() * azimuth.cos(), elevation.cos() * azimuth.sin(), elevation.sin()), -1)
        aim = centre[:, None] + _uniform(-1., 1., (n, k, 3), g, dev) * spec['aim_jitter_m']
        forward = -direction
        up = forward.new_tensor([0., 0., 1.]).expand_as(forward)
        right = torch.nn.functional.normalize(torch.cross(forward, up, dim=-1), dim=-1)
        down = torch.cross(forward, right, dim=-1)
        c, s = roll.cos()[..., None], roll.sin()[..., None]
        right, down = c * right + s * down, c * down - s * right
        rotation = torch.stack((right, down, forward), -1)  # (n, k, 3, 3) columns = optical axes in world
        lo, hi = spec['distance_m']
        cx, cy = (self.width - 1) / 2, (self.height - 1) / 2
        if len(self.points):
            keep = spec['keep_in_view']
            p = len(self.points)
            world_points = target_q[:, None, :3] + quat_rotate(target_q[:, None, 3:].expand(n, p, 4),
                                                              self.points.expand(n, -1, 3))  # (n, p, 3)
            l0 = torch.einsum('nkji,nkpj->nkpi', rotation, world_points[:, None] - aim[:, :, None])  # at distance 0
            f = focal[..., None]
            half_x, half_y = cx - keep['margin_px'], cy - keep['margin_px']
            shift = torch.zeros((n, k, 2), device=dev)
            if self.framing:
                # inside: |f (x - t) / (z + d)| <= half per axis; some t fits iff every pair fits: f (x_i - x_j) <=
                # half (z_i + z_j + 2 d)
                x, z = l0[..., :2], l0[..., 2:]
                half = torch.tensor([half_x, half_y], device=dev)
                pair = (f[..., None, None] * (x[:, :, :, None] - x[:, :, None]) / half - z[:, :, :, None] - z[:, :, None]) / 2
                distance = torch.maximum(pair.amax((2, 3, 4)), (1e-2 - l0[..., 2]).amax(-1)).clamp_min(lo)
                depth = z + distance[..., None, None]
                low = ((f[..., None] * x - half * depth) / f[..., None]).amax(2)  # (n, k, 2) feasible shift interval
                high = ((f[..., None] * x + half * depth) / f[..., None]).amin(2)
                side = (torch.rand((n, k, 2), generator=g, device=dev) < .5).float()
                shift = low + side * (high - low).clamp_min(0)
            else:
                distance = _uniform(lo, hi, (n, k), g, dev)
            local = l0 + torch.cat((-shift, distance[..., None]), -1)[:, :, None]
            depth = local[..., 2].clamp_min(1e-6)
            px = f * local[..., 0] / depth + cx
            py = f * local[..., 1] / depth + cy
            margin = torch.minimum(torch.minimum(px, self.width - 1 - px), torch.minimum(py, self.height - 1 - py))
            margin = torch.where(local[..., 2] > 1e-3, margin, torch.full_like(margin, -1e9))
            inside = (margin >= keep['margin_px'] - 1e-3).all(-1) & (distance <= hi)
            if self.framing:
                band_x, band_y = keep['edge_band'] * self.width, keep['edge_band'] * self.height
                near = (torch.minimum(px, self.width - 1 - px) <= band_x) | (torch.minimum(py, self.height - 1 - py) <= band_y)
                count = near.sum(-1)
                framed = inside & (count >= keep['edge_points'])
                score = torch.where(inside, count.float(), -distance)  # most points near an edge, else closest
            else:
                framed = inside
                score = margin.amin(-1)
            eye = aim + distance[..., None] * direction + rotation[..., 0] * shift[..., :1] + rotation[..., 1] * shift[..., 1:]
            passed = [framed]
            safe = torch.ones_like(framed)
            if self.keep_out is not None:
                rule = spec['keep_out']
                base = body_q[self.keep_out, :3].float()[:, None]  # (n, 1, 3)
                reach = (eye - base).norm(dim=-1) >= rule['radius_m']
                side = torch.ones_like(reach)
                if rule['side_m'] is not None:
                    towards = torch.nn.functional.normalize((base - centre[:, None])[..., :2], dim=-1)
                    side = ((eye - centre[:, None])[..., :2] * towards).sum(-1) <= -rule['side_m']
                passed += [reach, side]
                safe = reach & side
            else:
                passed += [torch.ones_like(framed)] * 2
            clear = torch.ones_like(framed)
            if self.occluders is not None:
                hidden = self.occluded_fraction(body_q, target_q, eye)
                clear = hidden <= spec['occlusion']['max_fraction']
                score = score - 10 * hidden
            passed.append(clear)
            valid = torch.stack(passed).all(0)
            # fallback: clear of the robot first, then little occlusion, then the framing score
            priority = 2 * safe.long() + clear.long()
            score = torch.where(priority == priority.amax(1, keepdim=True), score, torch.full_like(score, -math.inf))
            choice = torch.where(valid.any(1), valid.float().argmax(1), score.argmax(1))
            self._tried += mask.sum() * k
            self._accepted += (valid & mask[:, None]).sum()
            self._fallbacks += (~valid.any(1) & mask).sum()
            self._rejected += (~torch.stack(passed) & mask[None, :, None]).sum((1, 2))
        else:
            distance = _uniform(lo, hi, (n, k), g, dev)
            eye = aim + distance[..., None] * direction
            choice = torch.zeros(n, dtype=torch.long, device=dev)
        rows = torch.arange(n, device=dev)
        pose = torch.cat((eye[rows, choice], quat_from_matrix(rotation[rows, choice])), 1)
        fx = focal[rows, choice]
        intrinsics = torch.stack((fx, fx, torch.full_like(fx, cx), torch.full_like(fx, cy)), 1)
        mounts.copy_(torch.where(mask[:, None], pose, mounts))
        calibration.copy_(torch.where(mask[:, None], intrinsics, calibration))
