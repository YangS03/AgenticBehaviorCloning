"""First lateral slosh mode in the local frame of a nearly cylindrical cup."""
import math

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from ars.world.physics.core.particles.measures import ACTIVE


def advance_mode(slope, rate, gravity, radius, depth, drag, dt):
    # First antisymmetric mode of a circular tank: J1'(kR) = 0 (NASA SP-106, ch. 2).
    k = 1.84118 / radius
    restoring = k * math.tanh(k * depth)
    omega2 = restoring * max(-gravity[2], 0.)
    steps = max(1, math.ceil(dt * math.sqrt(omega2) * 8))
    h = dt / steps
    for _ in range(steps):
        rate = (rate + h * (restoring * gravity[:2] - omega2 * slope)) / (1 + drag*h)
        slope = slope + h*rate
    return slope, rate


@wp.kernel
def transport(u: wp.array2d(dtype=float), v: wp.array2d(dtype=float), vx: float, vy: float):
    y, x = wp.tid()
    n = float(u.shape[0])
    a = (2.*float(x) + 1.) / n - 1.
    b = (2.*float(y) + 1.) / n - 1.
    # Depth-integrated continuity for a planar disturbance, zero wall flux.
    weight = wp.max(0., 1. - a*a - b*b)
    u[y, x] += weight * vx
    v[y, x] += weight * vy


@wp.kernel
def release(ids: wp.array(dtype=int), pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
            x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), flags: wp.array(dtype=int),
            held: wp.array(dtype=int), region: wp.array(dtype=int)):
    j = wp.tid()
    i = ids[j]
    x[i] = pos[j]
    v[i] = vel[j]
    flags[i] = flags[i] | ACTIVE
    held[i] = 0
    region[i] = -1


class FilmMotion:
    def __init__(self, layer, pool, flags, spacing, initial, com, gravity):
        self.layer, self.flags, self.com = layer, flags, com
        self.gravity = gravity
        self.spacing = spacing
        self.quantum = np.rint(spacing**3 * 1e12).astype(np.int64)
        self.initial, self.pool = initial, pool
        self.held = wp.zeros(len(flags), dtype=int, device=flags.device)
        self.history = wp.zeros(8, dtype=wp.float64, device=flags.device)
        self.received = wp.zeros(1, dtype=wp.int64, device=flags.device)
        self.spilled = wp.zeros(1, dtype=wp.int64, device=flags.device)
        self.reset()

    def reset(self):
        self.history.zero_()
        self.received.zero_()
        self.spilled.zero_()
        self.held.zero_()
        start, end = self.pool
        count, self.residue = divmod(self.initial, int(self.quantum[start]))
        if count > end-start:
            raise ValueError('spill pool must cover the initial film volume')
        if count:
            self.held[start:start+count].fill_(1)

    def volumes(self):
        return self.held.numpy() * self.quantum

    def advance(self, state, dt):
        layer = self.layer
        p, s = layer.profile, layer._host_scalars
        pose = state.body_q.numpy()[layer.cavity.body]
        twist = state.body_qd.numpy()[layer.cavity.body]
        rotation = Rotation.from_quat(pose[3:])
        hist = self.history.numpy()
        accel = (twist[:3] - hist[4:7]) / dt if hist[7] else np.zeros(3)
        g = rotation.inv().apply(self.gravity - accel)
        held = self.held.numpy()
        volume = int(held @ self.quantum) + self.residue
        level, radius, _, _ = p.at_volume(volume * 1e-12)
        depth = max(level - p.floor, 1e-6)
        slope, rate = advance_mode(hist[:2], hist[2:4], g[[p.a1, p.a2, p.up]] * [1, 1, p.sign],
                                   radius, depth, layer.spec.drag_rate, dt)
        self.history.assign(np.r_[slope, rate, twist[:3], 1.])
        s[12:14] = slope
        amplitude = np.linalg.norm(slope)
        rise = p.r[-1]*amplitude
        capacity = round(np.interp(p.rim-rise, p.z, p.vol)*1e12)
        if volume > capacity and rise:
            volume -= self._spill(state, pose, twist, rotation, held, volume-capacity, slope, level, rise, abs(g[p.up]), dt)
        s[0] = volume * 1e-12
        s[8:12] = p.at_volume(volume * 1e-12)
        return rate * (radius**2 / (2*depth))

    def _spill(self, state, pose, twist, rotation, held, excess, slope, level, rise, normal_g, dt):
        p = self.layer.profile
        ids = np.flatnonzero(held)
        cumulative = np.cumsum(self.quantum[ids])
        count = np.searchsorted(cumulative, excess, side='right')
        if not count:
            return 0
        width = math.acos(np.clip((p.rim-level)/rise, -1., 1.))
        # Space neighbouring parcels by a diameter, using successive downstream rows.
        particle_size = self.spacing[ids[:count]].max()
        lanes = max(1, int(2*width*p.r[-1] / particle_size))
        speed = math.sqrt(2*normal_g*max(0., level + rise - p.rim))
        count = min(count, lanes * (1 + int(speed*dt / particle_size)))
        dq = int(cumulative[count-1])
        ids = ids[:count]
        spacing = self.spacing[ids]
        j = np.arange(count)
        angle = math.atan2(slope[1], slope[0]) + width*(2*((j % lanes)+.5)/min(count, lanes)-1)
        outward = np.zeros((count, 3))
        outward[:, p.a1], outward[:, p.a2] = np.cos(angle), np.sin(angle)
        local = outward * (p.r[-1] + self.layer.cavity.min_wall_m + (1+j//lanes)*spacing)[:, None]
        local[:, p.a1] += p.c1[-1]
        local[:, p.a2] += p.c2[-1]
        local[:, p.up] = (p.rim + spacing)*p.sign
        position = pose[:3] + rotation.apply(local)
        velocity = twist[:3] + np.cross(twist[3:], rotation.apply(local-self.com)) + speed*rotation.apply(outward)
        device = self.layer.device
        wp.launch(release, count, [wp.array(ids, dtype=int, device=device),
                  wp.array(position, dtype=wp.vec3, device=device), wp.array(velocity, dtype=wp.vec3, device=device),
                  state.particle_q, state.particle_qd, self.flags, self.held, self.region], device=device)
        self.spilled.assign(self.spilled.numpy() + dq)
        return dq
