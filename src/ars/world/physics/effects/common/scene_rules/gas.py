"""Passive drift-diffusion tracers with swept box contact."""
import math

import newton
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import Effect, GAS
from ars.base.sim.checkpoint.composer import ArrayProvider


@wp.func
def slide(p: wp.vec3, delta: wp.vec3, half: wp.vec3, radial: wp.vec3):
    enter = float(-1.e20)
    leave = float(1.e20)
    axis = int(0)
    for k in range(3):
        if wp.abs(delta[k]) < 1.e-12:
            if wp.abs(p[k]) > half[k]:
                return p + delta
        else:
            a = (-half[k] - p[k]) / delta[k]
            b = (half[k] - p[k]) / delta[k]
            if wp.min(a, b) > enter:
                enter = wp.min(a, b)
                axis = k
            leave = wp.min(leave, wp.max(a, b))
    if enter > leave or leave < 0. or enter > 1.:
        return p + delta
    # A moving collider may have swept over the previous point.
    if enter < 0.:
        gap = half - wp.vec3(wp.abs(p[0]), wp.abs(p[1]), wp.abs(p[2]))
        axis = int(wp.argmin(gap))
    sign = wp.where(p[axis] < 0., -1., 1.)
    tangent = radial
    tangent[axis] = 0.
    q = p + delta + wp.normalize(tangent) * wp.abs(delta[axis]) * (1. - wp.max(0., enter))
    q[axis] = sign * (half[axis] + 1.e-6)
    return q


@wp.kernel
def advance(pos: wp.array(dtype=wp.vec3), first: int, previous: int,
            frame: int, time: float, dt: float, rate: float, source: wp.vec3,
            velocity: wp.vec3, diffusion: float, boxes: wp.array(dtype=int),
            body: wp.array(dtype=int), local: wp.array(dtype=wp.transform),
            half: wp.array(dtype=wp.vec3), poses: wp.array(dtype=wp.transform)):
    particle = first + wp.tid()  # serial numbers start at one
    slot = (particle - 1) % pos.shape[0]
    p = pos[slot]
    h = dt
    if particle > previous:
        p = source
        h = wp.max(0., time - float(particle) / rate)
    rng = wp.rand_init(particle, frame)
    noise = wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng))
    q = p + velocity * h + wp.sqrt(2. * diffusion * h) * noise
    theta = wp.randf(wp.rand_init(particle)) * 6.2831853
    outward = wp.vec3(wp.cos(theta), wp.sin(theta), 0.)
    for j in range(boxes.shape[0]):
        i = boxes[j]
        pose = local[i]
        if body[i] >= 0:
            pose = poses[body[i]] * pose
        inv = wp.transform_inverse(pose)
        a = wp.transform_point(inv, p)
        b = wp.transform_point(inv, q)
        q = wp.transform_point(pose, slide(a, b-a, half[i], wp.transform_vector(inv, outward)))
    pos[slot] = q


class GasCheckpoint(ArrayProvider):
    namespace = 'gas'
    version = 'ars.gas.v1'

    def __init__(self, gas):
        self.gas = gas

    def arrays(self):
        return [('gas.positions', self.gas.pos), ('gas.frame', self.gas.frame)]


class GasParticles(Effect):
    info = GAS

    def __init__(self, execution):
        self.spec = s = execution.config.gas
        self.hz = execution.config.control_hz
        self.model = m = execution.model
        box = m.shape_type.numpy() == int(newton.GeoType.BOX)
        collides = m.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)
        self.boxes = wp.array(np.flatnonzero(box & (collides != 0)), dtype=int, device=m.device)
        self.pos = wp.zeros(math.ceil(s.rate_hz * s.lifetime_s) + 1, dtype=wp.vec3, device=m.device)
        self.frame = np.zeros(1, dtype=np.int64)

    def counts(self):
        t = int(self.frame[0]) / self.hz
        rate = self.spec.rate_hz
        return math.floor(t * rate + 1.e-10), max(0, math.floor((t - self.spec.lifetime_s) * rate + 1.e-10))

    def after_control(self, state, dt):
        previous, _ = self.counts()
        self.frame[0] += 1
        total, expired = self.counts()
        s, m = self.spec, self.model
        if total > expired:
            velocity = wp.vec3(*s.drift_m_s) + wp.vec3(0., 0., s.rise_m_s)
            wp.launch(advance, total-expired, [self.pos, expired+1, previous, int(self.frame[0]),
                      self.frame[0]/self.hz, dt, s.rate_hz, wp.vec3(*s.position), velocity,
                      s.diffusion_m2_s, self.boxes, m.shape_body, m.shape_transform, m.shape_scale,
                      state.body_q], device=m.device)

    def cloud_splats(self):
        total, expired = self.counts()
        ids = np.arange(expired+1, total+1)
        age = self.frame[0]/self.hz - ids/self.spec.rate_hz
        return (self.pos.numpy()[(ids-1) % len(self.pos)], self.spec.radius_m,
                np.clip(1.-age/self.spec.lifetime_s, 0., 1.), self.spec.color)

    def snapshot(self):
        total, expired = self.counts()
        xyz, _, _, _ = self.cloud_splats()
        return dict(gas=dict(emitted=total, expired=expired, live=total-expired, lifetime_s=self.spec.lifetime_s,
                             max_z_m=float(xyz[:, 2].max()) if len(xyz) else None))

    def invariants(self, state):
        """EFF-02: every puff emitted is live or expired."""
        total, expired = self.counts()
        return dict(ledger=[dict(quantity='gas puffs', unit='count', initial=0, sources=int(total), sinks=int(expired),
                                 parts=dict(live=int(total-expired)), tol_abs=0)])

    def checkpoint(self, execution, providers):
        return GasCheckpoint(self)

    def reset(self, states):
        self.pos.zero_()
        self.frame.fill(0)
