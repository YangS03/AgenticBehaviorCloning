"""Finite particle reservoirs. Each slot is released once, preserving MPM history."""
import math

import newton
import warp as wp

from ars.base.contracts.scene.rules import resolve
from .emitter_ledger import ledger
from .seeding import recipe

ACTIVE = wp.constant(int(newton.ParticleFlags.ACTIVE))


@wp.kernel
def release(q: wp.array(dtype=float), left: int, right: int, closed: float, full: float, rates: wp.array(dtype=float),
            poses: wp.array(dtype=wp.transform), twists: wp.array(dtype=wp.spatial_vector),
            com: wp.array(dtype=wp.vec3), body: int, nozzle: wp.array(dtype=wp.transform), disk: wp.array(dtype=wp.vec3),
            drop: wp.array(dtype=wp.vec3), radius: float, convergence: float, granular: bool,
            spacing: float, slots_per_ml: wp.float64, water: bool, dt: wp.float64, meter: wp.array(dtype=wp.float64), cursor: wp.array(dtype=wp.int64),
            flags: wp.array(dtype=int), x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), start: int):
    flow = rates[0]
    local = nozzle[0]
    n = int(cursor[0])
    if n == flags.shape[0]:
        meter[1] = wp.float64(0.)
        return
    if left >= 0:
        travel = q[left]
        if right >= 0:
            travel = .5*(travel+q[right])
        flow = flow*wp.clamp((travel-closed)/(full-closed), 0., 1.)
    meter[1] = wp.float64(flow)
    # Fractional particle credit. Offset each parcel by its flight during this substep.
    rate = wp.float64(flow)*slots_per_ml
    credit = meter[0]+rate*dt
    pose = local
    if body >= 0:
        pose = poses[body]*local
    speed = float(rate)*spacing/float(disk.shape[0])
    if granular:
        speed = flow*1.e-6/(wp.pi*radius*radius)
    count = int(wp.min(credit+wp.float64(1.e-12), wp.float64(flags.shape[0]-n)))
    dripping = water and speed < .1
    if dripping and count < flags.shape[0]-n:
        # A pendant drop detaches as a compact cluster once it reaches its release volume.
        count -= count % drop.shape[0]
    for k in range(count):
        credit = wp.max(wp.float64(0.), credit-wp.float64(1.))
        rng = wp.rand_init(173, n)
        azimuth = 2.*wp.pi*wp.frac(float(n)*.618033989 + wp.randf(rng)*.07)
        r = radius*wp.sqrt(wp.randf(rng))
        outlet = wp.vec3(r*wp.cos(azimuth), r*wp.sin(azimuth), 0.)
        jet = wp.vec3(0., 0., -speed)
        age = float(credit/rate)
        if granular:
            jet -= (convergence*speed/radius)*outlet
        if water:
            # Stagger a close-packed water jet without overlapping neighbouring births.
            slot = n % disk.shape[0]
            outlet = disk[slot] + (.03*spacing/radius)*outlet
            phase = float(n)/float(disk.shape[0])
            jet += speed*wp.vec3(.017*wp.sin(.19*phase), .013*wp.cos(.27*phase), .025*wp.sin(.31*phase))
            jet -= 3.0*speed*outlet
            if dripping:
                in_drop = k % drop.shape[0]
                outlet = drop[in_drop]
                pending = wp.min(drop.shape[0]-1-in_drop, count-1-k)
                age = float(wp.max(wp.float64(0.), credit-wp.float64(pending))/rate)
        p = outlet + jet*age
        flags[n] = ACTIVE
        x[start+n] = wp.transform_point(pose, p)
        velocity = wp.transform_vector(pose, jet)
        if body >= 0:
            arm = x[start+n]-wp.transform_point(poses[body], com[body])
            velocity += wp.spatial_top(twists[body])+wp.cross(wp.spatial_bottom(twists[body]), arm)
        v[start+n] = velocity
        n += 1
    cursor[0] = wp.int64(n)
    meter[0] = credit


@wp.kernel
def mark(x: wp.array(dtype=wp.vec3), start: int, cursor: wp.array(dtype=wp.int64), poses: wp.array(dtype=wp.transform),
         body: int, lo: wp.vec3, hi: wp.vec3, sink: bool, flags: wp.array(dtype=int), hits: wp.array(dtype=int)):
    i = wp.tid()
    if wp.int64(i) >= cursor[0] or hits[i] or (flags[i] & ACTIVE) == 0:
        return
    p = x[start+i]
    if body >= 0:
        p = wp.transform_point(wp.transform_inverse(poses[body]), p)
    if p[0] >= lo[0] and p[1] >= lo[1] and p[2] >= lo[2] and p[0] <= hi[0] and p[1] <= hi[1] and p[2] <= hi[2]:
        hits[i] = 1
        if sink:
            flags[i] = flags[i] & ~ACTIVE
            x[start+i] = wp.vec3(0., 0., -50.)


def lattice(radius, spacing):
    r = math.floor(radius/spacing)
    return [(i*spacing, j*spacing, 0.) for i in range(-r, r+1) for j in range(-r, r+1)
            if math.hypot(i, j)*spacing <= radius]


def droplet(count, spacing):
    """Compact close-packed cluster with the volume of one disk at dripping rates."""
    r = math.ceil(count**(1./3.))
    axis = range(-r, r+1)
    points = [(x, y, z) for x in axis for y in axis for z in axis if (x+y+z)%2 == 0]
    points.sort(key=lambda p: sum(a*a for a in p))
    top = max(z for _, _, z in points[:count])
    s = 1.14*spacing/math.sqrt(2.)  # FCC nearest-neighbour distance with PBF density headroom
    return [(x*s, y*s, (z-top)*s) for x, y, z in points[:count]]


class Reservoir:
    def __init__(self, model, entity, start, end):
        self.start = start
        self.device = model.device
        self.com = model.body_com
        kind, self.spacing, _ = recipe(entity)
        self.water = kind.name == "water"
        self.density = kind.density
        if kind.phase not in ('liquid', 'granular'):
            raise ValueError('emitter requires a liquid or granular material')
        e = entity.fill.emitter
        self.granular = kind.phase == 'granular'
        self.radius = e.radius_m
        self.convergence = math.tan(math.radians(e.granular_spout_half_angle_deg))
        self.body = resolve(model.body_label, e.body) if e.body else -1
        self.nozzle = wp.array([wp.transform(wp.vec3(*e.pos), wp.quat(*e.quaternion))], dtype=wp.transform, device=self.device)
        self.flow = wp.array([e.flow_ml_s or 0.], dtype=float, device=self.device)
        self.disk = wp.array(lattice(e.radius_m, self.spacing), dtype=wp.vec3, device=self.device)
        self.drop = wp.array(droplet(len(self.disk), self.spacing), dtype=wp.vec3, device=self.device) if self.water else self.disk
        joints = [int(model.joint_q_start.numpy()[resolve(model.joint_label, j)]) for j in e.joints]
        self.control = [*(joints+[-1, -1])[:2], float(e.closed), float(e.full), self.flow]
        self.flags = model.particle_flags[start:end]
        self.meter = wp.zeros(2, dtype=wp.float64, device=self.device)
        self.cursor = wp.zeros(1, dtype=wp.int64, device=self.device)
        self.arrays = dict(flags=self.flags, meter=self.meter, cursor=self.cursor)
        self.sink = e.sink_at_target
        self.target = e.target
        if self.target:
            self.frame = resolve(model.body_label, e.target_body) if e.target_body else -1
            self.hits = wp.zeros(end-start, dtype=int, device=self.device)
            self.arrays['hits'] = self.hits

    def reset(self):
        for array in self.arrays.values():
            array.zero_()

    def step(self, source, rigid, poses, dt):
        wp.launch(release, 1, [rigid.joint_q, *self.control, poses, rigid.body_qd, self.com, self.body,
                  self.nozzle, self.disk, self.drop, self.radius, self.convergence, self.granular,
                  self.spacing, 1.e-6/self.spacing**3, self.water, dt,
                  self.meter, self.cursor, self.flags, source.particle_q, source.particle_qd, self.start], device=self.device)

    def measure(self, x, poses):
        if self.target:
            wp.launch(mark, len(self.flags), [x, self.start, self.cursor, poses, self.frame,
                      *(wp.vec3(*p) for p in self.target), self.sink, self.flags, self.hits], device=self.device)

    def emitted_count(self):
        """Particles of the span released so far (a prefix of the span)."""
        return int(self.cursor.numpy()[0])

    def readout(self, emitted=None, active=None, active_nl=None):
        if emitted is None:
            emitted = self.emitted_count()
        ml = self.spacing**3*1.e6
        hits = self.hits.numpy().sum() if self.target else 0
        result = ledger(len(self.flags), emitted, emitted if active is None else active,
                        self.spacing, self.density, active_nl)
        result.update(emitted_ml=float(emitted)*ml, remaining_ml=(len(self.flags)-int(emitted))*ml,
                      flow_ml_s=float(self.meter.numpy()[1]))
        if self.target:
            result['target_ml'] = int(hits)*ml
        return result
