"""Frictionless swept-sphere exchange between liquid and solid particle spans."""
import numpy as np
import warp as wp
from newton import ParticleFlags

ACTIVE = wp.constant(int(ParticleFlags.ACTIVE))


@wp.kernel
def swept_bounds(ids: wp.array(dtype=int), old: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3),
                 radii: wp.array(dtype=float), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    j = ids[k]
    r = wp.vec3(radii[j])
    lo[k] = wp.min(old[j], q[j]) - r
    hi[k] = wp.max(old[j], q[j]) + r


@wp.kernel
def first_contact(tree: wp.uint64, liquids: wp.array(dtype=int), solids: wp.array(dtype=int),
                  old: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                  dt: float, flags: wp.array(dtype=int), radius: wp.array(dtype=float), hit: wp.array(dtype=int),
                  normal: wp.array(dtype=wp.vec3)):
    k = wp.tid()
    i = liquids[k]
    hit[k] = -1
    if (flags[i] & ACTIVE) == 0:
        return
    # Backtrace from the emitted position as a slot may have started the step parked.
    start = q[i] - dt * v[i]
    r = wp.vec3(radius[i])
    candidates = wp.bvh_query_aabb(tree, wp.min(start, q[i]) - r, wp.max(start, q[i]) + r)
    best = float(2.)
    nearest = float(1.e30)
    chosen = int(-1)
    n = wp.vec3()
    index = int(0)
    while wp.bvh_query_next(candidates, index):
        j = solids[index]
        if (flags[j] & ACTIVE) == 0:
            continue
        p = start - old[j]
        end = q[i] - q[j]
        delta = end - p
        distance = radius[i] + radius[j]
        c = wp.dot(p, p) - distance * distance
        t = float(0.)
        if c > 0.:
            b = wp.dot(p, delta)
            disc = b*b - wp.dot(delta, delta)*c
            if b >= 0. or disc < 0.:
                continue
            t = c / (-b + wp.sqrt(disc))
            if t > 1.:
                continue
        d = wp.length_sq(p)
        if t < best or (t == best and (d < nearest or (d == nearest and j < chosen))):
            best = t
            nearest = d
            chosen = j
            n = wp.normalize(p + t * delta)
            if wp.length_sq(n) == 0.:
                n = -wp.normalize(delta)
    if chosen >= 0:
        hit[k] = chosen
        normal[k] = n


@wp.func
def weight(p: wp.vec3, center: wp.vec3, reach: float, flag: int):
    if (flag & ACTIVE) == 0:
        return 0.
    u = wp.max(0., 1. - wp.length_sq(p - center) / (reach * reach))
    return u*u


@wp.kernel
def patch(tree: wp.uint64, solids: wp.array(dtype=int), hit: wp.array(dtype=int), q: wp.array(dtype=wp.vec3),
          radius: wp.array(dtype=float), normal: wp.array(dtype=wp.vec3), totals: wp.array(dtype=float),
          degree: wp.array(dtype=int), flags: wp.array(dtype=int)):
    k = wp.tid()
    j = hit[k]
    if j < 0:
        return
    center = q[j]
    reach = 4. * radius[j]
    query = wp.bvh_query_aabb(tree, center - wp.vec3(reach), center + wp.vec3(reach))
    index = int(0)
    total = float(0.)
    offset = wp.vec3()
    while wp.bvh_query_next(query, index):
        m = solids[index]
        w = weight(q[m], center, reach, flags[m])
        if w > 0.:
            wp.atomic_add(degree, m, 1)
            total += w
            offset += w * (center - q[m])
    # Smooth the normal of a sampled surface over neighbouring solid material.
    if wp.dot(offset, normal[k]) > 0. and wp.length(offset) > .01 * total * radius[j]:
        normal[k] = wp.normalize(offset)
    totals[k] = total


@wp.kernel
def exchange(tree: wp.uint64, solids: wp.array(dtype=int), liquids: wp.array(dtype=int), hit: wp.array(dtype=int),
             normal: wp.array(dtype=wp.vec3), totals: wp.array(dtype=float), degree: wp.array(dtype=int),
             mass: wp.array(dtype=float), radius: wp.array(dtype=float), q: wp.array(dtype=wp.vec3),
             v: wp.array(dtype=wp.vec3), reaction: wp.array(dtype=wp.vec3d), shift: wp.array(dtype=wp.vec3d),
             flags: wp.array(dtype=int)):
    k = wp.tid()
    j = hit[k]
    if j < 0:
        return
    i = liquids[k]
    n = normal[k]
    center = q[j]
    reach = 4. * radius[j]
    lo = center - wp.vec3(reach)
    hi = center + wp.vec3(reach)
    query = wp.bvh_query_aabb(tree, lo, hi)
    index = int(0)
    inv_mass = 1. / mass[i]
    velocity = wp.vec3()
    while wp.bvh_query_next(query, index):
        m = solids[index]
        w = weight(q[m], center, reach, flags[m]) / totals[k]
        velocity += w * v[m]
        inv_mass += w*w * float(degree[m]) / mass[m]
    impulse = wp.max(0., wp.dot(velocity - v[i], n)) / inv_mass * n
    correction = wp.max(0., radius[i] + radius[j] - wp.dot(q[i] - center, n)) / inv_mass * n
    v[i] += impulse / mass[i]
    q[i] += correction / mass[i]
    query = wp.bvh_query_aabb(tree, lo, hi)
    while wp.bvh_query_next(query, index):
        m = solids[index]
        w = weight(q[m], center, reach, flags[m]) / totals[k]
        wp.atomic_sub(reaction, m, wp.vec3d(w * impulse))
        wp.atomic_sub(shift, m, wp.vec3d(w * correction))


@wp.kernel
def receive(solids: wp.array(dtype=int), mass: wp.array(dtype=float), q: wp.array(dtype=wp.vec3),
            v: wp.array(dtype=wp.vec3), reaction: wp.array(dtype=wp.vec3d), shift: wp.array(dtype=wp.vec3d)):
    j = solids[wp.tid()]
    q[j] += wp.vec3(shift[j]) / mass[j]
    v[j] += wp.vec3(reaction[j]) / mass[j]


class BoundaryExchange:
    def __init__(self, model, stages):
        self.model = model
        def indices(name):
            spans = next(stage.spans for solver, stage, _ in stages if solver == name)
            return wp.array(np.concatenate([np.arange(a, b) for a, b in spans]), dtype=int, device=model.device)
        self.liquids, self.solids = indices('pbf'), indices('mpm')
        def buffer(n, dtype):
            return wp.zeros(n, dtype=dtype, device=model.device)
        self.lo, self.hi = (buffer(len(self.solids), wp.vec3) for _ in range(2))
        self.bounds(model.particle_q, model.particle_q)
        self.tree = wp.Bvh(self.lo, self.hi)
        self.hit = buffer(len(self.liquids), int)
        self.normal = buffer(len(self.liquids), wp.vec3)
        self.totals = buffer(len(self.liquids), float)
        self.degree = buffer(model.particle_count, int)
        self.reaction, self.shift = (buffer(model.particle_count, wp.vec3d) for _ in range(2))

    def bounds(self, old, q):
        wp.launch(swept_bounds, len(self.solids), [self.solids, old, q, self.model.particle_radius,
                  self.lo, self.hi], device=self.model.device)

    def step(self, previous, state, dt):
        model = self.model
        q, v = state.particle_q, state.particle_qd
        self.bounds(previous.particle_q, q)
        self.tree.refit()
        for scratch in (self.degree, self.reaction, self.shift):
            scratch.zero_()
        wp.launch(first_contact, len(self.liquids), [self.tree.id, self.liquids, self.solids, previous.particle_q,
                  q, v, dt, model.particle_flags, model.particle_radius, self.hit, self.normal],
                  device=model.device)
        wp.launch(patch, len(self.liquids), [self.tree.id, self.solids, self.hit, q, model.particle_radius,
                  self.normal, self.totals, self.degree, model.particle_flags], device=model.device)
        wp.launch(exchange, len(self.liquids), [self.tree.id, self.solids, self.liquids, self.hit, self.normal,
                  self.totals, self.degree, model.particle_mass,
                  model.particle_radius, q, v, self.reaction, self.shift, model.particle_flags], device=model.device)
        wp.launch(receive, len(self.solids), [self.solids, model.particle_mass, q, v, self.reaction, self.shift],
                  device=model.device)
