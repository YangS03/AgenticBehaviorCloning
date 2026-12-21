# SPDX-License-Identifier: Apache-2.0
"""OneWay with the cloth's net contact force fed back to the rigid bodies (scene field ``cloth_coupling: "net_force"``).

Each substep runs the OneWay order unchanged (rigid step, collision, particle solve with the bodies as prescribed
obstacles) and then reads the cloth's contact force on every body from momentum:

    F_cloth = sum_i m_i (v_i' - v_i) / dt - M g - sum_i f_ext,i      (over the dynamic particles of the world)

Internal forces (stretch, bending, self contact, material damping) cancel in the sum, so F_cloth is the total contact
force that the particle step applied to the cloth, consistent with the truncated update of NeDO. It is split over the
contacted shapes (static shapes included) in proportion to their normal load in the solver's CONTACT_F rows; a body
gets -share * F_cloth at its load-weighted contact point (torque about its COM). Only this net force is fed back, not
the per-row law forces: the squeeze pair of a pinch carries hundreds of newtons the learned update never applied
(NeDO), and feeding it pushes the fingers open. The readout of substep k goes into ``State.body_f`` at substep k+1,
under-relaxed: fed = relax * load + (1 - relax) * fed, the array of a held WrenchFeed (pairing one_way_mujoco).

Measured on a towel crest pinch with servo-driven fingers: relax 0.05 holds and
lifts the towel with finger load / towel weight 0.98-1.03; relax 1 lets 2 vertices through a finger.
Limits: the fingers do not feel the squeeze (grip force = what the servo commands); light free bodies on cloth need a
proxy (virtual inertia) coupling; particles held by fixed sets are refused at scene load because their reaction would
be attributed to the contacts. Device kernels only, no host reads, so the step stays graph-capturable.
"""
import warp as wp

import newton

from ars.base.contracts.physics.coupling import ONE_WAY_MUJOCO
from ars.world.physics.coupling.wrench_feed import WrenchFeed
from ars.world.physics.coupling.one_way.coupling import OneWay

_DYNAMIC = wp.constant(int(newton.ParticleFlags.ACTIVE))
_KINEMATIC = wp.constant(int(newton.ParticleFlags.KINEMATIC))


@wp.kernel
def cloth_contact_force(qd_new: wp.array(dtype=wp.vec3), qd_old: wp.array(dtype=wp.vec3),
                        mass: wp.array(dtype=float), inv_mass: wp.array(dtype=float),
                        flags: wp.array(dtype=wp.int32), external: wp.array(dtype=wp.vec3),
                        gravity: wp.array(dtype=wp.vec3), dt: float, total: wp.array(dtype=wp.vec3)):
    """total[0] += m (v' - v) / dt - m g - f_ext over the dynamic particles: the contact force on the cloth."""
    i = wp.tid()
    f = flags[i]
    if (f & _DYNAMIC) == 0 or (f & _KINEMATIC) != 0 or inv_mass[i] == 0.0:
        return
    m = mass[i]
    wp.atomic_add(total, 0, m * (qd_new[i] - qd_old[i]) / dt - m * gravity[0] - external[i])


@wp.kernel
def contact_loads(count: wp.array(dtype=wp.int32), capacity: int, offset: int,
                  contact_f: wp.array(dtype=wp.spatial_vector), normal: wp.array(dtype=wp.vec3),
                  shape: wp.array(dtype=int), shape_body: wp.array(dtype=wp.int32),
                  indices: wp.array(dtype=wp.vec3i), bary: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.vec3),
                  world_load: wp.array(dtype=float), body_load: wp.array(dtype=float),
                  body_point: wp.array(dtype=wp.vec3)):
    """Normal load of each soft contact row (from CONTACT_F, force on the shape), summed per world and per body; the
    body sum is also weighted by the contact point (particle side)."""
    i = wp.tid()
    if i >= wp.min(count[0], capacity):
        return
    n = normal[i]
    load = wp.max(-wp.dot(wp.spatial_top(contact_f[offset + i]), n), 0.0)
    if load <= 0.0:
        return
    wp.atomic_add(world_load, 0, load)
    body = shape_body[shape[i]]
    if body < 0:
        return
    c = indices[i]
    w = bary[i]
    x = q[c[0]]
    if c[1] >= 0:
        x = w[0] * q[c[0]] + w[1] * q[c[1]] + w[2] * q[c[2]]
    wp.atomic_add(body_load, body, load)
    wp.atomic_add(body_point, body, load * x)


@wp.kernel
def body_net_force(world_load: wp.array(dtype=float), body_load: wp.array(dtype=float),
                   body_point: wp.array(dtype=wp.vec3), total: wp.array(dtype=wp.vec3),
                   body_q: wp.array(dtype=wp.transform), body_com: wp.array(dtype=wp.vec3), relax: float,
                   load: wp.array(dtype=wp.spatial_vector), pending: wp.array(dtype=wp.spatial_vector)):
    """Per body: its share of the reaction to the cloth's contact force (force, torque about the COM; world frame),
    and the under-relaxed wrench fed on the next substep."""
    b = wp.tid()
    wrench = wp.spatial_vector()
    own = body_load[b]
    if own > 0.0 and world_load[0] > 0.0:
        force = -(own / world_load[0]) * total[0]
        centre = wp.transform_point(body_q[b], body_com[b])
        wrench = wp.spatial_vector(force, wp.cross(body_point[b] / own - centre, force))
    load[b] = wrench
    pending[b] = relax * wrench + (1.0 - relax) * pending[b]


class NetForceOneWay(OneWay):
    """OneWay plus the lagged, under-relaxed net-force feed of the module docstring."""

    def __init__(self, model, rigid, soft, collision, relax):
        super().__init__(model, rigid, soft, collision)
        if model.world_count != 1:
            raise ValueError("cloth_coupling 'net_force' runs single-world scenes only")
        kind = soft.ObservableKind.CONTACT_F
        if kind not in soft.supported_observables:
            raise ValueError(f"cloth_coupling 'net_force' needs CONTACT_F from {type(soft).__name__}")
        self.relax = float(relax)
        self.contact_observables = soft.observables([kind], contacts=self.contacts)
        device = model.device
        self._qd = wp.zeros_like(model.particle_qd)
        self._total = wp.zeros(1, dtype=wp.vec3, device=device)
        self._world_load = wp.zeros(1, dtype=float, device=device)
        self._body_load = wp.zeros(model.body_count, dtype=float, device=device)
        self._body_point = wp.zeros(model.body_count, dtype=wp.vec3, device=device)
        # Readout of the last substep (cloth contact wrench on each body) and the wrench fed on the next one.
        self.load = wp.zeros(model.body_count, dtype=wp.spatial_vector, device=device)
        self.feed = WrenchFeed(model, ONE_WAY_MUJOCO)

    def step(self, state_in, state_out, control, contacts, dt):
        model, c = self.model, self.contacts
        self.feed.stage(state_in, dt)
        wp.copy(self._qd, state_in.particle_qd)
        super().step(state_in, state_out, control, contacts, dt)
        for array in (self._total, self._world_load, self._body_load, self._body_point):
            array.zero_()
        wp.launch(cloth_contact_force, dim=model.particle_count, inputs=[
            state_out.particle_qd, self._qd, model.particle_mass, model.particle_inv_mass, model.particle_flags,
            state_in.particle_f, model.gravity, float(dt)], outputs=[self._total], device=model.device)
        wp.launch(contact_loads, dim=c.soft_contact_max, inputs=[
            c.soft_contact_count, c.soft_contact_max, c.rigid_contact_max, self.contact_observables.contact_f,
            c.soft_contact_normal, c.soft_contact_shape, model.shape_body, c.soft_contact_indices,
            c.soft_contact_barycentric, state_out.particle_q],
            outputs=[self._world_load, self._body_load, self._body_point], device=model.device)
        wp.launch(body_net_force, dim=model.body_count, inputs=[
            self._world_load, self._body_load, self._body_point, self._total, state_out.body_q, model.body_com,
            self.relax], outputs=[self.load, self.feed.array], device=model.device)

    def reset(self, state):
        super().reset(state)
        self.load.zero_()
        self.feed.reset()

    def cloth_loads(self):
        """Execution.diagnostics()['cloth_coupling']: per body label the cloth wrench read in the last substep ('load')
        and the wrench fed on the next one ('fed'); world frame, [force N, torque about the COM N m]. Bodies without
        either are left out."""
        names = list(self.model.body_label)
        load, fed = self.load.numpy(), self.feed.array.numpy()
        return dict(mode='net_force', relax=self.relax, frame='world', torque_reference='body_com',
                    bodies={names[b]: dict(load=[float(v) for v in load[b]], fed=[float(v) for v in fed[b]])
                            for b in range(len(names)) if load[b].any() or fed[b].any()})
