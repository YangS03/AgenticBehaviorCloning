"""Atmospheric water phase change at the control boundary."""
import numpy as np
import warp as wp

from ars.world.physics.core.particles.lifecycle import ACTIVE, PARK_Z

LATENT_HEAT_J_KG = 2_257_000.0  # Saturated steam table at 100 C (see example README).


def transfer(positions, active, remaining, temperature, spacing, spec, density, dt, carry):
    """Return ledger debits and fractional nL carried into the next control step."""
    loss = np.zeros_like(remaining)
    ids = np.flatnonzero(active & (remaining > 0))
    hot = ids[temperature[ids] >= 100.]
    if len(hot):
        budget = spec.heat_w * dt * 1e12 / (density * LATENT_HEAT_J_KG) + carry[0]
        before = remaining[hot].cumsum() - remaining[hot]
        loss[hot] = np.clip(int(budget) - before, 0, remaining[hot])
        carry[0] = budget % 1 if budget < remaining[hot].sum() else 0.
    if len(ids) and spec.surface_m_s:
        cells = np.floor(positions[ids, :2] / spacing).astype(np.int64)
        order = np.lexsort((-positions[ids, 2], cells[:, 1], cells[:, 0]))
        first = np.r_[True, np.any(np.diff(cells[order], axis=0), axis=1)]
        top = ids[order[first]]
        cool = top[temperature[top] < 100.]
        budget = spec.surface_m_s * spacing**2 * dt * 1e12 + carry[1 + cool]
        loss[cool] = np.minimum(budget.astype(np.int64), remaining[cool])
        carry[1 + cool] = np.where(loss[cool] == remaining[cool], 0., budget % 1)
    return loss


@wp.kernel
def _credit(start: int, entity: int, loss: wp.array(dtype=wp.int64), rem: wp.array(dtype=wp.int64),
            vapor: wp.array(dtype=wp.int64), flags: wp.array(dtype=int),
            x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3)):
    j = wp.tid()
    i = start + j
    amount = loss[j]
    if amount > wp.int64(0):
        rem[i] -= amount
        wp.atomic_add(vapor, entity, amount)
        if rem[i] == wp.int64(0):
            flags[i] = flags[i] & (~ACTIVE)
            x[i] = wp.vec3(0., 0., PARK_Z)
            v[i] = wp.vec3(0.)


class WaterPhaseChange:
    def __init__(self, ledger, entity):
        self.ledger = ledger
        self.entity = entity
        _, self.start, end = ledger.spans[entity]
        self.spec = ledger.entities[entity].phase_change
        count = end - self.start
        self.temperature_c = wp.full(count, self.spec.temperature_c, dtype=float, device=ledger.device)
        self.temperature_k = None
        self.carry = wp.zeros(count + 1, dtype=wp.float64, device=ledger.device)

    def bind_fields(self, name, effects):
        self.temperature_k = next((field for effect in effects
                                   if (field := effect.particle_field(name, 'temperature_k')) is not None), None)

    def step(self, state, dt):
        ledger = self.ledger
        span = slice(self.start, self.start + len(self.temperature_c))
        carry = self.carry.numpy()
        temperature = self.temperature_c.numpy() if self.temperature_k is None else self.temperature_k - 273.15
        loss = transfer(state.particle_q.numpy()[span], (ledger.model.particle_flags.numpy()[span] & ACTIVE) != 0,
                        ledger.rem_q.numpy()[span], temperature, ledger.entity_spacings[self.entity],
                        self.spec, ledger.entity_kinds[self.entity].density, dt, carry)
        self.carry.assign(carry)
        wp.launch(_credit, len(loss), [self.start, self.entity, wp.array(loss, device=ledger.device),
                  ledger.rem_q, ledger.evaporated_q, ledger.model.particle_flags, state.particle_q,
                  state.particle_qd], device=ledger.device)

    @property
    def vapor_mass_kg(self):
        units = int(self.ledger.evaporated_q.numpy()[self.entity])
        return units * 1e-12 * self.ledger.entity_kinds[self.entity].density

    def reset(self):
        self.temperature_c.fill_(self.spec.temperature_c)
        self.carry.zero_()

    def checkpoint_arrays(self):
        return {'temperature_c': self.temperature_c, 'fractional_nl': self.carry}
