"""Reversible whole-parcel transfers on the liquid lifecycle ledger."""
from .measures import ACTIVE


def exchange_parcels(ledger, state, sink, entity, consumed, released, positions, velocities, park_z):
    """Move full parcels to the sink or return its parcels to their original slots."""
    flags = ledger.model.particle_flags.numpy()
    remaining = ledger.rem_q.numpy()
    delta = remaining[consumed].sum() - ledger.init_vol_q_host[released].sum()
    remaining[consumed] = 0
    remaining[released] = ledger.init_vol_q_host[released]
    flags[consumed] &= ~int(ACTIVE)
    flags[released] |= int(ACTIVE)
    x, v = state.particle_q.numpy(), state.particle_qd.numpy()
    x[consumed], v[consumed] = (0., 0., park_z), 0.
    x[released], v[released] = positions, velocities
    state.particle_q.assign(x)
    state.particle_qd.assign(v)
    ledger.rem_q.assign(remaining)
    ledger.model.particle_flags.assign(flags)
    for array, i in ((ledger.sink_absorbed_q, sink), (ledger.sink_entity_q, sink*ledger.n_entities + entity)):
        values = array.numpy()
        values[i] += delta
        array.assign(values)
