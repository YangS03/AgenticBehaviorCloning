"""Build an independent particle pool against an execution's rigid colliders."""
from copy import copy
import newton

from .coupling import append_particles, prepare


def liquid_domain(execution, config):
    builder = newton.ModelBuilder()
    spans = append_particles(builder, config)
    liquid = builder.finalize(device=execution.model.device)
    model = copy(execution.model)
    for key in ('particle_count', 'particle_q', 'particle_qd', 'particle_mass', 'particle_flags'):
        setattr(model, key, getattr(liquid, key))
    solver, report = prepare(model, config, spans)
    return solver, report['inner_substeps']
