"""Explicit FBA construction from compiler-resolved stable entity mappings."""
from dataclasses import asdict
import numpy as np


def resolve_options(model, config, particle_spans, shape_entities):
    options = asdict(config.fba)
    if options['contact_partition_radius'] is None:del options['contact_partition_radius']
    if config.model_robots and config.cloths and config.fba_coupling and config.fba.friction and config.fba.nsn_schur_mode == 'full':
        options['robot_contact_shapes'] = tuple(i for robot in config.model_robots for i in shape_entities[robot.name])
    overrides = options.pop('shape_particle_radius')
    groups = options.pop('self_contact_groups')
    options.pop('contact_capacity')
    options.pop('memory_budget_bytes')
    model.particle_mu = options.pop('self_contact_friction')
    options['soft_contact_mu'] = config.soft_contact.friction
    radii = {}
    for value in overrides:
        indices = shape_entities.get(value['entity'], ())
        if not indices:
            raise ValueError('FBA shape reference has no compiled shapes: '+value['entity'])
        radii.update({i:value['radius'] for i in indices})
    if radii:options['shape_particle_radius_override'] = radii
    if groups:
        spans = {name:(start,end) for name,start,end in particle_spans}
        ids = np.full(model.particle_count, len(groups), dtype=np.int32)
        margins = [g['margin'] for g in groups] + [config.fba.particle_self_contact_margin]
        for index, group in enumerate(groups):
            for name in group['entities']:
                start,end = spans[name]
                ids[start:end] = index
        options['particle_self_contact_group_ids'] = ids
        options['particle_self_contact_group_margins'] = margins
    return options
def build(model, config, options):
    from copy import deepcopy
    from ..solver import SolverFBA
    external = config.fba_coupling is not None
    iterations = config.fba_coupling.soft_iterations if external else config.solver_iterations
    # Bound fixed matrix storage before factorization; dynamic contacts have their own guards.
    estimate = model.particle_count ** 2 * 64 + model.tri_count * 256 + model.tet_count * 512
    if estimate > config.fba.memory_budget_bytes:
        raise ValueError('FBA fixed factorization estimate exceeds declared memory budget')
    solver = SolverFBA(model, iterations=iterations, integrate_with_external_rigid_solver=external, **options)
    solver._ars_options = deepcopy(dict(options,iterations=iterations,integrate_with_external_rigid_solver=external))
    solver._ars_contact_capacity = config.fba.contact_capacity
    solver._ars_memory_budget = config.fba.memory_budget_bytes
    if solver._self_contact is not None:
        solver._self_contact._ars_contact_capacity = config.fba.contact_capacity
        solver._self_contact._ars_memory_budget = config.fba.memory_budget_bytes
    return solver
