"""Derived scheduling semantics and the wrench pairings of a scene; no alternate configuration or engine imports.

Rigid reactions use coupling.wrench_feed.WrenchFeed. Shells receive nodal impulses instead of a body wrench.
The pairing table names both backends and the owner of each exchange.
"""
from dataclasses import dataclass

# 'held': the producer assigns the wrench for the coming interval and it is added until replaced;
# An impulse feed stages impulse / dt before the current solve (same_step) or the next solve (next_step).
TIMINGS = ('held', 'next_step', 'same_step')


@dataclass(frozen=True)
class WrenchPairing:
    name: str
    producer: str  # backend whose contacts make the load (a base.contracts.solvers row or ENGINES name)
    rigid: str  # receiving backend, including a FEM vertex receiver
    owner: str  # solver row or physics effect that builds the feed and calls stage()
    timing: str  # one of TIMINGS
    staged: str  # when stage() adds the wrench to State.body_f
    lag: str  # delay between the contact and the step the load acts on
    reduction: str  # how per-contact rows become one row per body


PARTICLES_MUJOCO = WrenchPairing(
    'particles_mujoco', producer='particles', rigid='mujoco', owner='particles', timing='same_step',
    staged='after particle contact, before the rigid solve', lag='none',
    reduction='device, fixed row order (no float atomics)')
UIPC_MUJOCO = WrenchPairing(
    'uipc_mujoco', producer='uipc', rigid='mujoco', owner='cloth_uipc', timing='held', staged='before_substep',
    lag='none: libuipc steps the same control interval on extrapolated body motion',
    reduction='host float64, proxies in order')
SUPERDEX_MUJOCO = WrenchPairing(
    'superdex_mujoco', producer='superdex', rigid='mujoco', owner='host', timing='held', staged='before_forces',
    lag='one exchange interval', reduction='host float64 (host.feedback.WrenchAccumulator)')
FBA_MUJOCO = WrenchPairing(
    'fba_mujoco', producer='fba', rigid='mujoco', owner='fba_coupling', timing='held',
    staged='start of each substep, in the coupler step', lag='one substep',
    reduction='host float64 (ContactReactions.body_impulses)')
ONE_WAY_MUJOCO = WrenchPairing(
    'one_way_mujoco', producer='one_way', rigid='mujoco', owner='one_way', timing='held',
    staged='start of each substep, in the coupler step', lag='one substep (under-relaxed, cloth_coupling net_force)',
    reduction='device float atomics over contact rows (not bit-reproducible)')
PARTICLES_UIPC = WrenchPairing(
    'particles_uipc', producer='particles', rigid='uipc', owner='cloth_uipc', timing='next_step',
    staged='before_control, as FEM vertex forces', lag='one control interval',
    reduction='device, integer sums of barycentric impulses')
PEELING_MUJOCO = WrenchPairing(
    'peeling_mujoco', producer='peeling', rigid='mujoco', owner='peeling', timing='held', staged='before_substep',
    lag='none: the blade sweep and peel rods step at the control boundary on the current body poses',
    reduction='host float64, blade then fruit')
WRENCH_PAIRINGS = {p.name: p for p in (PARTICLES_MUJOCO, UIPC_MUJOCO, SUPERDEX_MUJOCO, FBA_MUJOCO, ONE_WAY_MUJOCO,
                                       PEELING_MUJOCO, PARTICLES_UIPC)}


def wrench_pairings(config):
    """The pairings that return loads to bodies in this scene, in WRENCH_PAIRINGS order."""
    options = config.particle_options
    active = dict(
        particles_uipc=(bool(config.particles) and config.cloth_uipc is not None
                        and getattr(config.cloth_uipc, 'liquid_shell', None) is not None),
        particles_mujoco=bool(config.particles) and options is not None and options.coupling == 'two_way',
        uipc_mujoco=config.cloth_uipc is not None,
        superdex_mujoco=config.host is not None and config.host.feedback != 'off',
        fba_mujoco=(config.fba is not None and config.fba_coupling is not None
                    and config.fba_coupling.direction == 'two_way'),
        one_way_mujoco=config.one_way is not None and config.cloth_coupling == 'net_force',
        peeling_mujoco=getattr(config, 'peeling', None) is not None)
    return [p for name, p in WRENCH_PAIRINGS.items() if active[name]]


def describe_coupling(config):
    """Describe only the selected, implemented path without changing its hash."""
    period = 1.0 / config.control_hz
    if config.fba is not None:
        coupled = config.fba_coupling
        two_way = coupled is not None and coupled.direction == 'two_way'
        return dict(mode='mujoco_fba' if coupled else 'fba',
            direction='bidirectional_delayed' if two_way else 'rigid_to_deformable' if coupled else 'solver_internal',
            control_period_s=period,native_substeps=config.substeps,native_dt_s=period/config.substeps,
            exchange_interval_s=period/config.substeps if coupled else None,
            feedback_delay_s=period/config.substeps if two_way else None,
            rigid_collision_owner='SolverMuJoCo' if coupled else 'FBA',
            rigid_deformable_collision_owner='FBA start-of-substep CollisionPipeline',
            feedback_model='final_applied_contact_rows' if coupled else 'solver_internal',
            feedback_reference='world_origin; translated to current COM on application',
            query_time_semantics='start_of_substep_geometry; final_applied_load',
            graph_scope='outer_eager; internal_fba_graph_separate',
            checkpoint_capability_source='Execution.checkpoint_capabilities')
    host = config.host
    one_way = config.one_way
    exchanges=config.substeps//host.exchange_substeps if host is not None and host.exchange_substeps is not None else 1
    mode = 'host' if host is not None else 'one_way' if one_way is not None else 'native'
    net = one_way is not None and config.cloth_coupling == 'net_force'
    return {
        'mode': mode,
        'direction': ('rigid_to_deformable' if host.feedback == 'off' else 'bidirectional_delayed')
                     if host is not None else 'bidirectional_delayed' if net else 'rigid_to_deformable' if one_way is not None else 'solver_internal',
        'control_period_s': period,
        'native_substeps': config.substeps,
        'native_dt_s': period / config.substeps,
        'host_substeps': host.substeps if host is not None else None,
        'host_dt_s': period / host.substeps if host is not None else None,
        'exchange_interval_s': period/exchanges if host is not None else period / config.substeps if one_way else None,
        'feedback_delay_s': period/exchanges if host is not None and host.feedback != 'off' else period / config.substeps if net else None,
        'rigid_collision_owner': 'SolverMuJoCo' if config.solver == 'mujoco' else 'Newton CollisionPipeline',
        'rigid_deformable_collision_owner': 'SuperDex' if host is not None else 'OneWay CollisionPipeline' if one_way else None,
        'feedback_model': ('contact_points_pos_b_approx' if host.feedback in ('contact_points','contact_impulse') else 'shape_origin_resultant') if host is not None and host.feedback != 'off' else 'momentum_net_force' if net else 'none',
        'feedback_reference': 'world_axes_at_sampled_body_com' if host is not None else 'world_axes_at_body_com' if net else None,
        'query_time_semantics': ('substep_endpoint_quadrature; not_exact_interval_average' if host.feedback=='contact_impulse' else 'last_host_step_query; interval_average_unverified') if host is not None else None,
        'graph_scope': (('native_substep; host_between_exchange_intervals' if host.exchange_substeps is not None and config.solver=='mujoco' else 'unsupported; eager_only') if host.feedback=='contact_impulse' else 'native_control_block; host_outside') if host is not None else 'native_control_block',
        # Admission belongs to the built execution, not configuration metadata.
        'checkpoint_capability_source': 'Execution.checkpoint_capabilities',
    }
