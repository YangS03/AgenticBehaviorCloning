"""The physics registry of a scene: its effects in schedule order (base.contracts.physics.effects.EFFECTS) and their
checkpoint providers in restore order (the scene's one physics registry edge; world.scene.checkpoints injects it).

Each provider module is imported only when its component is present. The solver providers are chosen from the
config; a physics effect brings its own provider through Effect.checkpoint(), placed at its RESTORE_ORDER slot or,
without one, after the solver providers in schedule order; the runtime clocks come last.
base.sim.checkpoint.composer adds only the evaluation context (app-owned) after them and imports no engine module.
"""

from dataclasses import dataclass
from typing import Callable, NamedTuple

from ars.base.contracts import solvers
from ars.base.contracts.physics.effects import EFFECTS

# Restore order of the solver and stage providers by namespace; effect providers without a slot follow in schedule order.
RESTORE_ORDER = ('native', 'vbd', 'particles', 'constraints', 'mujoco', 'superdex', 'one_way', 'particle_solver')


class Rule(NamedTuple):
    """A rejected combination: rejects(config, run) is true for a config the run cannot execute; error is the
    exception class and message raised (ValueError unless named). run has num_worlds, worlds (replicated),
    checkpoints (mode enabled), graph and cuda."""
    name: str
    rejects: Callable
    message: str
    error: Callable = ValueError


def _cpu_worlds_unsupported(message):
    from ars.world.physics.backends.mujoco.cpu_worlds import CpuWorldsUnsupported
    return CpuWorldsUnsupported([message])


# Couplers that wrap the MuJoCo rigid solver, in precedence order (make_solver wraps with the first one set).
COUPLER_ORDER = ('fba_coupling', 'particles', 'one_way')


def _lacks(name, row, feature, present, needs, error=ValueError):
    """The rule refusing a run that needs `feature` of a present row that does not claim it."""
    return Rule(name, lambda c, r: bool(present(c) and needs(r)) and feature not in row.features,
                row.refused_features[feature], error)


def _option_devices(c, r):
    """An option set on a device its solver does not run it on (option_devices)."""
    row = solvers.solver_row(c.solver)
    return any(getattr(c.solver_options, option, None) and ('cuda' if r.cuda else 'cpu') not in devices
               for option, devices in row.option_devices.items()) if c.solver_options is not None else False


def _particle_solvers(config):
    """The particle solver rows the scene's known materials select (an unknown material fails at compile)."""
    from ars.world.physics.core.particles.registry import REGISTRY
    return [solvers.PARTICLE_SOLVERS[REGISTRY[e.material].solver] for e in config.particles or () if e.material in REGISTRY]


# Checked in this order by check_combination; the first that applies raises.
COMBINATIONS = (
    Rule('particles_worlds', lambda c, r: c.particles and r.worlds and 'multi_world' not in solvers.PBF.features,
         solvers.PBF.rules['num_worlds'].message),
    Rule('particles_graph', lambda c, r: r.graph and r.cuda and any('cuda_graph' not in row.features
                                                                     for row in _particle_solvers(c)),
         'a particle solver of this scene runs eagerly; disable the control-step CUDA graph'),
    Rule('cutting_solver', lambda c, r: c.cuttables and ('cuttables' not in solvers.primary(c).entities
                                                       or c.fba is not None),
         'rigid cutting requires native MuJoCo or MuJoCo-Warp; FBA is unsupported'),
    Rule('cutting_worlds', lambda c, r: c.cuttables and r.worlds, 'rigid cutting does not support multi-world execution'),
    Rule('cutting_state', lambda c, r: c.cuttables and (c.host or c.one_way or c.cloths or c.softs or c.rods),
         'rigid cutting cannot carry Host, one_way, cloth, soft or rod state'),
    Rule('rules_worlds', lambda c, r: (c.constraints or c.behavior is not None) and r.worlds,
         'axial constraints and object behaviour require a single world'),
    _lacks('fba_graph', solvers.FBA, 'cuda_graph', lambda c: c.fba is not None, lambda r: r.graph),
    _lacks('fba_worlds', solvers.FBA, 'multi_world', lambda c: c.fba is not None, lambda r: r.worlds),
    Rule('world_count', lambda c, r: r.worlds and (type(r.num_worlds) is not int or r.num_worlds < 1),
         'positive world count required'),
    Rule('deformable_worlds', lambda c, r: r.worlds and (c.cloths or c.softs or c.rods or c.cables),
         'deformable Fleet not validated'),
    *(rule for info in EFFECTS for rule in (
        Rule(f'{info.name}_single_world', lambda c, r, info=info: bool(
            info.config_field and getattr(c, info.config_field) and r.worlds and not info.multi_world),
            f'{info.name} requires single-world execution (no Fleet or replicated worlds)'),
        Rule(f'{info.name}_checkpoint', lambda c, r, info=info: bool(
            info.config_field and getattr(c, info.config_field) and r.checkpoints and not info.checkpoint),
            f'{info.name} has no checkpoint provider; run it with checkpoints off'))),
    Rule('contact_impulse_graph', lambda c, r: (c.host is not None and c.host.feedback == 'contact_impulse' and r.graph
                                                and (not r.cuda or 'host' not in solvers.primary(c).attaches
                                                     or c.host.exchange_substeps is None)),
         'contact_impulse graph requires CUDA MuJoCo and explicit exchange_substeps'),
    Rule('noslip_cuda', _option_devices, solvers.MUJOCO.option_messages['noslip_iterations']),
    # A coupler refusing MuJoCo C batched worlds (cpu_worlds): its coupled step has no batched form.
    Rule('coupled_cpu_worlds', lambda c, r: (not r.cuda and r.worlds and r.num_worlds > 1
                                             and any('cpu_worlds' in row.refusal_codes for row in solvers.couplers(c))),
         solvers.ONE_WAY.refusal_codes['cpu_worlds'], _cpu_worlds_unsupported),
    # MuJoCo C steps its batched worlds with one model, and hot motors need their own force range per world.
    Rule('motors_cpu_worlds', lambda c, r: (not r.cuda and r.worlds and r.num_worlds > 1
                                            and any(getattr(robot, 'motor_model', None) is not None for robot in c.model_robots)),
         'motor_model runs several worlds on CUDA only; use one world on the CPU', _cpu_worlds_unsupported),
)


# Process worlds (worlds_mode 'process', world.scene.process_worlds): K single-world executions in worker processes.
# Not batching: these rules hold for the K worlds, then each worker passes COMBINATIONS as one world.
PROCESS_COMBINATIONS = (
    Rule('process_world_count', lambda c, r: type(r.num_worlds) is not int or r.num_worlds < 1,
         'process worlds require a positive world count'),
    Rule('process_checkpoints', lambda c, r: r.checkpoints, 'process worlds run with checkpoints off'),
    Rule('process_rows', lambda c, r: any('process_worlds' not in row.features for row in solvers.active(c)),
         'process worlds are validated for ' + ', '.join(
             sorted({f'{row.kind} {row.id}' for row in (*solvers.SOLVERS.values(), *solvers.ITERATIONS.values())
                     if 'process_worlds' in row.features}))
         + ' only (an active solver, coupler or particle iteration does not claim process_worlds)'),
)
WORLDS_MODES = ('batched', 'process')


def check_combination(config, num_worlds, mode, use_cuda_graph, *, device='cpu', worlds_mode='batched'):
    """Raises the first COMBINATIONS rule the run rejects. mode: base.contracts.checkpoint.CheckpointMode.
    worlds_mode 'process' checks PROCESS_COMBINATIONS for num_worlds, then the run of one worker (a single world)."""
    from types import SimpleNamespace
    if worlds_mode not in WORLDS_MODES:
        raise ValueError(f'worlds_mode must be one of {WORLDS_MODES}')
    run = SimpleNamespace(num_worlds=num_worlds, worlds=num_worlds is not None, checkpoints=mode.enabled,
                          graph=bool(use_cuda_graph),
                          cuda=str(device).startswith('cuda'))
    if worlds_mode == 'process':
        for rule in PROCESS_COMBINATIONS:
            if rule.rejects(config, run):
                raise rule.error(rule.message)
        run.num_worlds, run.worlds = None, False
    for rule in COMBINATIONS:
        if rule.rejects(config, run):
            raise rule.error(rule.message)


def _factory(info, build):
    build.info = info
    return build


def build_effects(config, *, num_worlds=None, particle_sets=(), base_drives=None, host=None, pieces=None, cable_cuts=None):
    """Effect factories in EFFECTS order. Execution builds each with itself as the argument. Replicated worlds
    (num_worlds) get only the effects that support them; particle_sets are the declared sets the boundaries hold;
    base_drives the robots' base drives (world.robots.drives.live); host the SuperDex Host the compiler built (it
    closes it when Execution fails), attached to the execution's state buffers when built; pieces the cut state of a
    cutting scene (world.physics.effects.common.cutting.pieces.Pieces, shared by every topology the cutting wrapper builds); cable_cuts
    the pieces of the cuttable cables (world.physics.effects.common.cutting.cables.CableCuts, shared the same way)."""
    effects = []
    if particle_sets and config.host is None and num_worlds is None:
        from ars.base.contracts.physics.effects import PARTICLE_CONSTRAINTS
        from ars.world.physics.effects.common.particle_constraints.particle_constraints import ParticleConstraints
        effects.append(_factory(PARTICLE_CONSTRAINTS, lambda execution: ParticleConstraints(
            execution.model, particle_sets, substeps=config.substeps, commit=config.fba is None)))
    if host is not None and num_worlds is None:
        def attached(execution):
            host.attach((execution.state_0, execution.state_1))
            return host
        effects.append(_factory(host.info, attached))
    if config.self_contact is not None and num_worlds is None:
        from ars.world.physics.backends.vbd.self_contact import SelfContact
        effects.append(SelfContact)
    if config.rules or config.behavior is not None:
        from ars.world.physics.effects.common.scene_rules.rules import SceneRules
        effects.append(SceneRules)
    if config.fba:
        from ars.world.physics.backends.fba.integration.effect import FBA, ExtendedFBA
        extensions = fba_extensions()
        kind = ExtendedFBA if any(e.applies(config) for e in extensions) else FBA
        effects.append(_factory(kind.info, lambda execution: kind(execution, extensions)))
    if getattr(config, 'porous_bath', None) is not None:
        from ars.world.physics.effects.common.scene_rules.porous_absorption.effect import PorousAbsorption
        from ars.world.physics.core.particles.domain import liquid_domain
        from ars.world.physics.core.execution.model_writes import declare_rows
        effects.append(_factory(PorousAbsorption.info, lambda e: PorousAbsorption(e, liquid_domain, declare_rows)))
    if config.cuttables and pieces is not None:
        from ars.base.contracts.physics.effects import CUTTING
        from ars.world.physics.effects.common.cutting.fracture import cutting_effect
        effects.append(_factory(CUTTING, lambda execution: cutting_effect(execution, pieces)))
    if cable_cuts is not None:
        from ars.base.contracts.physics.effects import CABLE_CUTTING
        from ars.world.physics.effects.common.cutting.cables import CableCutting
        effects.append(_factory(CABLE_CUTTING, lambda execution: CableCutting(execution, cable_cuts)))
    if config.contaminated_surfaces:
        from ars.world.physics.effects.common.wiping.wiping import Wiping
        effects.append(Wiping)
    particles = getattr(config, "particles", ())
    if particles and particles[0].material == "filled_shell":
        from ars.world.physics.coupling.filled.coupler import filled_boundary
        from ars.world.physics.backends.uipc.cloth import ClothUipc
        effects.append(_factory(ClothUipc.info, lambda execution: ClothUipc(execution, *filled_boundary(execution),
                                                                            extensions=uipc_extensions())))
    elif config.cloth_uipc:
        from ars.world.physics.backends.uipc.cloth import ClothUipc
        if any(p.fill.emitter and p.fill.emitter.squeeze_shell for p in particles):
            from ars.world.physics.effects.uipc.cavity_squeeze import bind
            from ars.world.physics.coupling.liquid_shell import particle_stages

            def shell_with_outlet(execution):
                cloth = ClothUipc(execution, extensions=uipc_extensions())
                bind(particles, particle_stages(execution.solver), cloth)
                return cloth
            effects.append(_factory(ClothUipc.info, shell_with_outlet))
        else:
            effects.append(_factory(ClothUipc.info, lambda execution: ClothUipc(execution, extensions=uipc_extensions())))
    if getattr(config, 'writing', None) is not None and (config.writing.surfaces or config.writing.displays):
        from ars.world.physics.effects.common.writing import WritingEffect
        effects.append(WritingEffect)
    if config.peeling:
        from ars.world.physics.effects.common.cutting.peeling.effect import PeelingEffect
        from ars.base.contracts.physics.coupling import PEELING_MUJOCO
        from ars.world.physics.coupling.wrench_feed import WrenchFeed
        effects.append(_factory(PeelingEffect.info, lambda e: PeelingEffect(e, WrenchFeed(e.model, PEELING_MUJOCO))))
    if getattr(config, 'passive_forces', None):
        from ars.world.physics.effects.mujoco.passive_fasteners import PassiveFasteners
        effects.append(PassiveFasteners)
    if config.fluid is not None and config.fluid.liquids:
        from ars.world.physics.effects.common.liquid_forces import LiquidForces
        effects.append(LiquidForces)
    opts = getattr(config, 'particle_options', None)
    if particles and opts is not None and getattr(opts, 'surface_fluids', ()):
        from ars.world.physics.effects.common.surface_fluid.effect import SurfaceFluidEffect
        effects.append(SurfaceFluidEffect)
    field_index = len(effects)
    if particles:
        from ars.world.physics.core.particles.lifecycle import ParticleLifecycleEffect, has_particle_lifecycle
        if has_particle_lifecycle(config):
            effects.append(ParticleLifecycleEffect)
    if getattr(config, 'thermal', None):
        from ars.world.physics.effects.common.scene_rules.thermal.effect import ThermalField
        driven = {p.name for p in particles if getattr(p, 'phase_change', None) is not None}
        if driven and any(n.name in driven for n in config.thermal.nodes):
            effects.insert(field_index, ThermalField)
        else:
            effects.append(ThermalField)
    if getattr(config, 'gas', None):
        from ars.world.physics.effects.common.scene_rules.gas import GasParticles
        effects.append(GasParticles)
    rollers = [drive for drive in (base_drives or {}).values() if drive.mode == 'physics' and drive.rollers]
    if rollers:
        from ars.base.contracts.physics.effects import ROLLER_AXES
        from ars.world.physics.effects.common.roller_axes import RollerAxes
        effects.append(_factory(ROLLER_AXES, lambda execution: RollerAxes(execution, rollers)))
    if getattr(config, 'model_robots', ()):
        from ars.world.physics.control.stack import ControlStack
        effects.append(ControlStack)
        if any(getattr(robot, 'motor_model', None) is not None for robot in config.model_robots):
            from ars.world.physics.effects.mujoco.motors import Motors
            effects.append(Motors)
    return effects


def uipc_extensions():
    """The libuipc cloth extensions (backends/uipc/extension.py) in call order: effects only libuipc runs."""
    from ars.world.physics.effects.uipc.bags import Bags
    from ars.world.physics.effects.uipc.crease import Crease
    from ars.world.physics.effects.uipc.elastic_loop import ElasticLoops
    from ars.world.physics.effects.uipc.films import Films
    from ars.world.physics.effects.uipc.liquid import Liquid
    from ars.world.physics.effects.uipc.rind_cells import Rind
    from ars.world.physics.effects.uipc.stitching import UipcEmbroidery
    return (Crease, Bags, ElasticLoops, Liquid, Rind, Films, UipcEmbroidery)


def fba_extensions():
    """The FBA material extensions (backends/fba/integration/extension.py) in call order."""
    from ars.world.physics.effects.fba.plasticity import FillCompaction
    return (FillCompaction,)


def _assembly():
    from ars.world.physics.core import assembly
    return assembly


@dataclass(frozen=True)
class SolverSpec:
    """The live side of a solver row (base.contracts.solvers). create: a solver (model, config, ctx), a coupler
    (model, config, rigid, ctx) wrapping the primary, a particle iteration (model, config, **options); prepare: a
    coupler's step before the primary is built (its result in ctx.prepared); checkpoint: (execution, slots) adds its
    providers by namespace (each in RESTORE_ORDER); preflight: () raises the refusal its checkpoint providers would
    raise on this installation, before anything is built (checkpoint_preflight); collision: the solver's own
    make_collision; rigid_view: the coupler steps the particles, so the primary gets the model's rigid view with
    particles inactive."""
    info: solvers.SolverInfo
    create: Callable | None = None
    prepare: Callable | None = None
    checkpoint: Callable | None = None
    preflight: Callable | None = None
    collision: Callable | None = None
    rigid_view: bool = False


def _vbd_history_supported():
    """VBD particle/rigid history needs the pinned Newton (KG-PHY-009): the refusal its providers raise."""
    from ars.world.physics.backends.vbd.history_patch import require_supported_versions
    require_supported_versions()


def _one_way_checkpoint(execution, slots):
    from ars.world.physics.coupling.one_way.checkpoint import OneWayCheckpoint
    from ars.world.physics.backends.vbd.checkpoint import ParticleHistory
    from ars.world.physics.backends.mujoco.checkpoint import MuJoCoCheckpoint
    one_way = slots['one_way'] = OneWayCheckpoint(execution)
    slots['mujoco'] = MuJoCoCheckpoint(execution, solver=one_way.owner.rigid)
    slots['particles'] = ParticleHistory(execution, one_way=one_way.owner, texture_sdf=one_way.texture_sdf)


def _vbd_checkpoint(execution, slots):
    if execution.model.particle_count:
        from ars.world.physics.backends.vbd.checkpoint import ParticleHistory
        slots['particles'] = ParticleHistory(execution)
    else:
        from ars.world.physics.backends.vbd.checkpoint import VBDRigidCheckpoint
        slots['vbd'] = VBDRigidCheckpoint(execution)


def _particles_checkpoint(execution, slots):
    from ars.world.physics.core.particles.checkpoint import ParticleSolverCheckpoint
    from ars.world.physics.backends.mujoco.checkpoint import MuJoCoCheckpoint
    slots['particle_solver'] = ParticleSolverCheckpoint(execution)
    slots['mujoco'] = MuJoCoCheckpoint(execution, solver=execution.solver.rigid)


def _mujoco_checkpoint(execution, slots):
    if 'mujoco' not in slots:
        from ars.world.physics.backends.mujoco.checkpoint import MuJoCoCheckpoint
        rigid = execution.solver.rigid if execution.config.fba_coupling is not None else None
        slots['mujoco'] = MuJoCoCheckpoint(execution, solver=rigid)


SOLVER_SPECS = {
    'mujoco': SolverSpec(solvers.MUJOCO, create=lambda *a: _assembly().mujoco_rigid(*a),
                         checkpoint=_mujoco_checkpoint, collision=lambda *a: _assembly().mujoco_collision(*a)),
    'vbd': SolverSpec(solvers.VBD, create=lambda *a: _assembly().vbd_native(*a), checkpoint=_vbd_checkpoint,
                      preflight=_vbd_history_supported),
    'xpbd': SolverSpec(solvers.XPBD, create=lambda *a: _assembly().xpbd_solver(*a)),
    'fba': SolverSpec(solvers.FBA, create=lambda *a: _assembly().fba_solver(*a)),
    'one_way': SolverSpec(solvers.ONE_WAY, create=lambda *a: _assembly().one_way_coupler(*a),
                          checkpoint=_one_way_checkpoint, preflight=_vbd_history_supported, rigid_view=True),
    'fba_coupling': SolverSpec(solvers.FBA_COUPLING, create=lambda *a: _assembly().fba_coupler(*a), rigid_view=True),
    'particles': SolverSpec(solvers.PBF, create=lambda *a: _assembly().particles_coupler(*a),
                            prepare=lambda *a: _assembly().particles_prepare(*a), checkpoint=_particles_checkpoint),
    # SuperDex Host: built by the compiler and run as the host effect (build_effects); the row carries its scope.
    'host': SolverSpec(solvers.HOST),
}
ITERATION_SPECS = {
    'vbd': SolverSpec(solvers.VBD_ITERATION, create=lambda *a, **k: _assembly().vbd_iteration(*a, **k)),
    'nedo': SolverSpec(solvers.NEDO, create=lambda *a, **k: _assembly().nedo_iteration(*a, **k)),
}


def _checkpoint_specs(config):
    """The specs whose checkpoint providers providers_for builds for `config`: couplers first, then the primary."""
    specs = (*(SOLVER_SPECS[row.id] for row in solvers.couplers(config)), SOLVER_SPECS.get(solvers.primary(config).id))
    return [spec for spec in specs if spec is not None and spec.checkpoint is not None]


def checkpoint_preflight(config):
    """Raises the refusal providers_for would raise for `config` on this installation (e.g. VBD history on an
    unpinned Newton, KG-PHY-009) without building anything; the providers keep their own check."""
    for spec in _checkpoint_specs(config):
        if spec.preflight is not None:
            spec.preflight()


def providers_for(execution, *, solver_only=False):
    from ars.world.physics.core.execution.checkpoint import NativeCheckpoint, RuntimeCheckpoint
    config = execution.config
    solver = {}
    # Couplers first: a coupler that owns the rigid solver's provider fills it before the primary would.
    for spec in _checkpoint_specs(execution.config):
        spec.checkpoint(execution, solver)
    if solver_only:
        return solver
    slots, effects = dict(solver), []
    for provider in (e.checkpoint(execution, solver) for e in execution.effects):
        if provider is not None:
            (slots.__setitem__(provider.namespace, provider) if provider.namespace in RESTORE_ORDER else effects.append(provider))
    world = None
    if hasattr(execution, 'layout'):
        from ars.world.physics.core.execution.worlds_checkpoint import WorldCheckpoint
        world = WorldCheckpoint(execution)
    unused = getattr(solver.get('particle_solver'), 'unused_state', ())
    slots['native'] = NativeCheckpoint(execution, particles='particles' in solver or 'particle_solver' in solver
                                       or bool(config.cables) or any(e.checkpoint_particles for e in execution.effects),
                                       **({'unused_state': unused} if unused else {}))
    return [*(slots[name] for name in RESTORE_ORDER if name in slots), *effects,
            *(p for p in (world, RuntimeCheckpoint(execution, health=world is None)) if p is not None)]
