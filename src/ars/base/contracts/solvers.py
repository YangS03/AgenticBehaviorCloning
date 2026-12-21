"""Physics solvers as data: what each backend simulates, which couplers it takes, what it supports (with the tests
that show it) and the messages that refuse the rest. Pure Python; imports no engine (the live specs, which build the
solvers, are world.physics.core.registry.SOLVER_SPECS).

Four kinds share one row type: a 'solver' is SceneConfig.solver, a 'coupler' wraps or extends a primary solver
(SceneConfig.one_way / host / fba_coupling / particles), a 'particle_iteration' is SceneConfig.vbd_backend (the
VBD particle solve of solver 'vbd' and of coupler 'one_way') and a 'particle_solver' is the solver a particle material
selects (ParticleEntity.material, catalogued in world.physics.core.particles.registry) inside coupler 'particles'. SceneConfig runs the check_* functions below where its
check order puts them; the combination rules and the checkpoint preflight read the rows.

Widening a scope means editing one row and adding its evidence test; no refusal changes without one.
"""
import math
from dataclasses import dataclass, field, fields
from typing import Callable, NamedTuple

# Entity kinds of a scene (SceneConfig fields).
ENTITY_KINDS = ('bodies', 'model_robots', 'objects', 'robots', 'cloths', 'softs', 'rods', 'cables', 'statics',
                'particles', 'cuttables')
# Features a row may claim. Each claim lists evidence: test ids 'tests/<path>.py::<Class>.<test>'.
# process_worlds: K worlds as K single-world executions in worker processes (compile_scene worlds_mode='process'),
# not batching; every active row must claim it.
FEATURES = ('self_contact', 'checkpoint', 'checkpoint_worlds', 'cpu_worlds', 'cuda_graph', 'multi_world',
            'restitution', 'rod_twist_shear', 'fluid', 'process_worlds')
# Evidence of process_worlds: K worker worlds match K separate single-world runs.
PROCESS_EVIDENCE = 'tests/integration/test_process_worlds.py::ProcessWorlds.'
# Engines outside the solver rows that couple through an effect (base.contracts.physics.effects EffectInfo.pair, or
# a wrench pairing's producer: 'peeling' is the host-side blade sweep and peel rods of the peeling effect).
ENGINES = ('superdex', 'uipc', 'peeling')
# The VBD iteration a scene runs when it does not choose one; any other needs a host that attaches one.
DEFAULT_ITERATION = 'vbd'


class ScopeRule(NamedTuple):
    """holds(scene) is true when the rule is met; message refuses the scene otherwise."""
    holds: Callable
    message: str


@dataclass(frozen=True)
class SolverInfo:
    """One backend. attaches: for a solver the couplers it accepts, for a coupler the primaries it wraps, plus
    'particle_iteration' when it runs one. conditions: capability (entity kind or feature) -> predicate(scene), the
    capability holds only where it is true. rules: residual ScopeRules, checked in order while the row is configured.
    refused_features: feature -> message of a run that needs it; refusal_codes: feature -> reason code of the error
    that refuses it; option_devices / option_messages: the devices an option runs on and the message refusing the
    others; scope_message: a particle iteration outside its entities or without a row that runs it.
    scope_evidence: entity kind, condition or rule -> the tests that simulate the scope it admits (a widened scope
    cites its measurement here, as features do).
    iterations: SceneConfig.solver_iterations of a scene that does not set it.
    checkpoint: preflight entries (guard ids, and blocked entries as (code, owner, field, reason)).
    experimental: a first slice whose scope is the evidence alone; it is not offered to agents."""
    id: str
    kind: str
    config_field: str
    entities: tuple = ()
    attaches: tuple = ()
    features: dict = field(default_factory=dict)
    scope_evidence: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)
    rules: dict = field(default_factory=dict)
    refused_features: dict = field(default_factory=dict)
    refusal_codes: dict = field(default_factory=dict)
    options: tuple = ()
    option_devices: dict = field(default_factory=dict)
    option_messages: dict = field(default_factory=dict)
    scope_message: str = ''
    checkpoint: dict = field(default_factory=dict)
    effects: tuple = ()
    iterations: int = 4
    experimental: bool = False


# Simulations that admit widened scopes (SolverInfo.scope_evidence).
EVIDENCE = 'tests/integration/test_solver_scope.py::'
# What is said when a scene needs a capability that no active row provides.
REQUIREMENTS = {
    'particles': 'particles require solver mujoco',
    'model_robots': 'model robots require explicit mujoco solver',
    'objects': 'objects require explicit mujoco solver',
    'solver_options': 'solver_options: MuJoCo settings require explicit mujoco solver',
    'statics': 'statics: {rows} does not simulate static obstacles{entities}',
    'restitution': 'restitution: {rows} has no restitution contact; it needs solver mujoco',
    'self_contact': 'self_contact is qualified for VBD cloths only (solver vbd or one_way, without softs or rods): '
                    'between tet volumes it squeezes them (7 % volume loss, docs/known-gaps.md KG-CLOTH-012)',
    'cloth_uipc': 'cloth_uipc requires the mujoco solver',
    'rod_twist_shear': 'rod shear_ke/shear_kd/twist_ke/twist_kd are Newton rod-joint settings and require solver vbd; '
                       'the Host rod takes its material from host.young',
    'solver': 'unsupported solver',
    'cables': 'cables require solver mujoco',
    'rods': 'rods require solver vbd, with cloths only: a rod passes between the particles of a tet volume and '
            'cuts through it (docs/known-gaps.md KG-CLOTH-013)',
    'cloths': 'particles currently require explicit vbd',
    'softs': 'particles currently require explicit vbd',
    'bodies': "solver vbd simulates free boxes only with cloths or softs, without rods, static obstacles or "
              "self_contact, on vbd_backend 'vbd'; other rigid scenes need solver mujoco",
    'robots': 'legacy robots require solver mujoco',
    'vbd_backend': "vbd_backend must be 'vbd' or 'nedo'",
    'nedo_iterations': "nedo_iterations applies to vbd_backend 'nedo' only",
    'particle_body_dat': "particle_body_dat applies to vbd_backend 'nedo' only",
    'cloth_coupling': "cloth_coupling 'net_force' needs one_way",
    'fluid': 'fluid (ellipsoids, liquids) requires solver mujoco with bodies and objects only: no couplers, '
             'cloths, softs, rods or legacy robots',
}
# Checkpoint preflight entries no single row owns.
CHECKPOINT_BLOCKS = {
    'checkpoint': ('BLOCKED_COMPONENT', 'solver', 'native', 'standalone native integration state is not adapted'),
    'particles': ('BLOCKED_COMPONENT', 'particles', 'integration',
                  'particle combination, self-contact or dynamic boundary history is not adapted'),
}


def _deformables(scene):
    return bool(scene.cloths or scene.softs)


def _cloth_only(scene):
    return bool(scene.cloths) and not scene.softs and not scene.rods


# --- MuJoCo: rigid bodies, imported robots and objects; the couplers wrap it. Its rules cover objects.
def _objects_coupled(scene, kind):
    fba = scene.fba is not None and scene.fba_coupling is not None
    return not (scene.objects and getattr(scene, kind) and (kind == 'cloths' or not scene.cloths)
                and scene.one_way is None and not fba)


# Kinds a scene with cables cannot carry: cables are MuJoCo flexes over every active Newton particle element.
CABLE_EXCLUDES = ('robots', 'cloths', 'softs', 'rods', 'particles', 'cuttables', 'host', 'one_way', 'fba', 'cloth_uipc')


def _cable_scene(scene):
    return not (scene.cables and any(getattr(scene, key, None) for key in CABLE_EXCLUDES))


MUJOCO_OPTIONS = ('cone', 'impratio', 'tolerance', 'ls_tolerance', 'noslip_iterations', 'noslip_tolerance',
                  'ls_iterations', 'constraint_solver', 'jacobian', 'disable', 'multiccd', 'boxbox_ccd', 'speculative',
                  'sleep', 'sleep_tolerance', 'deterministic', 'density', 'viscosity', 'wind')
FLUID_EVIDENCE = 'tests/integration/test_fluid_forces.py::FluidForces.'

MUJOCO = SolverInfo(
    id='mujoco', kind='solver', config_field='solver',
    entities=('bodies', 'model_robots', 'objects', 'robots', 'statics', 'cuttables', 'cables'),
    attaches=('one_way', 'host', 'fba_coupling', 'particles'),
    features={
        'checkpoint': ('tests/integration/test_robot_checkpoints.py::RobotCheckpoints.'
                       'test_mesh_cold_file_context_and_distinct_tcp_action_branches',),
        'restitution': ('tests/integration/test_restitution_bounce.py::RestitutionBounce.test_rebound_height_matches_cor',
                        'tests/integration/test_restitution_bounce.py::RestitutionBounce.'
                        'test_rebound_on_priority_support_matches_cor'),
        'fluid': (FLUID_EVIDENCE + 'test_light_box_reaches_terminal_velocity',
                  FLUID_EVIDENCE + 'test_slab_floats_at_archimedes_depth'),
    },
    conditions={'statics': lambda s: bool(s.bodies or s.model_robots or s.objects or s.cuttables or s.particles
                                          or s.cables)
                and not s.robots and not s.rods and (not _deformables(s) or s.one_way is not None),
                'fluid': lambda s: not (s.robots or s.rods or s.cables or _deformables(s) or s.particles or s.host
                                        or s.one_way or s.fba or s.cloth_uipc)},
    rules={
        'object_attachments': ScopeRule(lambda s: not any(o.attachments for o in s.objects),
                                        'objects: attachments are not supported'),
        'object_scene': ScopeRule(lambda s: not (s.objects and (s.robots or s.rods or s.host)),
                                  'objects currently require a MuJoCo rigid scene without legacy robots, rods or host; '
                                  'deformables couple through FBA two_way or one_way'),
        'object_cloths': ScopeRule(lambda s: _objects_coupled(s, 'cloths'),
                                   'objects with cloths require fba with fba_coupling (two_way or one_way), or one_way'),
        'object_softs': ScopeRule(lambda s: _objects_coupled(s, 'softs'),
                                  'objects with softs require fba with fba_coupling (two_way or one_way), or one_way'),
        'object_compliant': ScopeRule(lambda s: not (s.objects and s.cloths and s.fba is not None
                                                     and s.fba.contact_stiffness is None),
                                      'objects with cloths require compliant fba.contact_stiffness'),
        'cable_scene': ScopeRule(_cable_scene, 'cables combine only with MuJoCo rigid entities (bodies, model_robots, '
                                               'objects, statics): no ' + ', '.join(CABLE_EXCLUDES)),
        'cable_integrator': ScopeRule(lambda s: not s.cables or s.mujoco_integrator == 'discrete',
                                      "cables require mujoco_integrator 'discrete' (MuJoCo 4.1 integrates rod "
                                      'elasticity only there)'),
        'discrete_integrator': ScopeRule(lambda s: s.mujoco_integrator != 'discrete' or bool(s.cables),
                                         "mujoco_integrator 'discrete' is qualified for scenes with cables only"),
    },
    scope_evidence={'object_cloths': (EVIDENCE + 'FBAOneWayPassivePacks.test_sheet_drapes_over_object',),
                    'object_softs': (EVIDENCE + 'FBAOneWayPassivePacks.test_sponge_lands_on_object',),
                    'cables': ('tests/integration/test_mujoco_cable.py::CableAcceptance.test_drape_and_lift_one_end',)},
    iterations=100,  # MuJoCo's own default: a cap, the solver stops at its tolerance. At 4 a pile of boxes explodes
    options=MUJOCO_OPTIONS,
    option_devices={'noslip_iterations': ('cpu',)},
    option_messages={'noslip_iterations': 'noslip_iterations requires the MuJoCo CPU solver'},
    checkpoint={
        'cuda_guard': 'mujoco_warp.integration_velocity_history.v1',
        'device_blocked': ('BLOCKED_MODE', 'mujoco', 'integration', 'MuJoCo device/graph combination is not adapted'),
    },
    effects=('cloth_uipc',),
)

XPBD = SolverInfo(
    id='xpbd', kind='solver', config_field='solver',
    entities=('bodies', 'robots'),
    features={
        'checkpoint': ('tests/integration/test_checkpoint_capabilities.py::CapabilityHoldouts.'
                       'test_unregistered_variants_independent_continuation_and_cold_instance',),
        'checkpoint_worlds': ('tests/integration/test_world_checkpoints.py::Worlds.test_full_reset_refreshes_all_tokens',),
    },
    checkpoint={
        'worlds_guard': 'xpbd.whole_world_clocks.v1',
        'worlds_blocked': ('BLOCKED_COMBINATION', 'worlds', 'layout',
                           'whole-world checkpoint requires uniform XPBD rigid/joint worlds'),
    },
)

VBD = SolverInfo(
    id='vbd', kind='solver', config_field='solver',
    entities=('cloths', 'softs', 'rods', 'statics', 'bodies'),
    attaches=('particle_iteration',),
    features={
        'self_contact': ('tests/unit/test_cloth_contact.py::ContactConfigTests.test_roundtrip_and_legacy_fingerprint',),
        'rod_twist_shear': ('tests/integration/test_rope_behaviour.py::RodTwist.test_clamped_rod_twists_as_gj_over_l',),
        'process_worlds': (PROCESS_EVIDENCE + 'test_vbd_cloth_matches_single_worlds',),
    },
    scope_evidence={'statics': (EVIDENCE + 'VBDTetOnStatics.test_sponge_rests_on_box_sphere_and_cylinder',),
                    'bodies': (EVIDENCE + 'VBDFreeBox.test_box_rests_on_sheet', EVIDENCE + 'VBDFreeBox.test_box_rests_on_sponge'),
                    'rods': (EVIDENCE + 'VBDRodParticles.test_sheet_hangs_over_rod',)},
    conditions={'statics': lambda s: bool(s.cloths or s.rods or s.softs) and not (s.softs and s.vbd_backend != 'vbd')
                and not s.bodies,
                'self_contact': _cloth_only,
                'bodies': lambda s: _deformables(s) and not s.rods and not s.self_contact and s.vbd_backend == 'vbd',
                'rods': lambda s: not s.softs},
    # No 'checkpoint' feature: the runtime refuses every VBD checkpoint on Newton 1.9 (solvers/vbd/history_patch.py).
    checkpoint={
        'blocked': ('BLOCKED_COMPONENT', 'vbd', 'newton',
                    'VBD particle and rigid checkpoints unsupported on Newton 1.9 (docs/known-gaps.md KG-PHY-009)'),
        'self_contact_guard': 'vbd.self_contact_rebuilt.v1',
        'self_contact_blocked': ('BLOCKED_COMPONENT', 'self_contact', 'history',
                                 'self-contact requires the pure-particle owner contract'),
        'particles_guard': 'vbd.particles_stateless.v1',
        'curved_rod_cuda_blocked': (
            'BLOCKED_BASELINE_NONDETERMINISM', 'vbd', 'curved_rod',
            'curved-rest rod CUDA action baseline failed; exit requires independent baseline and restore '
            'qualification'),
    },
)


# --- FBA: the native solver and the MuJoCo coupler share the fba block; its rules run whenever the block is set.
# SceneConfig checks the block types before these rules.
def _fba_native(scene):
    return primary(scene) is FBA


def _fba_shape_entities(scene):
    names = {s.name for s in scene.statics} | {b.name for b in scene.bodies} | {r.name for r in scene.model_robots} \
        | {o.name for o in scene.objects}
    if scene.implicit_ground:
        names.add('ground')
    return all(r.entity in names for r in scene.fba.shape_particle_radius)


def _fba_damping(scene):
    return not (any(c.tri_kd or c.edge_kd or (c.slab and c.slab.core_damping) for c in scene.cloths)
                or any(s.stiffness_damping for s in scene.softs))


def _fba(rule):
    return lambda s: s.fba is None or rule(s)


def _fba_coupled(rule):
    # Robot grasp rows require full Schur mode; its partitioned tail uses lite. The one-substep exchange needs >= 4
    # substeps with compliant contacts, and lambda_cap would truncate the contact force.
    return lambda s: s.fba is None or not s.fba_coupling or rule(s)


FBA = SolverInfo(
    id='fba', kind='solver', config_field='solver',
    entities=('bodies', 'cloths', 'softs', 'statics'),
    rules={
        'config': ScopeRule(lambda s: not (_fba_native(s) and s.fba is None),
                            'solver=fba requires explicit fba configuration'),
        'coupling_config': ScopeRule(lambda s: s.fba_coupling is None or s.fba is not None,
                                     'fba_coupling requires typed fba configuration'),
        'couplers': ScopeRule(_fba(lambda s: s.host is None and s.one_way is None and s.self_contact is None),
                              'fba conflicts with host, one_way and VBD self_contact'),
        'entities': ScopeRule(_fba(lambda s: not (s.rods or s.robots)),
                              'FBA does not support native rods or legacy robots'),
        'deformables': ScopeRule(_fba(_deformables), 'ARS FBA requires deformable particles'),
        'native_coupling': ScopeRule(
            _fba(lambda s: not _fba_native(s) or not (s.fba_coupling is not None or s.model_robots)),
            'native FBA excludes coupling and robots'),
        'native_rigid': ScopeRule(
            _fba(lambda s: not _fba_native(s) or not (s.bodies and (not s.fba.friction
                                                                    or s.fba.nsn_schur_mode != 'full'))),
            'native FBA rigid contacts require friction and full Schur mode'),
        'combination': ScopeRule(
            _fba(lambda s: _fba_native(s) or ('fba_coupling' in primary(s).attaches and s.fba_coupling is not None
                                              and bool(s.bodies or s.model_robots or s.objects))),
            'FBA combination requires MuJoCo, rigid entities and explicit fba_coupling'),
        'damping': ScopeRule(
            _fba(_fba_damping),
            'FBA does not consume VBD damping; set it to zero and choose fba.rayleigh_alpha/beta explicitly'),
        'shape_entity': ScopeRule(_fba(_fba_shape_entities), 'unknown FBA shape entity'),
        'shape_radius': ScopeRule(_fba(lambda s: not any(r.radius > min(c.particle_radius for c in s.cloths + s.softs)
                                                         for r in s.fba.shape_particle_radius)),
                                  'FBA shape radius exceeds smallest particle radius'),
        'contact_group': ScopeRule(_fba(lambda s: all(n in {c.name for c in s.cloths + s.softs}
                                                      for g in s.fba.self_contact_groups for n in g.entities)),
                                   'unknown FBA contact group entity'),
        'coupling_schur': ScopeRule(_fba_coupled(lambda s: s.fba.nsn_schur_mode == 'full'),
                                    'FBA coupling requires fba.nsn_schur_mode=full (lite cannot carry a grasped load)'),
        'coupling_substeps': ScopeRule(
            _fba_coupled(lambda s: s.fba_coupling.direction == 'one_way' or not (type(s.substeps) is int and s.substeps < 4)),
            'FBA two_way coupling requires substeps >= 4 (the delayed two-way exchange is unstable below; one_way runs at '
            'any)'),
        'coupling_lambda_cap': ScopeRule(_fba_coupled(lambda s: s.fba.lambda_cap is None),
                                         'FBA coupling forbids fba.lambda_cap (it truncates contact forces)'),
    },
    features={'process_worlds': (PROCESS_EVIDENCE + 'test_fba_cloth_matches_single_worlds',)},
    scope_evidence={'coupling_substeps': (EVIDENCE + 'FBAOneWayTwoSubsteps.test_two_substeps_match_four',)},
    refused_features={
        'cuda_graph': 'FBA requires outer eager execution; disable control-step CUDA graph',
        'multi_world': 'FBA does not support Fleet or replicated worlds',
    },
    checkpoint={
        'guard': 'fba.complete_control_boundary.v1',
        'blocked': ('BLOCKED_MODE', 'fba', 'execution', 'FBA checkpoint requires single-world outer eager execution'),
    },
    effects=('fba',),
)

FBA_COUPLING = SolverInfo(
    id='fba_coupling', kind='coupler', config_field='fba_coupling',
    entities=('cloths', 'softs', 'statics'),
    attaches=('mujoco',),
    refusal_codes={'cpu_worlds': 'coupled_solver'},
    effects=('fba',),
)

# --- OneWay: MuJoCo rigid bodies drive VBD cloths and tet volumes (one particle solve).
ONE_WAY = SolverInfo(
    id='one_way', kind='coupler', config_field='one_way',
    entities=('cloths', 'softs'),
    attaches=('mujoco', 'particle_iteration'),
    features={'self_contact': ('tests/integration/test_one_way_self_contact.py::OneWaySelfContactVBD.'
                               'test_folded_layer_rests_on_lower_layer',)},
    conditions={'self_contact': _cloth_only},
    rules={
        'one_way': ScopeRule(lambda s: s.one_way is None or (
            'one_way' in primary(s).attaches and bool(s.bodies or s.model_robots or s.objects) and not s.robots
            and not s.rods and _deformables(s) and not (s.cloths and s.softs and s.vbd_backend != 'vbd')),
            'one_way requires MuJoCo rigid bodies (bodies, model_robots or objects) driving cloths or softs, '
            "without legacy robots or rods; cloths with softs run on vbd_backend 'vbd'"),
    },
    scope_evidence={'one_way': (EVIDENCE + 'OneWayMixedDomains.test_cloth_and_tet_in_one_scene',
                                EVIDENCE + 'OneWayMixedDomains.test_cloth_and_tet_under_net_force')},
    refusal_codes={'cpu_worlds': 'coupled_solver'},
    options=('cloth_coupling',),
    checkpoint={
        'guard': 'one_way.control_boundary.v1',
        'blocked': ('BLOCKED_COMBINATION', 'one_way', 'exchange',
                    'OneWay requires native rigid plus VBD particles without Host, rods or self-contact'),
        'particles_guard': 'vbd.external_rigid_particles.v1',
        'net_force_blocked': ('BLOCKED_COMPONENT', 'one_way', 'net_force',
                              'the lagged cloth net-force feed is not part of the OneWay exchange'),
    },
)


# --- Host: SuperDex couples one deformable actor to MuJoCo (built by the compiler, run as the host effect).
def _host(rule):
    return lambda s: s.host is None or rule(s)


def _host_exchange(scene):
    m = scene.host.exchange_substeps
    return m is None or not (type(scene.substeps) is not int or scene.substeps < 1 or scene.substeps % m
                             or scene.host.substeps % (scene.substeps // m))


def _host_legs(scene):
    if not scene.rods or scene.host.stress_free is None or scene.host.stress_free == 'straight':
        return True
    rod, free = scene.rods[0], scene.host.stress_free
    nodes = rod.nodes or tuple(tuple(a + (rod.length * i / rod.segments) * v / math.sqrt(sum(x * x for x in rod.direction))
                                     for a, v in zip(rod.start, rod.direction)) for i in range(rod.segments + 1))
    length = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return not (len(free) != len(nodes) or any(abs(length(a, b) - length(c, d)) > 1e-6
                                               for a, b, c, d in zip(nodes, nodes[1:], free, free[1:])))


HOST = SolverInfo(
    id='host', kind='coupler', config_field='host',
    entities=('cloths', 'softs', 'rods', 'statics'),
    attaches=('mujoco',),
    scope_evidence={'statics': (EVIDENCE + 'HostCylinderMirror.test_sponge_rests_on_cylinder',
                                EVIDENCE + 'HostCylinderMirror.test_off_centre_drop_slides_off_along_the_normal')},
    rules={
        'host': ScopeRule(_host(lambda s: 'host' in primary(s).attaches and bool(s.bodies or s.model_robots)
                                and not s.robots and not s.one_way and not s.self_contact),
                          'host requires MuJoCo free boxes or imported robots, without other couplers'),
        'exchange': ScopeRule(_host(_host_exchange), 'host exchange requires N divisible by m and H divisible by N/m'),
        'actor': ScopeRule(_host(lambda s: len(s.cloths) + len(s.softs) + len(s.rods) == 1),
                           'host supports exactly one deformable actor'),
        'contact_points': ScopeRule(_host(lambda s: not (s.host.feedback in ('contact_points', 'contact_impulse')
                                                         and s.model_robots)),
                                    'contact_points feedback with imported robots is not qualified: the scene-body '
                                    'reference it is judged against is unstable (docs/known-gaps.md KG-CLOTH-011)'),
        'contact_impulse': ScopeRule(_host(lambda s: not (s.host.feedback == 'contact_impulse' and not s.softs)),
                                     'contact_impulse requires a tet actor (soft volume): on a shell it runs but '
                                     'cannot be qualified, its tet reference is unstable (docs/known-gaps.md KG-CLOTH-011)'),
        'slab': ScopeRule(_host(lambda s: not (s.cloths and s.cloths[0].slab)),
                          'host slab is not supported: the shell actor passes only surface triangles, not the '
                          "slab's tetrahedra; use a membrane cloth or a soft volume"),
        'friction_falloff': ScopeRule(_host(lambda s: not (s.cloths and s.host.friction_falloff is not None)),
                                      'shell friction_falloff not supported by this actor adapter'),
        'soft_material': ScopeRule(
            _host(lambda s: not (s.softs and (s.host.young is not None or s.host.stress_free is not None))),
            'soft material belongs to SoftGrid'),
        'stress_free': ScopeRule(_host(lambda s: not (s.cloths and s.host.stress_free is not None)),
                                 'stress_free requires rod'),
        'legs': ScopeRule(_host(_host_legs), 'stress_free leg mismatch'),
    },
    checkpoint={
        'guard': 'host.native_tet_control_boundary.v1',
        'exchange_guard': 'host.contact_exchange_control_boundary.v1',
        'permanent_guard': 'host.permanent_tet_boundaries.v1',
        'actor_blocked': ('BLOCKED_COMBINATION', 'host', 'actor', 'adapter requires one tet actor with MuJoCo'),
        'graph_blocked': ('BLOCKED_MODE', 'host', 'exchange_graph',
                          'Host feedback requires an actual supported graph execution path'),
        'threads_blocked': ('BLOCKED_MODE', 'host', 'threads', 'native restore contract requires one thread'),
    },
    effects=('host',),
)


# --- Particles: particle materials on MuJoCo, one-way or two-way (particle_options.coupling) (liquid PBF, plastic MPM; PARTICLE_SOLVERS below). SceneConfig.from_dict checks the document before parsing
# it, so a 'scene' here may be a namespace of the document's keys: a missing key reads as None.
def _pbf_absent(key):
    def absent(scene):
        present = getattr(scene, key, None)
        return not (present is not None if key in ('host', 'one_way', 'fba', 'num_worlds') else bool(present))
    return absent


PBF_EXCLUDES = ('cloths', 'softs', 'rods', 'one_way', 'host', 'fba', 'num_worlds')
PBF_EVIDENCE = 'tests/integration/test_particles_pbf.py::LiquidIntegration.'
PBF = SolverInfo(
    id='particles', kind='coupler', config_field='particles',
    entities=('particles',),
    attaches=('mujoco',),
    features={'cuda_graph': (PBF_EVIDENCE + 'test_static_tank', PBF_EVIDENCE + 'test_thin_wall_pour')},
    # Water in a static tank (CPU and CUDA) and poured from a tilted cup into a receiver, measured by liquid volume.
    scope_evidence={'particles': (PBF_EVIDENCE + 'test_cpu_tank', PBF_EVIDENCE + 'test_static_tank',
                                  PBF_EVIDENCE + 'test_thin_wall_pour')},
    rules={key: ScopeRule(_pbf_absent(key), f'particles cannot be combined with {key}') for key in PBF_EXCLUDES},
    # Checkpoints save the particle solver's carried state (world.physics.core.particles.checkpoint) beside the MuJoCo and
    # Newton State providers; restore continues PBF and MPM bit for bit on one device.
    checkpoint={'guard': 'particles.control_boundary.v1'},
)

# --- VBD particle iterations (SceneConfig.vbd_backend).
VBD_ITERATION = SolverInfo(id='vbd', kind='particle_iteration', config_field='vbd_backend',
                           entities=('cloths', 'softs', 'rods'),
                           features={'process_worlds': (PROCESS_EVIDENCE + 'test_vbd_cloth_matches_single_worlds',)})
NEDO = SolverInfo(
    id='nedo', kind='particle_iteration', config_field='vbd_backend',
    entities=('cloths', 'softs'),
    features={'self_contact': ('tests/integration/test_one_way_self_contact.py::OneWaySelfContactNeDO.'
                               'test_folded_layer_rests_on_lower_layer',)},
    conditions={'self_contact': _cloth_only},
    scope_message="vbd_backend 'nedo' steps VBD particles only: solver 'vbd' without rods, or one_way",
    options=('particle_body_dat', 'nedo_iterations'),
    checkpoint={'blocked': ('BLOCKED_COMPONENT', 'nedo', 'history',
                            'experimental NeDO keeps its optimizer history outside State')},
)

# --- Particle material solvers: coupler 'particles' runs each material group's solver (a composite when materials select both).
PBF_MATERIAL = SolverInfo(
    id='pbf', kind='particle_solver', config_field='particles', entities=('particles',),
    features={'cuda_graph': ('tests/integration/test_particles_pbf.py::LiquidIntegration.test_static_tank',)})
# Newton implicit MPM: elasto-viscoplastic dough (von Mises yield stress, Bingham viscosity) keeps a press dent;
# Drucker-Prager grains (sand, rice, beans) pour from a cup. Dough stays experimental (its material limits).
MPM_MATERIAL = SolverInfo(
    id='mpm', kind='particle_solver', config_field='particles', entities=('particles',),
    features={'cuda_graph': ('tests/integration/test_particles_granular.py::GranularPour.test_pour_keeps_grains_in_cups',)},
    scope_evidence={'particles': ('tests/integration/test_soft_plasticity.py::DoughPress.test_press_leaves_a_dent',
                                  'tests/integration/test_particles_granular.py::GranularPour.test_pour_keeps_grains_in_cups')})
PARTICLE_SOLVERS = {i.id: i for i in (PBF_MATERIAL, MPM_MATERIAL)}

SOLVERS = {i.id: i for i in (MUJOCO, VBD, XPBD, FBA, ONE_WAY, HOST, FBA_COUPLING, PBF)}
SOLVER_IDS = frozenset(i.id for i in SOLVERS.values() if i.kind == 'solver')
ITERATIONS = {i.id: i for i in (VBD_ITERATION, NEDO)}
UNSUPPORTED = SolverInfo(id='', kind='solver', config_field='solver')


def solver_row(name):
    """The solver row called name, or UNSUPPORTED."""
    return SOLVERS[name] if isinstance(name, str) and name in SOLVER_IDS else UNSUPPORTED


def primary(scene):
    return solver_row(scene.solver)


def couplers(scene):
    """The coupler rows the scene sets (a non-empty value) that its primary accepts."""
    first = primary(scene)
    return [row for row in SOLVERS.values() if row.kind == 'coupler' and row.id in first.attaches
            and getattr(scene, row.config_field, None)]


def active(scene):
    """Primary, couplers and, when one of them runs a particle iteration, the iteration row."""
    rows = [primary(scene), *couplers(scene)]
    if any('particle_iteration' in row.attaches for row in rows) and scene.vbd_backend in ITERATIONS:
        rows.append(ITERATIONS[scene.vbd_backend])
    return rows


def provides(scene, capability):
    """True when an active row provides the entity kind or feature here (its condition, if any, holds). A particle
    iteration adds features only: the row that runs it sets the entity scope."""
    return any((capability in row.features or row.kind != 'particle_iteration' and capability in row.entities)
               and (capability not in row.conditions or row.conditions[capability](scene)) for row in active(scene))


def _refuse(key, scene=None):
    """Raises REQUIREMENTS[key]; with the scene, {rows} names its solver and couplers, {entities} its entity kinds."""
    message = REQUIREMENTS[key]
    if scene is not None:
        rows = ', '.join(row.id for row in couplers(scene))
        rows = f'solver {scene.solver} ' + (f'with {rows}' if rows else 'without a coupler')
        entities = ', '.join(k for k in ENTITY_KINDS if k != key and getattr(scene, k, None))
        message = message.format(rows=rows, entities=entities and f' together with {entities}')
    raise ValueError(message)


def check_rules(scene, row):
    """Raises the message of the first of the row's rules the scene fails."""
    for holds, message in row.rules.values():
        if not holds(scene):
            raise ValueError(message)


def require(scene, *kinds):
    """Each kind (entity kind or feature) the scene sets must be provided by an active row."""
    for kind in kinds:
        if getattr(scene, kind) and not provides(scene, kind):
            _refuse(kind, scene)


def check_pbf(scene):
    """Particle entities (PBF, MPM, or composite) in a SceneConfig, or in a namespace of a scene document's keys."""
    if 'particles' not in primary(scene).attaches:
        _refuse('particles')
    check_rules(scene, PBF)


def check_objects(scene):
    require(scene, 'objects')
    check_rules(scene, MUJOCO)


def check_cables(scene):
    """The cable rules of the MuJoCo row (CABLE_EXCLUDES and the discrete integrator they need)."""
    for key in ('cable_scene', 'cable_integrator', 'discrete_integrator'):
        holds, message = MUJOCO.rules[key]
        if not holds(scene):
            raise ValueError(message)


def check_solver_options(scene):
    options = scene.solver_options
    used = {f.name for f in fields(options) if f.name != 'nonfinite' and getattr(options, f.name) not in (None, ())
            and not (f.name == 'deterministic' and options.deterministic == 'off')}
    if used.difference(primary(scene).options):
        _refuse('solver_options')


def check_cloth_uipc(scene):
    if 'cloth_uipc' not in primary(scene).effects:
        _refuse('cloth_uipc')


def check_solver(scene):
    if scene.solver not in SOLVER_IDS:
        _refuse('solver')


def check_native(scene):
    """Kinds only the primary simulates (no coupler adds rigid bodies or legacy robots), under its conditions."""
    row = primary(scene)
    for kind in ('robots', 'bodies'):
        if getattr(scene, kind) and (kind not in row.entities or kind in row.conditions and not row.conditions[kind](scene)):
            _refuse(kind)


def check_iteration(scene):
    if scene.vbd_backend not in ITERATIONS:
        _refuse('vbd_backend')
    row = ITERATIONS[scene.vbd_backend]
    hosted = any('particle_iteration' in r.attaches for r in (primary(scene), *couplers(scene)))
    if row.id != DEFAULT_ITERATION and (not hosted or any(getattr(scene, kind) and kind not in row.entities
                                                          for kind in ('cloths', 'softs', 'rods'))):
        raise ValueError(row.scope_message)


def check_nedo_options(scene):
    options = ITERATIONS[scene.vbd_backend].options
    if scene.nedo_iterations is not None and 'nedo_iterations' not in options:
        _refuse('nedo_iterations')
    if scene.particle_body_dat != 'all' and 'particle_body_dat' not in options:
        _refuse('particle_body_dat')


def check_cloth_coupling(scene):
    if scene.cloth_coupling != 'one_way' and not any('cloth_coupling' in row.options for row in couplers(scene)):
        _refuse('cloth_coupling')
