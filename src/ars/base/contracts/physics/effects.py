"""Physics effects: what each one is (EFFECTS, pure data) and the hooks Execution calls on the live objects (Effect).

An effect is one solver, one coupling between solvers, or one stage that changes physical state. Its live object is
built in world.physics (world.physics.core.registry.build_effects); Execution calls its hooks at fixed schedule points, in
list order. A composite solver stays the solver: its coupling runs inside its own step.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class EffectInfo:
    name: str
    kind: str  # 'solver' | 'coupling' | 'stage'
    config_field: str  # the SceneConfig field that turns it on; '' when the registry decides from several fields
    pair: tuple = ()  # couplings: the two solvers
    direction: str = ''  # couplings: 'one_way' | 'two_way' | 'config'
    reads: tuple = ()  # Newton Model/State field names read while stepping
    writes: tuple = ()  # Newton Model/State/Control field names written while stepping
    multi_world: bool = False
    cuda_graph: bool = True
    checkpoint: bool = False
    checkpoint_evidence: tuple = ()  # tests that restore it mid-run and compare with the uninterrupted run
    captree: tuple = ()  # capability-tree node ids
    tools: tuple = ()
    render_channel: str = ''  # agent tool names
    # Self-check declarations (rubric EFF items; their defaults mean "not declared", never a pass):
    devices: tuple = ('cpu', 'cuda')  # the devices it runs on
    restore: str | None = None  # 'bitwise' | 'spread': a mid-trial checkpoint restore continues the run (EFF-07)
    determinism: str = 'spread'  # 'bitwise': reruns on one device give identical state (EFF-08)
    render_support: tuple = ()  # ((renderer, True | 'what it does not draw'), ...) for each RENDERERS name (EFF-06a)
    invariants: tuple = ()  # the INVARIANT_KEYS its Effect.invariants() publishes in every health sample


# The keys an Effect.invariants() row may hold (each optional; the rubric EFF checkers, checks/effects.py, read them):
# finite {name: array}; ledger [{quantity, unit, initial, parts: {name: value}, sources, sinks, tol_abs}];
# bounds [{signal, unit, value, limit, limit_source, window: 'rest' | 'manipulation'}];
# rest {entity: {p95_speed_mps, centroid_m}}; transitions [{kind, step, measured: {...}, required: {...}}];
# drawn {entity: {pieces, physical_pieces, shell_offset_m, cell_m, volume_ratio}};
# params [{path, unit, value, prior_range: [lo, hi], material, evidence_level}].
# A declared key published empty says the effect's state holds nothing of that kind (the EFF row is then n/a for it).
INVARIANT_KEYS = ('finite', 'ledger', 'bounds', 'rest', 'transitions', 'drawn', 'params')
# The keys every EFF row reads (EFF-02, -03/-04, -05, -09, -06b): an effect with state of its own declares each.
SELF_CHECK_KEYS = ('ledger', 'bounds', 'rest', 'transitions', 'drawn')
# The Model/State/Control fields whose writes while stepping move bodies or particles: an active effect writing one of
# them is physics a native rigid MuJoCo export does not carry (world.physics.probes.stability.unrepresented).
STEP_STATE = ('body_q', 'body_qd', 'body_f', 'joint_q', 'joint_qd', 'joint_f', 'particle_q', 'particle_qd')
RENDERERS = ('nyx', 'ovrtx')  # the seal and agent renderers EFF-06a judges
TRANSITION_KINDS = ('cut', 'engage', 'snap', 'ratchet', 'layer', 'rule_release', 'peel')
EMPTY = dict(finite={}, ledger=[], bounds=[], rest={}, transitions=[], drawn={}, params=[])


def declared_rows(info, row):
    """An effect's health row: what its invariants() returned, every other key its EffectInfo declares published empty
    (the effect claims its state holds nothing of that kind)."""
    return {**{key: type(EMPTY[key])() for key in getattr(info, 'invariants', ()) or () if key in EMPTY}, **row}

# Kinematic particle boundaries (world.physics.effects.common.particle_constraints.particle_constraints): fixed and pinned particle sets held on
# a pose (moving with it); the boundary commands (Execution.particle_boundary) act on them. With FBA they follow FBA's
# pin targets and FBA commits them. Built for the declared particle sets of a single-world scene without Host.
PARTICLE_CONSTRAINTS = EffectInfo(
    name='particle_constraints', kind='stage', config_field='',
    writes=('particle_q', 'particle_qd', 'particle_mass', 'particle_inv_mass'), checkpoint=True,
    render_support=(('nyx', True), ('ovrtx', True)),
    invariants=SELF_CHECK_KEYS)

# SuperDex deformable host (world.physics.backends.superdex.stage): one tet/shell actor simulated by SuperDex next to MuJoCo.
# It stages the host wrench into body_f at the start of each substep, exchanges with the host after each native
# block (exchange_substeps) or once per control step, publishes the host particles into Newton state, and owns the
# particle boundary commands. Single world.
HOST = EffectInfo(
    name='host', kind='coupling', config_field='', pair=('mujoco', 'superdex'), direction='two_way',
    reads=('body_q', 'body_qd'), writes=('body_f', 'particle_q', 'particle_qd'), checkpoint=True,
    render_support=(('nyx', True), ('ovrtx', True)),
    invariants=SELF_CHECK_KEYS)

# VBD self-contact (world.physics.backends.vbd.self_contact): rebuilds the BVH at each control boundary and turns a
# silently clamped contact buffer into a capacity fault. Its history is part of the VBD particle provider.
SELF_CONTACT = EffectInfo(
    name='self_contact', kind='stage', config_field='self_contact', reads=('particle_q',), checkpoint=True,
    invariants=SELF_CHECK_KEYS)

# Axial release rules and the object behaviour sidecar (world.physics.effects.common.scene_rules.rules): adds the behaviour wrench
# to body_f in each substep and, after each control step, fires rules and runs the behaviour script (writes MuJoCo
# eq_active and joint targets, not Newton state). Built for SceneConfig.rules or .behavior.
SCENE_RULES = EffectInfo(
    name='scene_rules', kind='stage', config_field='', reads=('body_q',), writes=('body_f',), checkpoint=True,
    invariants=SELF_CHECK_KEYS)

# FBA cloth/soft solver, standalone (solver='fba') or two-way with MuJoCo through FBACoupler (fba_coupling): the
# coupling runs inside the coupler's step, so one effect covers both, with one checkpoint provider for the solver,
# the coupler and the particle boundaries.
FBA = EffectInfo(
    name='fba', kind='solver', config_field='fba', pair=('mujoco', 'fba'), direction='config',
    reads=('particle_q', 'particle_qd', 'body_q', 'body_qd', 'particle_mass', 'particle_inv_mass'),
    writes=('particle_q', 'particle_qd', 'body_q', 'body_qd', 'body_f'),
    cuda_graph=False, checkpoint=True, captree=('3.2.1.1', '3.2.2.1', '3.2.2.3'),
    render_support=(('nyx', True), ('ovrtx', True)),
    invariants=SELF_CHECK_KEYS)

# Rigid cutting (world.scene.cutting, world.physics.effects.common.cutting): the single-world cutting wrapper cuts at control boundaries
# and rebuilds the model; this effect holds the cut state (pieces, kerfs, openings, blade edges) for its checkpoint
# provider. A restore into another topology first rebuilds the pieces from the saved cut history.
CUTTING = EffectInfo(
    name='cutting', kind='stage', config_field='cuttables', checkpoint=True,
    checkpoint_evidence=('tests/integration/test_cut_wipe_checkpoints.py::CutCheckpoints.test_restore_continues_bit_identical',),
    captree=('3.5.1',),
    invariants=SELF_CHECK_KEYS)

# Cable cutting (world.scene.cable_cutting, world.physics.effects.common.cutting.cables): after each control step the wrapper reads the
# flex contacts of the cuttable cables; a cutter pressing hard enough splits the cable piece and the model is rebuilt
# with the vertex state carried over. This effect holds the pieces and cut history for its checkpoint provider (the
# native provider saves the vertex state); a restore into another topology first rebuilds the pieces from the history.
CABLE_CUTTING = EffectInfo(
    name='cable_cutting', kind='stage', config_field='cables', checkpoint=True,
    checkpoint_evidence=('tests/integration/test_cable_cutting.py::CableCutting.test_checkpoint_across_cut_bit_identical',),
    captree=('3.5.2',),
    invariants=SELF_CHECK_KEYS)
# Contamination fields on rigid surfaces. The checkpoint saves each field's texel mask; restore bumps the stroke counter
# so published masks refresh.
WIPING = EffectInfo(
    name='wiping', render_channel='stains', kind='stage', config_field='contaminated_surfaces',
    reads=('body_q', 'body_qd', 'particle_qd', 'shape_body', 'shape_transform', 'body_com'), checkpoint=True,
    checkpoint_evidence=('tests/integration/test_cut_wipe_checkpoints.py::WipeCheckpoints.test_restore_continues_bit_identical',),
    captree=('3.1.1',), tools=('ars_surface_state', 'ars_scene_set_contamination'),
    render_support=(('nyx', True), ('ovrtx', 'stain updates after the stage is created')),
    invariants=SELF_CHECK_KEYS)

# libuipc cloth (world.physics.backends.uipc.cloth): mirrors the collider bodies into libuipc before each control step and adds
# the cloth's contact wrench to body_f in every substep. On the tree as libuipc cloth (3.2.1.2; ars_scene_set_deformables
# defaults to it for plain cloth), embroidery (3.2.1.4: needles, threads, hooped and punctureable fabric, written into
# the scene file), adhered films (3.2.1.7: cohesive-zone peel, world.physics.effects.uipc.films) and bonded fruit
# rinds peeled by hand (3.2.1.8: world.physics.effects.uipc.rind).
CLOTH_UIPC = EffectInfo(
    name='cloth_uipc', render_channel='geometry', kind='coupling', config_field='cloth_uipc', pair=('mujoco', 'uipc'), direction='two_way',
    reads=('body_q', 'body_qd', 'body_com', 'shape_body', 'shape_transform', 'shape_scale', 'shape_type'),
    writes=('body_f',), checkpoint=True, captree=('3.2.1.2', '3.2.1.4', '3.2.1.7', '3.2.1.8'),
    render_support=(('nyx', True), ('ovrtx', True)), devices=('cuda',),
    checkpoint_evidence=('tests/integration/test_peeling.py::PeelingTest.test_pull_restore',),
    invariants=('finite',) + SELF_CHECK_KEYS)

# Liquid volumes (world.physics.effects.common.liquid_forces): buoyancy and drag on scene bodies and objects, added to body_f at the start
# of each substep; stateless. Built for SceneConfig.fluid.liquids. MuJoCo's medium drag (solver_options, fluid.ellipsoids)
# runs inside the solver and needs no effect.
# 2D container free-surface advection layers coupled to 3D PBF streams (world.physics.effects.common.surface_fluid.effect).
# Absorption & two-way weight run inside ParticleCoupler.step (CUDA-graph safe); after_control advances the 2D PDE
# once per control step. State is checkpointed by ParticleSolverCheckpoint.
SURFACE_FLUID = EffectInfo(
    name='surface_fluid', render_channel='fluid_meshes', kind='stage', config_field='particle_options',
    reads=('body_q',), writes=(), render_support=(('nyx', True), ('ovrtx', 'live surface-fluid texture updates')),
    cuda_graph=True, checkpoint=True,
    checkpoint_evidence=('tests/integration/test_surface_fluid.py::SurfaceFluidIntegrationTest.test_mid_pour_checkpoint_restore_is_bit_identical',),
    captree=('3.3.5',),
    invariants=SELF_CHECK_KEYS)

# General particle lifecycle (world.physics.core.particles.lifecycle): age-based expiry (evaporation/mist/spray), sink
# regions and absorbent bodies/towels, and per-liquid volume bookkeeping. Built whenever a scene declares particle
# max_age_s, particle_options.sinks, or consuming deposit rules on contaminated_surfaces.
POROUS_ABSORPTION = EffectInfo(
    name='porous_absorption', kind='stage', config_field='porous_bath', checkpoint=True,
    checkpoint_evidence=('tests/integration/test_porous_absorb.py::PorousAbsorption.test_dip_squeeze_restore',),
    captree=('3.2.2.5',),
    invariants=SELF_CHECK_KEYS)

PARTICLE_LIFECYCLE = EffectInfo(
    name='particle_lifecycle', kind='stage', config_field='',
    reads=('body_q',), writes=(),
    cuda_graph=False, checkpoint=True,
    checkpoint_evidence=('tests/integration/test_wipe_coexist.py::WipeCoexistTests.test_11_checkpoint_mid_absorb_bit_identical',),
    invariants=SELF_CHECK_KEYS)

PASSIVE_FORCE = EffectInfo(
    name='passive_force', kind='stage', config_field='passive_forces', reads=('body_q', 'joint_q', 'body_com'),
    writes=('body_f',), checkpoint=True, captree=('3.4.9',),
    checkpoint_evidence=('tests/integration/test_passive_forces.py::PassiveForceTests.test_detent_click_restore',),
    invariants=SELF_CHECK_KEYS)

FLUID = EffectInfo(
    name='fluid', kind='stage', config_field='fluid',
    reads=('body_q', 'body_qd', 'body_com', 'body_mass', 'body_inertia'), writes=('body_f',),
    multi_world=True, checkpoint=True, captree=('3.3.3',),
    invariants=SELF_CHECK_KEYS)

# Mecanum/omni roller axles (world.physics.effects.common.roller_axes): before each MuJoCo solve, turns every roller's joint
# axis with its hub angle (MuJoCo model jnt_axis, not Newton state); built for physics-mode bases with rollers.
ROLLER_AXES = EffectInfo(
    name='roller_axes', kind='stage', config_field='', reads=('joint_q',), multi_world=True, checkpoint=True,
    invariants=SELF_CHECK_KEYS)

# The robot control stack (world.physics.control.stack, base.contracts.robots.control): before each substep, every
# stack-driven robot's interpolation writes its actuator inputs (control ctrl, not Newton state) and the gravity
# feed-forward adds joint forces; resets hold the reset inputs; its checkpoint provider saves the interpolation state.
# Built for imported robots.
CONTROL_STACK = EffectInfo(
    name='control_stack', kind='stage', config_field='model_robots', multi_world=True, checkpoint=True,
    writes=('joint_f',), invariants=SELF_CHECK_KEYS)

# The simulated motors of the robots (world.physics.effects.mujoco.motors, base.contracts.robots.motor_state): before each substep
# the actuator force range of the live MuJoCo model is cut to the current the motor may carry now, after it the actuator
# forces heat the motors and the device's protection acts. Built when a robot entry sets motor_model.
MOTORS = EffectInfo(
    name='motors', kind='stage', config_field='', multi_world=True, checkpoint=True,
    checkpoint_evidence=('tests/integration/test_motor_model.py::MotorModel.test_checkpoint_continues_bit_identical',),
    invariants=SELF_CHECK_KEYS)

# Contact-driven writing and shared absorbent wet-surface canvas (world.physics.effects.common.writing):
# reads generic rigid/shell contacts and liquid particles into a multi-channel TexelAtlas with an exact int64 nL
# ledger, publishes dynamic surface textures to renderers, and softens absorbent cloth edges via generic hooks.
# Its key displays turn object-joint key presses into text drawn on a rigid box face (shape surface textures).
WRITING = EffectInfo(
    name='writing', kind='stage', config_field='writing',
    reads=('body_q', 'body_qd', 'shape_body', 'shape_transform', 'body_com'), checkpoint=True,
    checkpoint_evidence=('tests/unit/test_writing.py::WritingUnitTest.test_checkpoint_round_trip',
                         'tests/integration/test_key_display.py::KeyDisplayRun.test_checkpoint_restores_text'),
    captree=('3.1.8', '3.1.9', '3.1.10'),
    render_support=(('nyx', True), ('ovrtx', 'ink texture updates')),
    invariants=SELF_CHECK_KEYS)

PEELING = EffectInfo(
    name='peeling', render_channel='geometry', kind='stage', config_field='peeling', reads=('body_q', 'body_com'), writes=('body_f',),
    checkpoint=True, captree=('3.5.3',), render_support=(('nyx', True), ('ovrtx', True)),
    checkpoint_evidence=('tests/integration/test_peeling.py::PeelingTest.test_shave_restore',),
    invariants=SELF_CHECK_KEYS)

THERMAL = EffectInfo(
    name='thermal', kind='stage', config_field='thermal', reads=('body_q', 'particle_q', 'particle_flags'),
    checkpoint=True, captree=('3.3.12',),
    checkpoint_evidence=('tests/integration/test_thermal_field.py::ThermalField.test_pan',),
    invariants=SELF_CHECK_KEYS)

GAS = EffectInfo(name='gas', kind='stage', config_field='gas', reads=('body_q',), checkpoint=True,
                 captree=('3.3.16',), checkpoint_evidence=(
                     'tests/integration/test_gas_particles.py::GasLid.test_ledger_and_replay',),
    invariants=SELF_CHECK_KEYS)

# Default schedule. A temperature-driven phase change runs after its field update.
EFFECTS = (PARTICLE_CONSTRAINTS, HOST, SELF_CONTACT, SCENE_RULES, FBA, POROUS_ABSORPTION, CUTTING, CABLE_CUTTING, WIPING, CLOTH_UIPC, WRITING, PEELING,
           PASSIVE_FORCE, FLUID, SURFACE_FLUID, PARTICLE_LIFECYCLE, THERMAL, GAS, ROLLER_AXES,
           CONTROL_STACK, MOTORS)



def declaration_issues(info):
    """What is malformed in an EffectInfo's self-check declarations (empty when they are well formed)."""
    issues = []
    if not info.devices or set(info.devices) - {'cpu', 'cuda'}:
        issues.append(f'devices {info.devices!r}')
    if info.restore not in (None, 'bitwise', 'spread'):
        issues.append(f'restore {info.restore!r}')
    if info.determinism not in ('bitwise', 'spread'):
        issues.append(f'determinism {info.determinism!r}')
    for row in info.render_support:
        if not (isinstance(row, tuple) and len(row) == 2 and row[0] in RENDERERS
                and (row[1] is True or isinstance(row[1], str) and row[1])):
            issues.append(f'render_support {row!r}')
    issues += [f'invariants key {key!r}' for key in info.invariants if key not in INVARIANT_KEYS]
    return issues


# The Effect methods Execution calls at its fixed schedule points (Execution keeps, per hook, the bound methods of the
# effects that override it).
HOOKS = ('before_control', 'before_forces', 'before_substep', 'before_solve', 'after_substep', 'exchange', 'after_control',
         'check', 'reset', 'invalidate_graph', 'close')


class Effect:
    """No-op hooks. Execution calls only the hooks a subclass overrides."""
    info: EffectInfo
    # True when the effect's particles are Newton state the native checkpoint provider captures (particle_q/qd/f).
    checkpoint_particles = False
    # True when the effect reads the device on the host every control step (a capacity check, an exchange), so
    # Execution cannot defer the device wait and the capacity and finite checks to the next boundary.
    checks_every_step = False
    # False when a failed boundary command may already have changed part of the boundaries (Execution then faults).
    boundary_transactional = True
    # Native substeps between two exchange() calls; a positive divisor of the scene's substeps. None: exchange() runs
    # once per control step, after the capacity check (and after the last native block when another effect sets it).
    # Several effects may set it: Execution steps native blocks of their greatest common divisor and calls each effect
    # at the end of its own blocks (world.physics.core.execution.exchange.ExchangePlan).
    exchange_substeps = None
    # True when exchange() projects the native rigid state onto a constraint (writes body_q/body_qd/joint_q/joint_qd
    # of exchange_bodies()). At a shared exchange boundary the projecting effects run first, then the others, each group
    # in schedule order; two projecting effects must write disjoint bodies.
    exchange_projects = False
    # True when the native blocks between this effect's exchanges must replay captured CUDA graphs when the execution
    # uses graphs (no eager fallback). Effects that leave it False run their exchanges between replayed blocks as well.
    exchange_graph = False

    def exchange_bodies(self):
        """The body indices a projecting exchange() writes (None: unknown, which composes with no other projection)."""
        return None

    def step_writes(self):
        """The fields this instance writes while stepping: its EffectInfo.writes unless it writes fewer in this scene."""
        return self.info.writes

    def carry_from(self, previous, mapping):
        """Restore topology-independent fields. Owners of remapped rows override this hook."""
        mapping.carry_checkpoint(previous, self)

    def particle_field(self, name, quantity):
        """Live per-parcel field for a named group, in the requested physical quantity."""
        return None

    def start(self, states):
        """Once, after every effect is built and before the warmup step."""
        pass

    def before_control(self, state):
        pass

    def before_forces(self, state, dt):
        """First in each substep, right after the forces are cleared (before the draggers and before_substep)."""
        pass

    def before_substep(self, state, dt):
        pass

    def before_solve(self, state):
        """After collision detection, right before the solver step of the substep."""
        pass

    def after_substep(self, state, dt):
        pass

    def exchange(self, state, dt, index, count):
        """After native block `index` of `count` blocks of this effect's exchange_substeps substeps (dt: one block);
        without exchange_substeps once per control step (index 0, count 1, dt: the control period)."""
        pass

    def after_control(self, state, dt):
        pass

    def check(self):
        pass

    def reset(self, states):
        pass

    def invalidate_graph(self):
        pass

    def close(self):
        """Releases native resources; Execution.close calls it once, before the graph invalidation hooks."""
        pass

    def boundary(self, action, entity, name, states, **values):
        """A particle boundary command (Execution.particle_boundary) on a declared particle set; returns its description.
        Only the effect that owns the scene's particle boundaries overrides it."""
        raise NotImplementedError

    def release_transient(self, states):
        """Releases every transient (not fixed) boundary; returns their names."""
        return []

    def checkpoint(self, execution, providers):
        """The checkpoint provider of this effect, or None when it has no state to checkpoint. `providers` are the
        solver providers already chosen ({namespace: provider})."""
        return None

    def cloud_splats(self):
        """Optional world positions, Gaussian radius, peak opacities and RGB tint."""
        return None

    def render(self):
        """Data the renderers draw (wiping: the contamination fields), or None."""
        return None

    def snapshot(self):
        """Keys merged into Execution.snapshot(), or None. Small JSON only; arrays go out as encoded fields."""
        return None

    def diagnostics(self):
        """Execution.diagnostics()[info.name], or None."""
        return None

    def invariants(self, state):
        """Self-check signals published in every health sample as effect_health[info.name] (keys: INVARIANT_KEYS, the
        ones info.invariants declares; a declared key it leaves out is published empty, declared_rows). Reads only:
        never changes the simulation; small host data (lists, numbers)."""
        return {}


def effect(execution, name):
    """The live effect `name` of an execution, or None."""
    return next((e for e in getattr(execution, 'effects', ()) if e.info.name == name), None)


def surface_effects(execution):
    return tuple(e for e in getattr(execution, 'effects', ())
                 if getattr(e, 'provides_surface', False) or getattr(e.info, 'render_channel', '') == 'geometry')


def render_channel(execution, channel):
    return next((e.render() for e in getattr(execution, 'effects', ())
                 if getattr(e.info, 'render_channel', '') == channel), None)
