"""Known native combinations only; model-level contact has one authority."""
import numpy as np
import warp as wp
import newton
from ars.base.contracts.scene.solver import DEFAULT_MUJOCO_OPTIONS, UnsupportedSolverOption
from ars.base.contracts.scene.rules import resolve
from ars.world.physics.effects.mujoco.adhesion import adhesion_contacts


# The constraint solver stays MuJoCo's default (Newton) on both backends. solver_options.constraint_solver="cg" is an
# opt-in for large, uncluttered free-body scenes on MuJoCo-Warp: Warp's Newton factorises a dense nv x nv Hessian per
# step whatever the Jacobian layout (256 free boxes: ~0.9 s vs 8.6 ms per step with CG on an RTX 5090), but CG did not
# converge on a cluttered mesh tabletop (iteration cap every step, resting objects drifting), and MuJoCo C's CG with
# the elliptic cone dropped grasped objects and threw pressed books.
# Friction cone and impedance ratio when a scene declares none: DEFAULT_MUJOCO_OPTIONS (base.contracts.scene.solver).
# Rigid contact stiffness for MuJoCo geoms that keep MuJoCo's default solref/solimp: the stiffest the physics substep
# allows (timeconst = 2 x substep dt, MuJoCo's refsafe floor), critically damped. Geoms with any other declared value
# (MJCF solref/solimp, ARS contact_ke/kd) keep theirs. Particle, cloth and FBA contacts do not use these.
DEFAULT_CONTACT_TIMECONST_SUBSTEPS = 2.
DEFAULT_CONTACT_DAMPRATIO = 1.
DEFAULT_CONTACT_SOLIMP = (.95, .99, .001, .5, 2.)
MUJOCO_SOLREF, MUJOCO_SOLIMP = (.02, 1.), (.9, .95, .001, .5, 2.)  # MuJoCo's own geom defaults


def default_contact_solref(config):
    """The ARS default (timeconst, dampratio) for contacts at MuJoCo's default solref, at the scene's physics substep."""
    return DEFAULT_CONTACT_TIMECONST_SUBSTEPS / (config.control_hz * config.substeps), DEFAULT_CONTACT_DAMPRATIO


# Restitution e (Box.restitution, scene objects' restitution) is a mass-normalised spring-damper in MuJoCo's direct
# solref form (-stiffness, -damping): the stiffness of the default contact above (natural frequency 1 / (2 x substep
# dt)) and the damping ratio zeta whose linear oscillator rebounds with e, zeta = -ln e / sqrt(pi^2 + ln^2 e) (e = 0:
# critical, the default contact). MuJoCo C and MuJoCo-Warp take the element-wise minimum of the two solrefs when one is
# direct, so a declared geom decides its pairs with default geoms and the lower restitution wins between two declared
# geoms. The standard (timeconst, dampratio) form would be averaged with the default contact and lose most of the bounce.
# Measured on MuJoCo C (sphere and box dropped from 0.1-0.8 m): rebound COR within about +-0.1 of e at e = 0.2 and
# +-0.05 at e >= 0.5, the spread coming from where the impact falls in a substep (tests/integration/test_restitution_bounce.py).
RESTITUTION_OMEGA_DT = 1. / DEFAULT_CONTACT_TIMECONST_SUBSTEPS


def restitution_solref(restitution, config):
    """The direct MuJoCo solref (-stiffness, -damping) of a contact with coefficient of restitution `restitution`."""
    omega = RESTITUTION_OMEGA_DT * config.control_hz * config.substeps
    if restitution <= 0:
        zeta = DEFAULT_CONTACT_DAMPRATIO
    else:
        log = np.log(restitution)
        zeta = -log / np.sqrt(np.pi ** 2 + log ** 2)
    return -omega * omega, -2. * zeta * omega


def contact_materials(builder, config, shape_entities):
    """Per-shape contact properties written on the builder before finalize: surface-material sliding friction
    (builders.surface_materials), on MuJoCo its torsional and rolling terms and geom priority
    (solvers.mujoco.surface_contact), then restitution, whose support pairs read those priorities."""
    if config.surface_materials:
        from ars.world.physics.core.builders.surface_materials import apply_surface_materials
        declared = apply_surface_materials(builder, config, shape_entities)
        if config.solver == 'mujoco':
            from ars.world.physics.effects.mujoco.surface_contact import mujoco_surface_contact
            mujoco_surface_contact(builder, declared)
    if config.restitution:
        restitution_contacts(builder, config, shape_entities)


def restitution_contacts(builder, config, shape_entities):
    """MuJoCo scenes: restitution_solref on every shape of the bodies and objects that declare one, written on the
    builder before finalize; returns the count."""
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW
    solref, mode = builder.custom_attributes['mujoco:solref'], builder.custom_attributes['mujoco:solref_mode']
    for attribute in (solref, mode):
        if attribute.values is None:
            attribute.values = {}
    count = 0
    declared = {}
    for item in (*config.bodies, *config.objects):
        if item.restitution is None:
            continue
        value = solref.dtype(*restitution_solref(item.restitution, config))
        for shape in shape_entities[item.name]:
            solref.values[shape], mode.values[shape] = value, SOLREF_MODE_RAW
            declared[shape] = value
            count += 1
    restitution_support_pairs(builder, declared)
    return count


# A support geom with a higher MuJoCo priority (an MJCF tabletop with priority="1", as the standard tabletop scenes use)
# decides every parameter of its contacts, solref included, so the restitution solref above would be dropped against it
# and the object would land dead. MuJoCo's per-pair override is an explicit <contact><pair>: it replaces the dynamic
# contact of that geom pair (MuJoCo C and MuJoCo-Warp generate one contact set per geom pair) and leaves the bodies'
# other pairs alone. ARS adds one per (restitution shape, outranking support shape: fixed to the world, so moving
# priority geoms such as gripper pads keep deciding their contacts) and fills it after compilation
# (restitution_pair_parameters) with what MuJoCo would have used for the dynamic contact (the outranking geom's condim,
# friction and solimp; the summed margins and gaps) except the solref, which is mixed as at equal priority: the element-
# wise minimum with the direct restitution solref. Scenes without a declared restitution get no pairs.
RESTITUTION_PAIR = 'ars:restitution_pair'
MJ_MINMU = 1e-5  # mjMINMU: MuJoCo's floor on mixed contact friction


def _shape_value(attribute, shape):
    values = attribute.values
    if isinstance(values, dict):
        value = values.get(shape)
    elif values is not None and shape < len(values):
        value = values[shape]
    else:
        value = None
    return attribute.default if value is None else value


def _groups_collide(a, b):
    """Newton's collision-group rule (geometry.broad_phase_common.test_group_pair)."""
    if a == 0 or b == 0:
        return False
    return (a == b or b < 0) if a > 0 else a != b


def _fixed_to_world(builder, body):
    """Whether a builder body is the world or reaches it through fixed joints only."""
    parents = {c: (p, t) for c, p, t in zip(builder.joint_child, builder.joint_parent, builder.joint_type)}
    while body != -1:
        if body not in parents or parents[body][1] != newton.JointType.FIXED:
            return False
        body = parents[body][0]
    return True


def restitution_support_pairs(builder, declared):
    """Explicit MuJoCo pair rows (marked RESTITUTION_PAIR) between each restitution shape and every support shape
    (fixed to the world) that may collide with it and has a higher MuJoCo priority; returns the count. Parameters are
    placeholders until restitution_pair_parameters."""
    from newton import ShapeFlags
    from newton._src.solvers.mujoco.contacts import add_contact_pair
    priority, condim = builder.custom_attributes['mujoco:geom_priority'], builder.custom_attributes['mujoco:condim']
    outranking = [t for t in range(builder.shape_count) if int(_shape_value(priority, t)) > 0
                  and builder.shape_flags[t] & ShapeFlags.COLLIDE_SHAPES
                  and _fixed_to_world(builder, builder.shape_body[t])]
    if not outranking:
        return 0
    if RESTITUTION_PAIR not in builder.custom_attributes:
        builder.add_custom_attribute(newton.ModelBuilder.CustomAttribute(
            name='restitution_pair', frequency='mujoco:pair', dtype=wp.int32, default=0, namespace='ars'))
    existing = set()
    if 'mujoco:pair_geom1' in builder.custom_attributes:
        first, second = (builder.custom_attributes[k].values or [] for k in ('mujoco:pair_geom1', 'mujoco:pair_geom2'))
        existing = {frozenset((int(a), int(b))) for a, b in zip(first, second) if a is not None and b is not None}
    filtered = {frozenset(p) for p in builder.shape_collision_filter_pairs}
    body, group, world = builder.shape_body, builder.shape_collision_group, builder.shape_world
    count = 0
    for s, value in declared.items():
        if not builder.shape_flags[s] & ShapeFlags.COLLIDE_SHAPES:
            continue
        for t in outranking:
            if (int(_shape_value(priority, t)) <= int(_shape_value(priority, s)) or body[t] == body[s]
                    or not _groups_collide(group[s], group[t]) or world[t] not in (-1, world[s])
                    or frozenset((s, t)) in filtered or frozenset((s, t)) in existing):
                continue
            add_contact_pair(builder, s, t, condim=int(_shape_value(condim, t)), solref=tuple(value),
                             custom_attributes={RESTITUTION_PAIR: 1})
            count += 1
    return count


def _dynamic_contact_allowed(m, g1, g2):
    """Whether MuJoCo's dynamic broad phase would make a contact for geoms g1, g2 (contype/conaffinity, same weld,
    two dof-less welds, parent filter, excluded body pair: mujoco_warp io._nxn_pairid_contact)."""
    import mujoco
    b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
    w1, w2 = m.body_weldid[b1], m.body_weldid[b2]
    if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
        return False
    if w1 == w2 or (m.body_dofnum[w1] == 0 and m.body_dofnum[w2] == 0):
        return False
    filterparent = not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    parents = m.body_weldid[m.body_parentid[w1]], m.body_weldid[m.body_parentid[w2]]
    if filterparent and w1 != 0 and w2 != 0 and (w1 == parents[1] or w2 == parents[0]):
        return False
    return not np.isin((min(b1, b2) << 16) + max(b1, b2), m.exclude_signature)


def restitution_pair_parameters(rigid, model):
    """Write the parameters of the RESTITUTION_PAIR rows from the compiled geoms of every world (see the comment above
    RESTITUTION_PAIR) and push them to MuJoCo; returns the number of compiled pairs filled. `model` is the Newton model
    the solver was built from: the marker attribute exists only when restitution_support_pairs added a pair, so every
    other scene returns here without touching the solver."""
    marker = getattr(getattr(model, 'ars', None), 'restitution_pair', None)
    if marker is None:
        return 0
    m = rigid.mj_model
    if not m.npair or rigid.mjc_pair_to_newton_pair is None:
        return 0
    marker, rows = marker.numpy(), rigid.mjc_pair_to_newton_pair.numpy()
    mine = [j for j in range(m.npair) if rows[0, j] >= 0 and marker[rows[0, j]]]
    if not mine:
        return 0
    attrs, mw = rigid.model.mujoco, rigid.mjw_model
    names = ('solref', 'solimp', 'margin', 'gap', 'friction')
    out = {k: getattr(attrs, 'pair_' + k).numpy() for k in names}
    geom = {k: getattr(mw, 'geom_' + k).numpy() for k in names}
    for j in mine:
        g1, g2 = int(m.pair_geom1[j]), int(m.pair_geom2[j])
        if not _dynamic_contact_allowed(m, g1, g2):
            raise RuntimeError(f"restitution pair {m.geom(g1).name} / {m.geom(g2).name}: MuJoCo would not collide "
                               "these geoms; the pair filter in restitution_support_pairs missed a collision filter")
        if m.geom_priority[g1] > m.geom_priority[g2]:
            g1, g2 = g2, g1  # g2 outranks: its condim, friction and solimp decide
        if m.pair_dim[j] != m.geom_condim[g2]:
            raise RuntimeError(f"restitution pair {m.geom(g1).name} / {m.geom(g2).name}: condim {m.pair_dim[j]} "
                               f"differs from the outranking geom's {m.geom_condim[g2]}")
        for w, row in enumerate(rows[:, j]):
            gw = min(w, geom['solref'].shape[0] - 1)
            out['solref'][row] = np.minimum(geom['solref'][gw, g1], geom['solref'][gw, g2])
            out['solimp'][row] = geom['solimp'][gw, g2]
            out['margin'][row] = geom['margin'][gw, g1] + geom['margin'][gw, g2]  # MuJoCo 4 sums geom margins and gaps
            out['gap'][row] = geom['gap'][gw, g1] + geom['gap'][gw, g2]
            f = np.maximum(geom['friction'][gw, g2], MJ_MINMU)
            out['friction'][row] = (f[0], f[0], f[1], f[2], f[2])
    for k in names:
        target = getattr(attrs, 'pair_' + k)
        target.assign(wp.array(out[k], dtype=target.dtype, device=target.device))
    rigid._update_pair_properties()
    return len(mine)


def mujoco_contact_defaults(model, config):
    """The contact_defaults rule on a native mujoco.MjModel (reference models compared with a compiled scene)."""
    default_ref = np.isclose(model.geom_solref, MUJOCO_SOLREF, rtol=1e-5).all(1)
    model.geom_solref[default_ref] = default_contact_solref(config)
    default_imp = np.isclose(model.geom_solimp, MUJOCO_SOLIMP, rtol=1e-5).all(1)
    model.geom_solimp[default_imp] = DEFAULT_CONTACT_SOLIMP
    return int(max(default_ref.sum(), default_imp.sum()))


def contact_defaults(model, config):
    """Write the ARS default solref/solimp onto collision shapes still at MuJoCo's defaults; returns the count."""
    import numpy as np
    import warp as wp
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_MJCF_DEFAULT, SOLREF_MODE_RAW
    attrs = getattr(model, "mujoco", None)
    if attrs is None or not model.shape_count or getattr(attrs, "solref", None) is None:return 0
    mode, raw = attrs.solref_mode.numpy(), attrs.solref.numpy()
    ke, kd = model.shape_material_ke.numpy(), model.shape_material_kd.numpy()
    with np.errstate(divide="ignore", invalid="ignore"):  # Newton's convert_solref(ke, kd, 1, 1) for builder gains
        implicit = np.stack([2. / kd, kd / 2. * np.sqrt(1. / ke)], 1)
    effective = np.where((mode == SOLREF_MODE_RAW)[:, None], raw, implicit)
    default_ref = np.isclose(effective, MUJOCO_SOLREF, rtol=1e-5).all(1) & (mode != 0)
    raw[default_ref] = default_contact_solref(config)
    mode[default_ref] = SOLREF_MODE_RAW
    attrs.solref.assign(wp.array(raw, dtype=attrs.solref.dtype, device=attrs.solref.device))
    attrs.solref_mode.assign(wp.array(mode, dtype=attrs.solref_mode.dtype, device=attrs.solref_mode.device))
    changed = int(default_ref.sum())
    if getattr(attrs, "geom_solimp", None) is not None:
        imp = attrs.geom_solimp.numpy()
        default_imp = np.isclose(imp, MUJOCO_SOLIMP, rtol=1e-5).all(1)
        imp[default_imp] = DEFAULT_CONTACT_SOLIMP
        attrs.geom_solimp.assign(wp.array(imp, dtype=attrs.geom_solimp.dtype, device=attrs.geom_solimp.device))
        changed = max(changed, int(default_imp.sum()))
    return changed


def _mujoco_options(options):
    # Declared whitelisted values; absent ones keep Newton/MuJoCo defaults except DEFAULT_MUJOCO_OPTIONS.
    values = {} if options is None else dict(cone=options.cone, impratio=options.impratio, tolerance=options.tolerance,
                                             ls_tolerance=options.ls_tolerance, ls_iterations=options.ls_iterations,
                                             jacobian=options.jacobian, solver=options.constraint_solver,
                                             density=options.density, viscosity=options.viscosity, wind=options.wind)
    for key, value in DEFAULT_MUJOCO_OPTIONS.items():
        if values.get(key) is None:values[key] = value
    return {k: v for k, v in values.items() if v is not None}


CONTACTS_PER_MOVING_SHAPE = 8  # touching; measured peaks: 4 (boxes resting apart) to 6.7 (dense box pile) per moving shape
# The contact pool of a single world also holds every pair closer than contact_gap, touching or not. In a packed pile a
# shape has up to 12 neighbours (closest packing of equal bodies), a box pair up to 8 points (MuJoCo's box collider,
# the most of any primitive pair), and two shapes share each point: 12 x 8 / 2. Measured peaks per shape at the default
# 1 cm gap: 17-20 (5-6 cm boxes), 38 (2 cm cubes), 4 (hexagonal meshes), 2.4 (capsules). Contacts in the gap that do not
# touch make no constraint rows, so njmax, the large buffer, stays at CONTACTS_PER_MOVING_SHAPE.
PILE_CONTACTS_PER_SHAPE = 12 * 8 // 2
# Replicated worlds share one MuJoCo-Warp contact pool (naconmax = nconmax x worlds), so the pool is sized from the mean
# load per world, not the peak: Franka pack + 4 boxes under a random policy averaged 0.8 contacts per moving shape
# (21 of 26) while single worlds peaked at 5-6.5; 4 keeps a 5x margin.
MEAN_CONTACTS_PER_MOVING_SHAPE = 4
# One world may hold more than its mean share (nconmax) of the shared pool, so its constraint rows are sized for
# WORLD_PEAK_PER_MEAN x nconmax contacts, at most the per-world peak CONTACTS_PER_MOVING_SHAPE x moving shapes.
# Measured (YAM gear and nut, 2048 worlds, tight declared pools): 2.5-2.7 x nconmax in one world.
WORLD_PEAK_PER_MEAN = 4
EQUALITY_ROWS = {0: 3, 1: 6}  # MuJoCo equality rows by type: connect 3, weld 6, joint and tendon 1


def capacity_rows_per_contact(condim, cone="elliptic"):
    """Constraint rows of one contact as MuJoCo-Warp allocates them: condim (elliptic), 2*(condim-1) (pyramidal)."""
    return condim if cone == "elliptic" or condim == 1 else 2 * (condim - 1)


def constraint_rows(nconmax, condim, cone, dofs, equalities=(), tendons=0):
    """Per-world njmax for nconmax contacts: their rows, three rows per degree of freedom (limit, friction loss,
    joint equality), the rows of each equality constraint and two per tendon (limit, friction loss); never below
    the legacy 1024."""
    from ars.base.contracts.scene.solver import DEFAULT_CAPACITY
    extra = 3 * dofs + sum(EQUALITY_ROWS.get(int(t), 1) for t in equalities) + 2 * tendons
    return max(DEFAULT_CAPACITY["mujoco_njmax"], capacity_rows_per_contact(condim, cone) * nconmax + extra)


# Process-scoped per-world capacity override (njmax / nconmax), set with capacity_override(): a trainer sizes the
# MuJoCo-Warp buffers of the RLEnv it builds (ars.app.learning.ppo.capacity) without editing the scene. It replaces the
# declared or sized value; an overridden nconmax is in place before njmax is bounded from it.
_OVERRIDE = {}
# The capacity of the last MuJoCo solver built in this process: mujoco_capacity's values, sources and bounds.
LAST_CAPACITY = {}


class capacity_override:
    """``with capacity_override(njmax=..., nconmax=...):`` every MuJoCo solver built inside uses these per-world
    capacities (None keeps the scene's declared or sized value, "bound" takes the bound of LAST_CAPACITY). Not
    thread-safe: one trainer per process."""

    def __init__(self, njmax=None, nconmax=None):
        self.values = {k: v if v == "bound" else int(v) for k, v in dict(njmax=njmax, nconmax=nconmax).items()
                       if v is not None}

    def __enter__(self):
        self.previous = dict(_OVERRIDE)
        _OVERRIDE.clear()
        _OVERRIDE.update(self.values)
        return self

    def __exit__(self, *exc):
        _OVERRIDE.clear()
        _OVERRIDE.update(self.previous)


def _row_bound(model, config, nconmax, per_world, worlds):
    """constraint_rows of the touching contacts one world may hold with a per-world pool share nconmax."""
    condim = 3
    attrs = getattr(model, "mujoco", None)
    if getattr(attrs, "condim", None) is not None and model.shape_count:
        condim = max(3, int(attrs.condim.numpy().max()))
    equalities = getattr(attrs, "equality_constraint_type", None)
    equalities = () if equalities is None else equalities.numpy()
    tendons = model.custom_frequency_counts.get("mujoco:tendon", 0)
    # Replicated worlds repeat the same joints, equalities and tendons.
    contacts = nconmax if worlds == 1 else min(WORLD_PEAK_PER_MEAN * nconmax, CONTACTS_PER_MOVING_SHAPE * per_world)
    return constraint_rows(contacts, condim, _mujoco_options(config.solver_options)["cone"],
                           int(model.joint_dof_count) // worlds, equalities[:len(equalities) // worlds], tendons // worlds)


def mujoco_capacity(model, config):
    """Per-world MuJoCo-Warp capacities (njmax, nconmax) and where each came from ("declared", "auto" or "override").

    A ``mujoco_njmax`` / ``mujoco_nconmax`` other than its SceneConfig default is the scene's declaration and is used
    for its initial topology. A fracture rebuild also reserves broadphase slots for newly collidable sibling hull pairs.
    A value left at the default (1024 / 256) is sized from the compiled scene: every collision shape on a moving
    body (any non-fixed joint on its chain to the world) may carry PILE_CONTACTS_PER_SHAPE contacts, on top of the
    legacy 256; CONTACTS_PER_MOVING_SHAPE of them touch and need constraint rows. With more than one world the contact
    pool is shared by all worlds and sized per world from the mean load (MEAN_CONTACTS_PER_MOVING_SHAPE, no legacy base).
    njmax follows the touching contacts of a sized single world, else nconmax (constraint_rows, with the cone's
    rows per contact at the scene's largest condim); with more than one world one world may use
    more than its share of the pool, so the rows cover WORLD_PEAK_PER_MEAN x nconmax contacts, at most the
    per-world peak of CONTACTS_PER_MOVING_SHAPE per moving shape. A capacity_override() value replaces either; an
    overridden nconmax is applied before njmax is sized from it. A world that still overflows is flagged by
    WorldExecution (world_faults) with the capacity named.
    LAST_CAPACITY records the values, their sources and the bounds (njmax_bound: the formula value for this nconmax;
    nconmax_bound: the per-world peak share) for ars.app.learning.ppo.capacity.
    Capacity only bounds buffers; a valid step does not depend on it.
    """
    from ars.base.contracts.scene.solver import DEFAULT_CAPACITY
    # A value left at its default is sized here; any other value is the scene's declaration.
    legacy_njmax, legacy_nconmax = DEFAULT_CAPACITY["mujoco_njmax"], DEFAULT_CAPACITY["mujoco_nconmax"]
    declared_njmax = None if config.mujoco_njmax == legacy_njmax else config.mujoco_njmax
    declared_nconmax = None if config.mujoco_nconmax == legacy_nconmax else config.mujoco_nconmax
    source = dict(njmax="declared" if declared_njmax is not None else "auto",
                  nconmax="declared" if declared_nconmax is not None else "auto")
    worlds = max(1, int(model.world_count))
    from ars.world.physics.backends.mujoco.capacity import moving_shapes_per_world
    per_world = moving_shapes_per_world(model, worlds)
    fracture_pairs = getattr(model, "ars_fracture_pairs", 0)
    nconmax = declared_nconmax
    if nconmax is None:
        nconmax = legacy_nconmax + PILE_CONTACTS_PER_SHAPE * per_world if worlds == 1 else MEAN_CONTACTS_PER_MOVING_SHAPE * per_world
    nconmax += fracture_pairs
    nconmax_bound = nconmax if worlds == 1 else max(nconmax, CONTACTS_PER_MOVING_SHAPE * per_world)
    if "nconmax" in _OVERRIDE:
        value = _OVERRIDE["nconmax"]
        nconmax, source["nconmax"] = nconmax_bound if value == "bound" else value, "override"
    touching = nconmax
    if worlds == 1 and source["nconmax"] == "auto":
        touching = legacy_nconmax + CONTACTS_PER_MOVING_SHAPE * per_world + fracture_pairs
    bound = _row_bound(model, config, touching, per_world, worlds)
    njmax = bound if declared_njmax is None else declared_njmax
    if "njmax" in _OVERRIDE:
        value = _OVERRIDE["njmax"]
        njmax, source["njmax"] = bound if value == "bound" else value, "override"
    LAST_CAPACITY.clear()
    LAST_CAPACITY.update(njmax=int(njmax), nconmax=int(nconmax), source=dict(source), njmax_bound=int(bound),
                         nconmax_bound=int(nconmax_bound), moving_shapes=per_world, worlds=worlds)
    return int(njmax), int(nconmax), source


def capacity_report(model, config, njmax=None, nconmax=None):
    """LAST_CAPACITY (values, sources, bounds) that mujoco_capacity gives ``model`` under capacity_override(njmax,
    nconmax); nothing is built."""
    with capacity_override(njmax=njmax, nconmax=nconmax):
        mujoco_capacity(model, config)
    return dict(LAST_CAPACITY)


def multiccd_enabled(options):
    # Multi-contact convex collision is on unless a scene opts out: with a single contact per pair a flat
    # mesh resting on a box sank by its own thickness.
    return True if options is None or options.multiccd is None else options.multiccd


# MuJoCo-Warp disable flags ARS sets on every CUDA MuJoCo scene. NATIVECCD off makes MuJoCo-Warp collide box-box pairs
# with its dedicated box-box collider, the one MuJoCo C always uses; with the flag on (MuJoCo-Warp's default) box-box goes
# through its convex path (native CCD + multiccd), which returns no contact at all for some face-parallel resting boxes
# (tests/fixtures/mjwarp_boxbox_drop.xml: 0 contacts where MuJoCo C finds 4). A stacked box then free-falls one substep
# and bounces (docs/testing/physics-acceptance.md). On MuJoCo-Warp the flag changes nothing else; MuJoCo C does not get
# it (there it would move every other convex pair to libccd). solver_options.boxbox_ccd=true restores the convex path.
MJWARP_DEFAULT_DISABLE = ("nativeccd",)


def mjwarp_disable_bits(options):
    """MuJoCo-Warp disableflags bits for a scene: its declared solver_options.disable plus MJWARP_DEFAULT_DISABLE."""
    import mujoco_warp
    names = set(options.disable) if options is not None else set()
    if options is None or options.boxbox_ccd is not True:names |= set(MJWARP_DEFAULT_DISABLE)
    bits = 0
    for name in sorted(names):
        flag = getattr(mujoco_warp.DisableBit, name.upper(), None)
        if flag is None:raise ValueError(f'solver_options.disable: {name} is not supported by MuJoCo-Warp')
        bits |= int(flag)
    return bits


def configure_mjwarp(model, options):
    import mujoco_warp
    model.opt.disableflags |= mjwarp_disable_bits(options)
    if getattr(mujoco_warp, "__version__", None) == "4.1.0":
        from ars.world.physics.backends.mujoco import mjwarp_ccd_scratch, mjwarp_multiccd, mjwarp_sort_width
        mjwarp_multiccd.install()
        mjwarp_sort_width.install()
        mjwarp_ccd_scratch.install()


# MuJoCo 4 speculative contacts (mjENBL_SPECULATIVE): MuJoCo C adds contacts for convex pairs that will close within the
# step, so a fast object cannot pass a thin plate between two substeps. MuJoCo-Warp 4.1 has no such flag (put_model:
# "mjENBL_SPECULATIVE is unsupported"); Newton 1.9's own variant (SolverMuJoCo use_speculative_contacts) needs Newton's
# collision pipeline instead of MuJoCo's (use_mujoco_contacts=False), which ARS does not run.
SPECULATIVE_CUDA_REASON = ("MuJoCo-Warp 4.1 has no speculative-contact flag, and Newton 1.9's variant requires Newton contacts "
                           "instead of the MuJoCo contact pipeline ARS uses; run the scene on cpu (MuJoCo C), or keep "
                           "substeps small enough that the object moves less than the obstacle thickness per substep")


def speculative_enabled(options, cuda):
    """solver_options.speculative for a backend: True on MuJoCo C, UnsupportedSolverOption on MuJoCo-Warp."""
    if options is None or not options.speculative:
        return False
    if cuda:
        raise UnsupportedSolverOption("speculative", "MuJoCo-Warp (cuda)", SPECULATIVE_CUDA_REASON)
    return True


# MuJoCo 4 sleeping (mjENBL_SLEEP): kinematic trees that stay below sleep_tolerance for mjMINAWAKE steps stop being
# integrated until a contact, an applied force or a state write wakes them. Newton 1.9 runs it on MuJoCo-Warp only
# (SolverMuJoCo enable_sleeping: "requires the MuJoCo Warp GPU backend"), with the Newton constraint solver and a
# non-RK4 integrator (MuJoCo-Warp compacts the awake DOFs for the Newton solver only).
def sleep_steps():
    from ..backends.mujoco import sleep
    return sleep


def sleep_options(options, cuda, integrator):
    return sleep_steps().options(options, cuda, integrator)


def sleep_driven(model, config):
    """Root names of the bodies something in the scene drives or hosts; sleep.policies never lets them sleep."""
    driven = {r.name for r in (*config.robots, *config.model_robots)}
    if config.behavior:
        for item in (*config.behavior.drives, *config.behavior.constraints, *config.behavior.mechanisms):
            for key in ('joint', 'driver', 'driven', 'body', 'body1', 'body2', 'joint1', 'joint2'):
                label = getattr(item, key, None)
                if label:driven.add(label.split('/')[0])
    cloth = config.cloth_uipc
    if cloth:
        driven.update(c.body.split('/')[0] for c in cloth.colliders)
        driven.update(f.host_body.split('/')[0] for f in getattr(cloth, 'films', ()))
    if config.particles:driven.update(name.split('/')[0] for name in config.particle_options.containers)
    if (config.fba_coupling and config.fba_coupling.direction == 'two_way') or config.host:
        driven.update(name.split('/')[0] for name in model.body_label)
    for entity in config.particles:
        if entity.fill.container:driven.add(entity.fill.container.split('/')[0])
        emitter = getattr(entity.fill, 'emitter', None)
        if emitter:
            for name in (emitter.body, emitter.target_body):
                if name:driven.add(name.split('/')[0])
    return driven


def require_default_mixing(mj_model):
    """MuJoCo-Warp 4.1 mixes contact parameters as MuJoCo's defaults (max friction, average solref/solimp) whatever
    opt.fricmix/solmix say, while MuJoCo C honours them: refuse other values on the CUDA path instead of diverging."""
    import mujoco
    names = (("fricmix", mujoco.mjtFricMix.mjFRICMIX_MAX), ("solmix", mujoco.mjtSolMix.mjSOLMIX_AVERAGE))
    bad = [f"{name}={getattr(mj_model.opt, name)}" for name, default in names if getattr(mj_model.opt, name) != int(default)]
    if bad:
        raise ValueError(f"MuJoCo-Warp ignores {', '.join(bad)} (it always uses fricmix=max, solmix=average); "
                         "use the default mixing or the CPU (MuJoCo C) path")


def _disable(rigid, options, cuda):
    if cuda:
        configure_mjwarp(rigid.mjw_model, options)
    elif options is not None and options.disable:
        import mujoco
        for name in options.disable:
            rigid.mj_model.opt.disableflags |= int(getattr(mujoco.mjtDisableBit, 'mjDSBL_' + name.upper()))


def mujoco_solver_kwargs(model, config):
    """Capacity, contact defaults (written onto the model) and MuJoCo options exactly as make_solver applies them
    (for reference validators that build SolverMuJoCo themselves)."""
    njmax, nconmax, _ = mujoco_capacity(model, config)
    contact_defaults(model, config)
    return dict(njmax=njmax, nconmax=nconmax, **_mujoco_options(config.solver_options))


def make_collision(model, config, solver=None):
    """Execution's collision buffer; a solver spec with its own collision (MuJoCo) builds it."""
    from ars.base.contracts.solvers import solver_row
    from ars.world.physics.core.registry import SOLVER_SPECS
    options = {'soft_contact_max':config.fba.contact_capacity} if config.fba is not None else {}
    if config.particles:
        options['soft_contact_max'] = 0  # PBF projects its own particle contacts.
    spec = SOLVER_SPECS.get(solver_row(config.solver).id)
    if spec is not None and spec.collision is not None:
        return spec.collision(model, config, solver, options)
    return newton.CollisionPipeline(model, broad_phase='nxn', **options)


def mujoco_collision(model, config, solver, options):
    """MuJoCo only needs room for optional geometry export."""
    from ars.base.sim.solvers import mujoco_solver
    rigid = mujoco_solver(solver)
    options['rigid_contact_max'] = 0 if rigid.use_mujoco_cpu else rigid.get_max_contact_count()
    if config.one_way and config.contaminated_surfaces:
        # VBD contact observables must bind the pipeline used by OneWay.step.
        return solver.collision
    capacity = model.rigid_contact_max
    if model.world_count > 1:
        # Batched MuJoCo steps never run this pipeline (inspection is single-world), and Newton sizes its
        # triangle-pair buffers from the world count: 12 GB for 2048 worlds of a 180-piece scene. Keep Newton's
        # smallest size (the narrow phase's own default).
        options['max_triangle_pairs'] = 1_000_000
    collision = newton.CollisionPipeline(model, broad_phase='nxn', **options)
    # Independent penetration pipelines still need Newton's collision capacity.
    model.rigid_contact_max = capacity
    return collision


def vbd_solver(model, config, **options):
    """The VBD particle solver of `config.vbd_backend` (world.physics.core.registry.ITERATION_SPECS)."""
    from ars.world.physics.core.registry import ITERATION_SPECS
    return ITERATION_SPECS[config.vbd_backend].create(model, config, **options)


def vbd_iteration(model, config, **options):
    """Newton's SolverVBD."""
    iterations = config.one_way.soft_iterations if config.one_way else config.solver_iterations
    return newton.solvers.SolverVBD(model, iterations=iterations, particle_enable_tile_solve=False, **options)


def nedo_iteration(model, config, **options):
    """The EXPERIMENTAL learned NeDO (research-only weights; needs torch and newton-neural, imported only here; see
    solvers/nedo.py). It runs without the VBD tile solve."""
    from ars.world.physics.backends.nedo.solver import solver_class
    dat = {'all': 'all', 'bodies': 'bodies', 'off': False}[config.particle_body_dat]
    if config.nedo_iterations is not None:
        options['iterations'] = config.nedo_iterations
    return solver_class()(model, particle_body_dat=dat, **options)


def _self_contact_options(config):
    """VBD/NeDO particle self-contact arguments of `config.self_contact` (off when it is None)."""
    c = config.self_contact
    if c is None:
        return dict(particle_enable_self_contact=False)
    return dict(particle_enable_self_contact=True, particle_self_contact_margin=c.distance,
                particle_self_contact_gap=c.gap, particle_topological_contact_filter_threshold=c.topological_filter,
                particle_rest_shape_contact_exclusion_radius=c.rest_exclusion,
                particle_vertex_contact_buffer_size=c.vertex_capacity, particle_edge_contact_buffer_size=c.edge_capacity)


def make_solver(model,config,*,checkpoints=False,fba_options=None,particle_spans=(),pieces=None):
    """The solver of config.solver (world.physics.core.registry.SOLVER_SPECS), wrapped by the first coupler of
    COUPLER_ORDER the config sets; couplers prepare before the primary is built."""
    from types import SimpleNamespace
    from ars.base.contracts.solvers import couplers, solver_row
    from ars.world.physics.core.registry import COUPLER_ORDER, SOLVER_SPECS
    spec = SOLVER_SPECS.get(solver_row(config.solver).id)
    if spec is None:
        raise ValueError('unsupported native solver')
    if pieces is not None and model.device.is_cuda:
        model.ars_fracture_pairs = pieces.sibling_hull_pairs()
    present = {row.id for row in couplers(config)}
    wrappers = [SOLVER_SPECS[name] for name in COUPLER_ORDER if name in present]
    ctx = SimpleNamespace(checkpoints=checkpoints, fba_options=fba_options, particle_spans=particle_spans, prepared={},
                          rigid_view=any(w.rigid_view for w in wrappers))
    for wrapper in wrappers:
        if wrapper.prepare is not None:
            ctx.prepared[wrapper.info.id] = wrapper.prepare(model, config, ctx)
    solver = spec.create(model, config, ctx)
    return wrappers[0].create(model, config, solver, ctx) if wrappers else solver


def fba_solver(model, config, ctx):
    from ars.world.physics.backends.fba.integration.assembly import build
    return build(model, config, ctx.fba_options)


def spec_mutators():
    """The MuJoCo SpecMutators (backends/mujoco/extension.py) in the order they stack on the solver class."""
    from ars.world.physics.effects.mujoco import adhesion, cables, fluid, plasticity, tendons
    return (adhesion.SPEC_MUTATOR, plasticity.SPEC_MUTATOR, tendons.SPEC_MUTATOR, cables.SPEC_MUTATOR, fluid.SPEC_MUTATOR)


def outer_spec_mutators():
    """The SpecMutators stacked last, over the CPU-worlds class."""
    from ars.world.physics.effects.mujoco import cut_meshes
    return (cut_meshes.SPEC_MUTATOR,)

def mujoco_rigid(model, config, ctx):
    """SolverMuJoCo: the subclass the model needs (adhesion, plasticity, spools, cables, CPU worlds) on the whole model, or
    on its rigid view (particles inactive) under a coupler that steps the particles itself."""
    speculative = speculative_enabled(config.solver_options, model.device.is_cuda)
    sleeping = sleep_options(config.solver_options, model.device.is_cuda, config.mujoco_integrator)
    njmax, nconmax, _ = mujoco_capacity(model, config)
    contact_defaults(model, config)
    from ars.world.physics.backends.mujoco.newton_collision_masks import install as install_collision_masks
    if not install_collision_masks():
        raise RuntimeError("unverified Newton collision filter compiler; cannot guarantee exact masks")
    if sleeping:
        sleep_steps().policies(model, config, sleep_driven(model, config))
    from ars.world.physics.backends.mujoco.bvh import SolverMuJoCo
    from ars.world.physics.backends.mujoco.extension import compose
    mode = config.solver_options.deterministic if config.solver_options else "off"
    # The MuJoCo effects (adhesion, plasticity, spools, cables, fluid) stacked on the solver class: spec_mutators().
    solver_type = compose(SolverMuJoCo, spec_mutators(), model, config)
    from ars.world.physics.effects.mujoco.tendons import damped_cables
    from ars.base.contracts.physics.seam import UnsupportedPhysics
    from ars.world.physics.backends.mujoco.cpu_worlds import cpu_worlds
    rigid_model = model
    if ctx.rigid_view:
        from newton.solvers.experimental.coupled import ModelView
        rigid_model = ModelView(model, 'rigid')
        flags = model.particle_flags.numpy() & ~int(newton.ParticleFlags.ACTIVE)
        rigid_model.particle_flags = wp.array(flags, dtype=model.particle_flags.dtype, device=model.device)
    if not model.device.is_cuda and model.world_count > 1:
        solver_type = cpu_worlds(solver_type)   # MuJoCo C has one world; mujoco.batch steps them all
    solver_type = compose(solver_type, outer_spec_mutators(), model, config)   # cut meshes
    rigid = solver_type(rigid_model, use_mujoco_cpu=not model.device.is_cuda,
                                      use_mujoco_contacts=True,
                                      integrator=config.mujoco_integrator, iterations=config.solver_iterations,
                                      njmax=njmax, nconmax=nconmax,
                                      enable_multiccd=multiccd_enabled(config.solver_options),
                                      deterministic=wp.DeterministicMode[mode.upper()] if mode != "off" and model.device.is_cuda else None,
                                      **sleeping, **_mujoco_options(config.solver_options))
    if config.solver_options and config.solver_options.noslip_iterations:
        rigid.mj_model.opt.noslip_iterations = config.solver_options.noslip_iterations
        if config.solver_options.noslip_tolerance is not None:
            rigid.mj_model.opt.noslip_tolerance = config.solver_options.noslip_tolerance
    if speculative:
        import mujoco
        rigid.mj_model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SPECULATIVE)
    if model.device.is_cuda:
        require_default_mixing(rigid.mj_model)
        if damped_cables(rigid.mj_model):
            raise UnsupportedPhysics(['damped_cable_cuda'])   # MuJoCo-Warp 4.1.0 damps slack cables
        from ars.world.physics.backends.mujoco.flex_rows import bound_flex_rows  # scene-bounded rows size the record buffers
        bound_flex_rows(rigid)
    _disable(rigid, config.solver_options, model.device.is_cuda)
    restitution_pair_parameters(rigid, model)
    adhesion_contacts(rigid)
    return rigid


def fba_coupler(model, config, rigid, ctx):
    from ars.world.physics.backends.fba.integration.assembly import build
    from ars.world.physics.backends.fba.integration.coupling import FBACoupler
    return FBACoupler(model, rigid, build(model, config, ctx.fba_options), config)


def particles_prepare(model, config, ctx):
    from ars.world.physics.core.particles.coupling import prepare
    surface_fluids = None
    if config.particle_options.surface_fluids:
        # The root hands the surface-fluid effect to the particle composition, which never imports an effect.
        from ars.world.physics.effects.common.surface_fluid.effect import SurfaceFluidSystem as surface_fluids
    from ars.world.physics.core.particles.boundary_exchange import BoundaryExchange
    solver, report = prepare(model, config, ctx.particle_spans, surface_fluids=surface_fluids, boundary_exchange=BoundaryExchange)
    for i, entity in enumerate(config.particles):
        if entity.phase_change is not None:
            from ars.world.physics.core.particles.boiling import WaterPhaseChange
            solver.lifecycle.extensions[entity.name] = WaterPhaseChange(solver.lifecycle, i)
    if any(e.fill.release_body for e in config.particles):
        from ars.world.physics.core.particles.contained_release import bind
        bind(model, config.particles, solver)
    return solver, report


def particles_coupler(model, config, rigid, ctx):
    from ars.world.physics.core.particles.coupling import ParticleCoupler
    pbf, report = ctx.prepared['particles']
    for _, stage, _ in getattr(pbf, 'stages', ((None, pbf, None),)):
        if hasattr(stage, 'bind_contact_response') and stage.feed is not None and model.body_count and not stage.filled_shell:
            from ars.world.physics.backends.mpm.link_inertia import LinkInertia
            stage.bind_contact_response(LinkInertia(stage.feed.effective_masses(rigid), stage))
    solver = ParticleCoupler(model, rigid, pbf, report['inner_substeps'])
    solver.report = report
    return solver


def one_way_coupler(model, config, rigid, ctx):
    from ars.world.physics.coupling.one_way.coupling import OneWay
    model.soft_contact_ke=config.soft_contact.ke;model.soft_contact_kd=config.soft_contact.kd;model.soft_contact_mu=config.soft_contact.friction
    soft=vbd_solver(model,config,
        integrate_with_external_rigid_solver=True,**_self_contact_options(config))
    collision=newton.CollisionPipeline(model,soft_contact_gap=config.one_way.soft_contact_margin,
        enable_rigid_soft_full_surface_contact=config.one_way.full_surface)
    if config.cloth_coupling=='net_force':
        from ars.world.physics.coupling.one_way.net_force import NetForceOneWay
        return NetForceOneWay(model,rigid,soft,collision,config.cloth_coupling_relax)
    return OneWay(model,rigid,soft,collision)


def xpbd_solver(model, config, ctx):
    return newton.solvers.SolverXPBD(model,iterations=config.solver_iterations)


def vbd_native(model, config, ctx):
    if ctx.checkpoints and not model.particle_count:
        from ars.world.physics.backends.vbd.history_patch import install, bind
        install()
    model.soft_contact_ke=config.soft_contact.ke
    model.soft_contact_kd=config.soft_contact.kd
    model.soft_contact_mu=config.soft_contact.friction
    options={"rigid_body_contact_buffer_size":256,"rigid_contact_history":False} if config.rods else {}
    solver = vbd_solver(model,config,**options,**_self_contact_options(config))
    if ctx.checkpoints and not model.particle_count:bind(solver)
    return solver

def build_constraints(builder, constraints):
    for c in constraints:
        joint = resolve(builder.joint_label, c.joint)
        if builder.joint_type[joint] != newton.JointType.FREE:raise ValueError('axial constraint requires a free joint: '+c.joint)
        child = builder.joint_child[joint]
        parent = -1 if c.parent == 'world' else resolve(builder.body_label, c.parent)
        if parent == child:raise ValueError('axial constraint needs distinct bodies')
        for index, offset in enumerate((0., .1)):
            builder.add_custom_values(**{
                'mujoco:equality_constraint_type': 0,
                'mujoco:equality_constraint_objtype': 1,
                'mujoco:equality_constraint_body1': parent,
                'mujoco:equality_constraint_body2': child,
                'mujoco:equality_constraint_anchor': wp.vec3(*(a+offset*b for a,b in zip(c.anchor,c.axis))),
                'mujoco:equality_constraint_label': c.id+'/'+str(index),
                'mujoco:equality_constraint_enabled': True,
                'mujoco:equality_constraint_world': builder.current_world,
            })


def build_scene_interactions(builder, config):
    owners = {}
    if config.constraints:
        build_constraints(builder, config.constraints)
    if config.behavior is not None:
        from ars.world.physics.effects.common.scene_rules.behavior import build_behavior
        build_behavior(builder, config.behavior)
    return owners


def warm_cut_kernels(solver):
    from ars.world.physics.effects.mujoco.cut_meshes import warm_splits
    if solver.model.device.is_cuda:
        from ars.base.sim.solvers import mujoco_solver
        warm_splits(mujoco_solver(solver))


def cutting_backend():
    from ars.world.physics.effects.common.cutting import effect as cut_backend
    return cut_backend


def cable_cutting_backend():
    from ars.world.physics.effects.common.cutting import cables
    return cables
