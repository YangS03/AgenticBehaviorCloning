"""Particle-only substeps on interpolated rigid boundaries; two-way scenes return the particle
contact impulses to the bodies through a wrench feed (world.physics.coupling.wrench_feed, pairing particles_mujoco).
Scenes mixing multiple particle solvers (e.g. PBF water + Newton implicit MPM dough/grains) run each solver over its
own particle spans via ``CompositeParticleSolver`` while sharing a single feed for two-way scenes."""
from collections import ChainMap
from types import SimpleNamespace
import math

import newton
import warp as wp

from ars.base.contracts.physics.coupling import PARTICLES_MUJOCO
from ars.world.physics.coupling.wrench_feed import WrenchFeed

from .cavity import build_cavity
from .geometry import colliders
from .seeding import park_positions, recipe, seed, seed_clear


def append_particles(builder, config):
    specs = [recipe(entity) for entity in config.particles]
    total = sum(n for _,_,n in specs)
    limit = config.particle_options.max_particles
    if total > limit:
        raise ValueError(f'particles: {total} exceeds max_particles {limit}; raise spacing_m or lower volume_ml')
    from .registry import adapter
    # Register custom particle attributes for every solver present before any add_particle call.
    registered = set()
    entity_attrs = []
    for kind, _, _ in specs:
        if hasattr(kind, "register_state"):
            kind.register_state(builder)
        attrs = adapter(kind.solver).particle_attributes(builder, kind)
        registered.add(kind.solver)
        entity_attrs.append(attrs)
    spans = []
    for entity, (kind, s, count), attributes in zip(config.particles, specs, entity_attrs):
        start = builder.particle_count
        for p in park_positions(count, s*kind.params.get('h_ratio', 1.)):
            builder.add_particle(pos=p, vel=(0.,0.,0.), mass=kind.density*s**3, radius=s/2, flags=0 if getattr(entity.fill, "parked", False) else newton.ParticleFlags.ACTIVE,
                                 custom_attributes=attributes)
        spans.append((entity.name, start, builder.particle_count))
    return spans


class _PassThroughSum:
    """Sums pass-through crossing counters (`measures.count`) across multiple particle solver stages."""

    def __init__(self, stages):
        self._stages = stages

    def numpy(self):
        import numpy as np
        return np.array([sum(int(s.measures.count.numpy()[0]) for _, s, _ in self._stages)], dtype=np.int32)


class CompositeMeasures:
    """Unified measures view combining container/volume/pass-through metrics across composite particle stages."""

    def __init__(self, stages):
        self._stages = stages
        # Every stage measures the same containers (prepare), so one stage's cavities and masks stand for all.
        shared = stages[0][1].measures
        self.model, self.cavities, self.region_masks = shared.model, shared.cavities, shared.region_masks
        self.spans = tuple(sp for _, s, _ in stages for sp in s.measures.spans)
        self.count = _PassThroughSum(stages)
        self.emitters = ChainMap(*(s.measures.emitters for _, s, _ in stages))

    def reset(self, particle_q, body_q):
        for _, s, _ in self._stages:
            s.measures.reset(particle_q, body_q)

    def regions(self, *args, **kwargs):
        import numpy as np
        measures = [s.measures for _, s, _ in self._stages]
        flags = measures[0].model.particle_flags.numpy()
        outside = [m.outside_ids(flags, m.region.numpy()) for m in measures]
        ids = np.concatenate(outside)
        positions = kwargs.get('positions')
        points = (np.asarray(positions)[ids] if positions is not None else
                  np.concatenate([m.local.numpy()[i] for m, i in zip(measures, outside)]))
        loaded = np.concatenate([m.loaded.numpy()[i] for m, i in zip(measures, outside)])
        kwargs['supported'] = measures[0].support.classify(ids, points, loaded)
        out = {}
        for _, s, _ in self._stages:
            out.update(s.measures.regions(*args, **kwargs))
        return out


class CompositeParticleSolver:
    """Advances disjoint particle spans and exchanges impulses at their boundary."""

    def __init__(self, model, stages, feed=None, boundary_exchange=None):
        self.model = model
        self.stages = tuple(stages)  # ((solver_name, adapter, inner_substeps), ...)
        self.feed = feed
        self.spans = tuple(sp for _, s, _ in self.stages for sp in s.spans)
        self.measures = CompositeMeasures(self.stages)
        self.boundary_exchange = boundary_exchange(model, stages) if boundary_exchange else None
        self.body_q_sub = self.stages[0][1].body_q_sub if self.stages else None

    def notify_model_changed(self, flags):
        for _, stage, _ in self.stages:
            stage.notify_model_changed(flags)

    def reset(self, state):
        for _, s, _ in self.stages:
            s.reset(state)

    def step(self, run_stage, state_in, state_out, control, dt):
        for _, stage, inner in self.stages:
            run_stage(stage, inner, state_in, state_out, control, dt)
        if self.boundary_exchange is not None:
            self.boundary_exchange.step(state_in, state_out, dt)

    def check(self):
        for _, s, _ in self.stages:
            if hasattr(s, 'check'):
                s.check()

    def volume_ratios(self):
        out = {}
        for _, s, _ in self.stages:
            if hasattr(s, 'volume_ratios'):
                out.update(s.volume_ratios())
        return out

    def density_ratio_max(self):
        vals = [s.density_ratio_max() for _, s, _ in self.stages if hasattr(s, 'density_ratio_max')]
        return max(vals) if vals else 0.0

    def checkpoint_arrays(self):
        arrays = {}
        for name, stage, _ in self.stages:
            for key, value in stage.checkpoint_arrays().items():
                arrays[f'{name}.{key}'] = value
        return arrays


def _stage_schedule(solver_type, group_specs, config, wall, speed, n_shapes):
    contact = max(solver_type.contact_length(k, s) for k, s, _ in group_specs)
    n = max(4, math.ceil(speed/config.control_hz/(.5*(wall+contact))))
    inner = math.ceil(n/config.substeps)
    if config.cloth_uipc:
        steps = max(1, math.ceil(1/config.control_hz/config.cloth_uipc.max_dt-1e-9))
        stride = steps//math.gcd(steps, config.substeps)
        inner = math.ceil(inner/stride)*stride
    total = inner*config.substeps
    cost = solver_type.cost_ms(group_specs, total, n_shapes)
    return inner, total, cost


def _surface_fluids(factory, model, opts, cavities, spans, config, specs, shapes, ids):
    if factory is None:
        raise ValueError('particle_options.surface_fluids needs the surface fluid effect; '
                         'world.physics.core.assembly passes it to prepare()')
    return factory(model, opts.surface_fluids, list(cavities.values()), spans, config.particles, specs, shapes=shapes, shape_ids=ids)


def prepare(model, config, spans, surface_fluids=None, boundary_exchange=None):
    """(particle solver, report). surface_fluids: the surface-fluid effect's system class, which the root
    (world.physics.core.assembly) passes when the scene declares surface_fluids; this module never imports it."""
    from .support import SpillSupport
    shapes, ids = colliders(model)
    opts = config.particle_options
    from .registry import adapter
    specs = [recipe(e) for e in config.particles]
    chosen = sorted({kind.solver for kind, _, _ in specs})
    spacing = min(s for _, s, _ in specs)
    names = dict.fromkeys([e.fill.container for e in config.particles if e.fill.container]+list(opts.containers)+[sf.container for sf in opts.surface_fluids])
    start = model.state()
    if config.model_robots or config.objects:
        newton.eval_fk(model, model.joint_q, model.joint_qd, start)
    initial_poses = start.body_q if model.body_count else model.body_q  # a state without bodies has no body_q
    object_roots = {obj.name for obj in config.objects}
    cavities = {name: build_cavity(model, shapes, ids, name, spacing, initial_poses, object_roots) for name in names}
    initial = model.particle_q.numpy()
    boundaries = shapes, wp.array(ids, dtype=int, device=model.device), initial_poses
    rows = []
    for entity, (name, a, b), (kind, s, n) in zip(config.particles, spans, specs, strict=True):
        c = cavities.get(entity.fill.container)
        dropped = 0
        if entity.material == 'filled_shell':  # a sealed shell's fill is seeded inside the shell, not against colliders
            initial[a:b] = seed(entity, c)
        elif not entity.fill.deferred and not entity.fill.parked:
            initial[a:b], dropped = seed_clear(entity, c, *boundaries)
        rows.append(dict(name=name, material=entity.material, solver=kind.solver, particles=n, spacing_m=s,
                         container=entity.fill.container, volume_ml=entity.fill.volume_ml,
                         cavity_ml=c.cavity_ml if c else None, dropped_candidates=dropped))
    model.particle_q.assign(initial)
    # Without a declared wall only the four-substep stability floor applies.
    wall = min((c.min_wall_m for c in cavities.values()), default=math.inf)
    height = (max(c.world_rim for c in cavities.values())-min(c.world_floor for c in cavities.values())
              if cavities else 0.)
    speed = opts.max_speed_mps or math.sqrt(2*9.81*max(height, .1))+.5
    two_way = opts.coupling == 'two_way'
    feed = WrenchFeed(model, PARTICLES_MUJOCO, bodies=model.shape_body.numpy()[ids]) if two_way else None
    options = dict(feed=feed) if two_way else {}

    if len(chosen) == 1:
        solver_type = adapter(chosen[0])
        inner, total, cost = _stage_schedule(solver_type, specs, config, wall, speed, len(ids))
        rtf = 1000/(config.control_hz*cost)
        if rtf < opts.min_rtf:
            raise ValueError(f'particles: estimated {cost:.2f} ms/frame, {total} substeps, min wall {wall:g} m, '
                             f'RTF {rtf:.3f} below min_rtf {opts.min_rtf}; raise spacing_m or lower volume_ml')
        pbf = solver_type(model, [(start, end) for _, start, end in spans], config.particles,
                          list(cavities.values()), shapes, ids, wall, **options)
        pbf.measures.support = SpillSupport(model, shapes, ids, cavities.values(), spans, specs, pbf.body_q_sub)
        if opts.surface_fluids:
            pbf.surface_fluids = _surface_fluids(surface_fluids, model, opts, cavities, spans, config, specs, shapes, ids)
        from .lifecycle import ParticleLifecycle, has_particle_lifecycle
        if has_particle_lifecycle(config):
            pbf.lifecycle = ParticleLifecycle(model, config, spans, specs, shapes=shapes, shape_ids=ids)
        report = dict(coupling=opts.coupling, entities=rows,
                      containers=[dict(name=c.name, cavity_ml=c.cavity_ml, min_wall_m=c.min_wall_m) for c in cavities.values()],
                      inner_substeps=inner, total_substeps=total, v_max_mps=speed, est_ms_per_frame=cost, est_rtf=rtf)
        if opts.surface_fluids:
            report['surface_fluids'] = [dict(name=l.name, container=l.cavity.name, max_ml=round(l.profile.max_ml, 2))
                                        for l in pbf.surface_fluids.layers]
        pbf.reset(start)  # the first substep sweeps colliders from the scene's start poses, not from the joint-zero ones
        return pbf, report

    # Multi-solver composite: deterministic sorted order ('mpm' before 'pbf' so MPM sees zero prior impulse
    # when predicting its two-way collider velocity, and PBF adds its impulses onto the shared feed afterwards).
    stage_specs = []
    stage_reports = []
    total_cost = 0.0
    max_inner = 1
    for solver_name in chosen:
        idxs = [i for i, (kind, _, _) in enumerate(specs) if kind.solver == solver_name]
        g_entities = [config.particles[i] for i in idxs]
        g_spans = [(spans[i][1], spans[i][2]) for i in idxs]
        g_specs = [specs[i] for i in idxs]
        solver_type = adapter(solver_name)
        g_inner, g_total, g_cost = _stage_schedule(solver_type, g_specs, config, wall, speed, len(ids))
        total_cost += g_cost
        max_inner = max(max_inner, g_inner)
        stage_specs.append((solver_name, solver_type, g_spans, g_entities, g_inner))
        stage_reports.append(dict(solver=solver_name, inner_substeps=g_inner, total_substeps=g_total, est_ms_per_frame=g_cost))
    rtf = 1000/(config.control_hz*total_cost)
    if rtf < opts.min_rtf:
        raise ValueError(f'particles: estimated {total_cost:.2f} ms/frame, solvers {", ".join(chosen)}, min wall {wall:g} m, '
                         f'RTF {rtf:.3f} below min_rtf {opts.min_rtf}; raise spacing_m or lower volume_ml')
    stages = []
    for solver_name, solver_type, g_spans, g_entities, g_inner in stage_specs:
        stage_solver = solver_type(model, g_spans, g_entities, list(cavities.values()), shapes, ids, wall, **options)
        stages.append((solver_name, stage_solver, g_inner))
    composite = CompositeParticleSolver(model, stages, feed=feed, boundary_exchange=boundary_exchange)
    support = SpillSupport(model, shapes, ids, cavities.values(), spans, specs, composite.body_q_sub)
    for _, stage, _ in stages:
        stage.measures.support = support
    if opts.surface_fluids:
        composite.surface_fluids = _surface_fluids(surface_fluids, model, opts, cavities, spans, config, specs, shapes, ids)
    from .lifecycle import ParticleLifecycle, has_particle_lifecycle
    if has_particle_lifecycle(config):
        composite.lifecycle = ParticleLifecycle(model, config, spans, specs, shapes=shapes, shape_ids=ids)
    report = dict(coupling=opts.coupling, solvers=chosen, stages=stage_reports, entities=rows,
                  containers=[dict(name=c.name, cavity_ml=c.cavity_ml, min_wall_m=c.min_wall_m) for c in cavities.values()],
                  inner_substeps=max_inner, total_substeps=max_inner*config.substeps, v_max_mps=speed,
                  est_ms_per_frame=total_cost, est_rtf=rtf)
    composite.reset(start)
    return composite, report


@wp.kernel
def interpolate(start: wp.array(dtype=wp.transform), end: wp.array(dtype=wp.transform), fraction: float,
                poses: wp.array(dtype=wp.transform)):
    i = wp.tid()
    poses[i] = wp.transform(wp.lerp(wp.transform_get_translation(start[i]), wp.transform_get_translation(end[i]), fraction),
                            wp.quat_slerp(wp.transform_get_rotation(start[i]), wp.transform_get_rotation(end[i]), fraction))


class ParticleCoupler:
    """Gather particle impulses on the unloaded rigid trajectory, then solve with their reaction."""

    def __init__(self, model, rigid, pbf, inner_substeps):
        self.model, self.rigid, self.pbf, self.inner_substeps = model, rigid, pbf, inner_substeps
        self.feed = getattr(pbf, 'feed', None)
        self.prediction = self.feed.rigid_prediction(rigid) if self.feed is not None else None
        self.surface_fluids = getattr(pbf, 'surface_fluids', None)
        self.lifecycle = getattr(pbf, 'lifecycle', None)
        self._initial_flags = wp.clone(model.particle_flags) if (self.surface_fluids is not None or self.lifecycle is not None) else None
        self.scratch = SimpleNamespace(particle_q=wp.empty_like(model.particle_q), particle_qd=wp.empty_like(model.particle_qd))

    def notify_model_changed(self, flags):
        self.rigid.notify_model_changed(flags)
        self.pbf.notify_model_changed(flags)

    def carry_from(self, previous, mapping):
        old, new = mapping.old, mapping.new
        for state in (new.state_0, new.state_1):
            for field in ('particle_q', 'particle_qd', 'particle_f'):
                wp.copy(getattr(state, field), getattr(old.state_0, field))
        wp.copy(self.model.particle_flags, old.model.particle_flags)
        if self.lifecycle is not None:
            saved = previous.lifecycle.checkpoint_arrays()
            for name, dest in self.lifecycle.checkpoint_arrays().items():
                wp.copy(dest, saved[name])
        arrays = previous.pbf.checkpoint_arrays()
        for name, dest in self.pbf.checkpoint_arrays().items():
            if name in ('body_q_sub', 'body_q_swept'):
                wp.copy(dest, new.state_0.body_q)
            elif name not in ('world', 'lower', 'upper'):
                wp.copy(dest, arrays[name])
        self.pbf.poses()
        if self.feed is not None:
            for name, dest in self.feed.state_arrays().items():
                dest.assign(mapping.wrenches(previous.feed.state_arrays()[name].numpy()))

    def bind_state_fields(self, state_0, state_1, initial, effects):
        if hasattr(state_0, "particle_temperature"):
            fields = [e.particle_temperature for e in effects if hasattr(e, "particle_temperature")]
            field = fields[0] if fields else state_0.particle_temperature
            if any(other is not field for other in fields):
                raise ValueError("effects registered incompatible particle_temperature fields")
            state_0.particle_temperature = state_1.particle_temperature = field
            wp.copy(initial.particle_temperature, field)
        if self.lifecycle is not None:
            for name, extension in self.lifecycle.extensions.items():
                extension.bind_fields(name, effects)

    @property
    def mjw_data(self):
        return self.rigid.mjw_data

    def bind_boundary(self, boundary):
        self.pbf.bind_boundary(boundary)

    def reset(self, state):
        if self._initial_flags is not None:
            wp.copy(self.model.particle_flags, self._initial_flags)
        if self.surface_fluids is not None:
            self.surface_fluids.reset()
        if self.lifecycle is not None:
            self.lifecycle.reset()
        self.rigid.reset(state)
        self.pbf.reset(state)
        if self.feed is not None:
            self.feed.reset()

    def before_replay(self, state):
        stages = self.pbf.stages if isinstance(self.pbf, CompositeParticleSolver) else ((None, self.pbf, None),)
        for _, stage, _ in stages:
            if hasattr(stage, 'before_replay'):
                stage.before_replay(state)

    def snapshot(self, particle_qd, positions=None):
        """State fields the published snapshot carries: liquid regions per container and per-body particle loads."""
        if name := getattr(self.pbf, "filled_shell", None):
            return dict(particle_regions={name: {"material": "filled_shell"}}, particle_loads=self.particle_forces())
        extra = self.surface_fluids.absorbed_volumes_ml() if self.surface_fluids is not None else None
        out = dict(particle_regions=self.pbf.measures.regions(particle_qd, extra_volumes_ml=extra, lifecycle=self.lifecycle, positions=positions),
                   particle_loads=self.particle_forces())
        if self.surface_fluids is not None:
            out['surface_fluids'] = self.surface_fluids.snapshot()
        if self.lifecycle is not None and self.lifecycle.n_sinks:
            out['particle_sinks'] = self.lifecycle.snapshot_sinks()
        return out

    def particle_forces(self):
        """{body label: [fx, fy, fz]} (N, world) the particles applied to each body during the last rigid step (empty
        for one-way scenes)."""
        if self.feed is None:
            return {}
        forces = {k: list(v) for k, v in self.feed.forces().items()}
        if self.surface_fluids is not None:
            for k, v in self.surface_fluids.weight_forces_dict().items():
                cur = forces.get(k, [0.0, 0.0, 0.0])
                forces[k] = [cur[0] + v[0], cur[1] + v[1], cur[2] + v[2]]
        return forces

    def _run_stage(self, stage, stage_inner, state_in, state_out, control, dt):
        if hasattr(stage, 'rigid_step'):
            stage.rigid_step(state_in, state_out, dt, stage_inner)
        for update, start, end in getattr(stage, "material_updates", ()):
            update(state_in, stage.material_parameters, start, end)
        source = state_in
        for j in range(stage_inner):
            if self.model.body_count and stage.body_q_sub is not None:
                wp.launch(interpolate, self.model.body_count, [state_in.body_q, state_out.body_q, (j+1)/stage_inner,
                          stage.body_q_sub], device=self.model.device)
            target = state_out if (stage_inner-j)%2 else self.scratch
            for reservoir in stage.measures.emitters.values():
                reservoir.step(source, state_out, stage.body_q_sub, dt/stage_inner)
            stage.step(source, target, control, None, dt/stage_inner)
            if self.surface_fluids is not None and hasattr(stage, 'fluid'):
                self.surface_fluids.absorb_substep(target.particle_q, target.particle_qd, stage.body_q_sub,
                                                   stage.fluid.spacing, stage.measures.region)
            source = target

    def step(self, state_in, state_out, control, contacts, dt):
        if self.prediction is not None:
            if self.surface_fluids is not None:
                self.surface_fluids.apply_two_way_weight(state_in.body_f)
            self.prediction.step(state_in, state_out, control, dt)
        else:
            self.rigid.step(state_in, state_out, control, None, dt)
        if isinstance(self.pbf, CompositeParticleSolver):
            self.pbf.step(self._run_stage, state_in, state_out, control, dt)
        else:
            self._run_stage(self.pbf, self.inner_substeps, state_in, state_out, control, dt)
        if self.feed is not None:
            self.feed.stage(state_in, dt)
            self.rigid.step(state_in, state_out, control, None, dt)
