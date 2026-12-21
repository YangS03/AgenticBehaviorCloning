"""Plastic particle materials on Newton's implicit MPM: dough (von Mises, experimental) and grains (Drucker-Prager).

Newton's SolverImplicitMPM bounds the deviatoric stress by the material's yield stress (von Mises; friction 0, no
hardening) and adds a Bingham viscosity above it, so a press that exceeds the yield stress leaves a permanent dent
while the elastic part springs back. With a friction coefficient and no yield stress the same solver is a
Drucker-Prager granular flow (sand, rice, beans). One-way, rigid bodies are kinematic MPM colliders at the
interpolated substep poses (the material does not push back). Two-way (particle_options.coupling), the contact solve
uses the mobility supplied by the rigid solver. Each collider moves at the velocity it would reach
over the current rigid step without the particles (SolverPlasticMPM.rigid_step) plus what the earlier substeps of the
step returned, and the collider impulses of every substep are summed per body into the
coupler's wrench feed for that same rigid step. The MPM history (elastic strain, plastic volume ratio, APIC velocity
gradient) lives in this adapter's own State, so the coupler's scratch buffers carry positions and velocities only.

A material may choose the collider basis. Grains use the particle basis 'pic27': each particle is kept outside the
exact collider distance. The grid bases (S2, the default, and Q1) give a grid node one collider normal and velocity
for the particles on both sides of a wall: 5-10 mm cup walls at 5 mm voxels leaked 46-237 of 7128 grains in a 4.5 s
pour from a kinematic box cup; pic27 leaked none. A material's wall_friction replaces the shape friction (a
rigid-rigid value, 1 by default) on every collider.
"""
from dataclasses import replace

import newton
import numpy as np
import warp as wp
from newton._src.solvers.implicit_mpm.rasterized_collisions import Collider, _ALL_COLLIDER_WORLDS, collision_sdf
from newton.solvers import SolverImplicitMPM

from ...core.particles.measures import Measures
from .rheology import CellContactMPM
from .sweep import sweep_colliders


@wp.kernel
def impulse_rows(scale: float, ids: wp.array(dtype=int), impulses: wp.array(dtype=wp.vec3),
                 positions: wp.array(dtype=wp.vec3), collider_body: wp.array(dtype=int), q: wp.array(dtype=wp.transform),
                 com: wp.array(dtype=wp.vec3), body: wp.array(dtype=int), linear: wp.array(dtype=wp.vec3),
                 angular: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    b = int(-1)
    c = ids[i]
    if c >= 0 and c < collider_body.shape[0]:
        b = collider_body[c]
    if b < 0:
        body[i] = -1
        return
    j = scale*impulses[i]
    body[i] = b
    linear[i] = j
    angular[i] = wp.cross(positions[i]-wp.transform_point(q[b],com[b]),j)


@wp.kernel
def projection_rows(q: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3), projected_v: wp.array(dtype=wp.vec3),
                    mass: wp.array(dtype=float), worlds: wp.array(dtype=int), collider: Collider, gap: float,
                    body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
                    body_q_prev: wp.array(dtype=wp.transform), dt: float, body_com: wp.array(dtype=wp.vec3),
                    body: wp.array(dtype=int), linear: wp.array(dtype=wp.vec3), angular: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    body[i] = -1
    j = mass[i] * (v[i] - projected_v[i])
    if j == wp.vec3(0.0):
        return
    world = int(_ALL_COLLIDER_WORLDS)
    if worlds:
        world = worlds[i]
    # Repeat Newton's projection query at its input position to identify the reacting collider.
    collider.query_max_dist = gap
    collider.query_reach = gap
    sdf, normal, velocity, cid, material = collision_sdf(q[i], world, collider, body_q, body_qd, body_q_prev, dt)
    b = collider.collider_body_index[cid]
    body[i] = b
    if b >= 0:
        linear[i] = j
        angular[i] = wp.cross(q[i] - wp.transform_point(body_q[b], body_com[b]), j)


# Material parameter -> Newton per-particle attribute mpm:<name>.
ATTRIBUTES = ('young_modulus', 'poisson_ratio', 'yield_stress', 'viscosity', 'friction', 'yield_pressure',
              'tensile_yield_ratio')
# Optional material parameter -> SolverImplicitMPM.Config field.
CONFIG = {'iterations': 'max_iterations', 'carry_residual_strain': 'carry_residual_strain',
          'collider': 'collider_basis', 'volume_recovery_time': 'volume_recovery_time'}


class _MPMModelView:
    """MPM-local collider geometry and particle flags on the shared Newton model."""

    def __init__(self, model, masked_flags):
        self._model = model
        self.particle_flags = masked_flags

    def __getattr__(self, name):
        return getattr(self._model, name)


class SolverPlasticMPM(newton.solvers.SolverBase):
    # ms per substep = SUBSTEP_MS + PARTICLE_MS * particles, rigid step folded in (CUDA graph, 50 iterations): fitted
    # to granular-pour on a reference RTX PRO 5000 while other jobs used it at 100 % (2560 and 7680 particles, 4 and 8
    # substeps: 50-88 ms per frame). Eager runs are slower: dough-press, 3072 particles x 4 substeps, took 183 ms/frame.
    SUBSTEP_MS = 8.
    PARTICLE_MS = 4e-4

    @staticmethod
    def particle_attributes(builder, kind):
        """Registers Newton's mpm:* attributes (idempotent) and returns this material's per-particle values."""
        SolverImplicitMPM.register_custom_attributes(builder)
        values = {f'mpm:{name}': float(kind.params[name]) for name in ATTRIBUTES}
        if kind.phase == 'granular':
            # Dilation during free flow can overflow float32 Jp. Grains have zero hardening, so Jp
            # does not enter their yield law. Dough still tracks plastic volume.
            values.update({'mpm:softening_rate': 0., 'mpm:hardening_rate': 0.})
        return values

    @staticmethod
    def contact_length(kind, spacing):
        """Reach of a collider into the material: one voxel."""
        return kind.params['voxel_ratio']*spacing

    @classmethod
    def cost_ms(cls, specs, substeps, shapes):
        """Estimated ms per control step for specs [(kind, spacing, count)] over `substeps` particle substeps."""
        return substeps*(cls.SUBSTEP_MS+cls.PARTICLE_MS*sum(n for _, _, n in specs))

    def __init__(self, model, spans, entities, cavities, shapes, indices, min_wall_m, feed=None):
        super().__init__(model)
        from ...core.particles.seeding import recipe
        specs = [recipe(entity) for entity in entities]
        kind = specs[0][0]
        if any(entity.iterations is not None for entity in entities):
            kind = replace(kind, params={**kind.params, 'iterations': max(k.params['iterations'] for k, _, _ in specs)})
        spacing = np.zeros(model.particle_count)
        self.spans = tuple(spans)
        self.boundary = None
        self.shell_collider = None
        self.filled_shell = entities[0].name if kind.name == "filled_shell" else None
        for (_, s, _), (start, end) in zip(specs, self.spans, strict=True):
            spacing[start:end] = s
        owned = sum(end - start for start, end in self.spans)
        if owned < model.particle_count:
            flags_np = model.particle_flags.numpy().copy()
            own_mask = np.zeros(model.particle_count, dtype=bool)
            for start, end in self.spans:
                own_mask[start:end] = True
            flags_np[~own_mask] &= ~int(newton.ParticleFlags.ACTIVE)
            mpm_model = _MPMModelView(model, wp.array(flags_np, dtype=model.particle_flags.dtype, device=model.device))
        else:
            mpm_model = model
        shape_types = model.shape_type.numpy().copy()
        ellipsoids = indices[shape_types[indices] == int(newton.GeoType.ELLIPSOID)]
        if len(ellipsoids):
            if mpm_model is model:
                mpm_model = _MPMModelView(model, model.particle_flags)
            # Newton scales mesh vertices by shape_scale, the three ellipsoid radii.
            sphere = newton.Mesh.create_sphere(1., compute_normals=False, compute_uvs=False, compute_inertia=False)
            mpm_model.shape_source = list(model.shape_source)
            for i in ellipsoids:
                mpm_model.shape_source[i] = sphere
            shape_types[ellipsoids] = int(newton.GeoType.MESH)
            mpm_model.shape_type = wp.array(shape_types, dtype=model.shape_type.dtype, device=model.device)
        self.stage_flags = mpm_model.particle_flags
        has_mesh = bool((shape_types[indices] == int(newton.GeoType.MESH)).any()) if len(indices) else False
        config = SolverImplicitMPM.Config(
            voxel_size=kind.params['voxel_ratio'] * min(s for _, s, _ in specs), collider_velocity_mode='backward' if feed is None else 'forward',
            # A particle fills at most one cell: a fixed sparse-grid capacity, so the step can be graph-captured.
            max_active_cell_count=max(1, owned),
            collider_winding_number=has_mesh,
            **{field: kind.params[key] for key, field in CONFIG.items() if key in kind.params})
        self.mpm = CellContactMPM(mpm_model, config)
        self.material_parameters = self.mpm._mpm_model.material_parameters
        self.material_updates = [(k.update_material, a, b) for (k, _, _), (a, b) in zip(specs, spans)
                                 if hasattr(k, "update_material")]
        # Derived coefficients are solver scratch. Keep the checkpointed model immutable.
        for field in sorted({f for (kind, _, _) in specs for f in getattr(kind, "mutable_parameters", ())}):
            setattr(self.material_parameters, field, wp.clone(getattr(self.material_parameters, field)))
        # Zero collider mass: every body is a kinematic boundary the material cannot move. Default collider discovery
        # makes one collider for the static shapes and one per body with particle-colliding shapes.
        walls = [k.params['wall_friction'] for k, _, _ in specs if 'wall_friction' in k.params]
        friction = None
        if walls:
            flags = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_PARTICLES)
            bodies = model.shape_body.numpy()[flags > 0]
            friction = [min(walls)]*(int((bodies < 0).any()) + len(set(bodies[bodies >= 0].tolist())))
        self.feed = feed
        device = model.device
        if feed is None:
            self.mpm.setup_collider(body_mass=wp.zeros(model.body_count, dtype=float, device=device),
                                    collider_friction=friction)
        else:
            self.mpm.setup_collider(collider_friction=friction)
        self.body_q_sub = wp.clone(model.body_q) if model.body_count else None
        self.body_q_swept = wp.clone(model.body_q) if model.body_count else None  # pose at the last substep
        self.history = model.state()
        if self.body_q_sub is not None:
            self.history.body_q = self.body_q_sub
        if feed is not None:
            self.body_qd_sub = self.history.body_qd
            self.free_qd = wp.zeros_like(self.body_qd_sub)
            self.before_projection_q = wp.empty_like(self.history.particle_q)
            self.before_projection_v = wp.empty_like(self.history.particle_qd)
            rows = max(model.particle_count, 1, self.mpm._scratchpad.collider_ids.shape[0])
            self.rows = (wp.full(rows, -1, dtype=int, device=device),
                         *(wp.zeros(rows, dtype=wp.vec3, device=device) for _ in range(2)))
        named_spans = [(entity.name, start, end) for entity, (start, end) in zip(entities, self.spans)]
        readouts = {e.name: (k.deposit_readout, s) for e, (k, s, _) in zip(entities, specs) if k.deposit_readout}
        self.measures = Measures(model, cavities, named_spans, wp.array(spacing, dtype=float, device=model.device),
                                 entities, readouts)
        self.reset(model)

    def notify_model_changed(self, flags):
        self.mpm.notify_model_changed(flags)

    def bind_contact_response(self, response):
        self.response = response
        self.mpm._build_collider_rigidity_operator = response.operator

    def bind_boundary(self, boundary):
        """An inward moving mesh replaces all rigid grain colliders. Only the shell touches bodies."""
        self.boundary = boundary
        self.mpm.setup_collider(collider_meshes=[boundary.inner], collider_friction=[boundary.friction])

    def rigid_step(self, state_in, state_out, dt, inner):
        """Predict free velocity for contacts before the rigid solve."""
        if self.feed is not None and self.model.body_count:
            if self.boundary is None:
                self.response.refresh(state_in)
            wp.copy(self.free_qd, state_out.body_qd)

    def checkpoint_arrays(self):
        """{name: wp.array} of every value one step carries into the next besides the Newton State and model: the
        MPM particle history, the collider pose of the last substep, the stress/impulse warm starts and the
        sparse-grid status words."""
        h, last = self.history, self.mpm._last_step_data
        arrays = {}
        if self.body_q_sub is not None:
            arrays['body_q_sub'] = self.body_q_sub
            arrays['body_q_swept'] = self.body_q_swept
        if self.feed is not None and self.model.body_count:
            arrays['body_qd_sub'] = self.body_qd_sub
        arrays.update({f'history.{k}': v for k, v in vars(h.mpm).items() if isinstance(v, wp.array)})
        for name in ('body_q_prev', 'impulse_keys', 'impulse_nodes', 'impulse_values'):
            if getattr(last, name, None) is not None:
                arrays[f'last.{name}'] = getattr(last, name)
        for name in ('ws_impulse_field', 'ws_stress_field'):
            if getattr(last, name, None) is not None:
                arrays[f'last.{name}'] = getattr(last, name).dof_values
        if last.gimp_stress is not None:
            arrays.update({f'last.gimp_stress.{i}': v for i, v in enumerate(last.gimp_stress)})
        for name in ('_grid_status', '_grid_accumulated_status'):
            if getattr(self.mpm, name, None) is not None:
                arrays[f'grid.{name.strip("_")}'] = getattr(self.mpm, name)
        arrays.update({f'measures.{k}': v for k, v in self.measures.checkpoint_arrays().items()})
        return arrays

    def reset(self, state):
        h = self.history
        if self.body_q_sub is not None and state.body_q is not None:
            wp.copy(self.body_q_sub, state.body_q)
            wp.copy(self.body_q_swept, state.body_q)
        if self.feed is not None and self.model.body_count and state.body_qd is not None:
            wp.copy(self.body_qd_sub, state.body_qd)
        wp.copy(h.particle_q, state.particle_q)
        wp.copy(h.particle_qd, state.particle_qd)
        self.mpm.reset(h)
        self.measures.reset(state.particle_q, state.body_q)

    def check(self):
        """Raises if the sparse grid outgrew its capacity since the last check (reads back one status word)."""
        self.mpm.check_sparse_grid_rebuild_status()

    def step(self, state_in, state_out, control, contacts, dt):
        if self.measures.emitters:
            if self.stage_flags is not self.model.particle_flags:
                for start, end in self.spans:
                    wp.copy(self.stage_flags[start:end], self.model.particle_flags[start:end])
            self.mpm._mpm_model.refresh_particle_flags()
        h = self.history
        for start, end in self.spans:
            count = end - start
            wp.copy(h.particle_q, state_in.particle_q, dest_offset=start, src_offset=start, count=count)
            wp.copy(h.particle_qd, state_in.particle_qd, dest_offset=start, src_offset=start, count=count)
        two_way = self.boundary is None and self.feed is not None and self.model.body_count
        if two_way:
            self._collider_velocity()
        self.mpm.step(h, h, None, None, dt)
        if self.boundary:
            self.boundary.check_centres(h.particle_q, h.particle_qd, 0)
            self.boundary.accumulate(h.collider_ids, h.impulse_field.dof_values, h.collider_position_field.dof_values,
                                     -self.mpm.voxel_size**3)
        elif two_way:
            self._collect(h)
            # The projection moves particles with the collider velocity after this substep's impulse: with the
            # velocity before it, a resting box pushes the grains below it away at its free-fall speed and sinks.
            self._collider_velocity()
            wp.copy(self.before_projection_q, h.particle_q)
            wp.copy(self.before_projection_v, h.particle_qd)
        self.mpm.project_outside(h, h, dt)
        if two_way:
            self._collect_projection(h, dt)
        if self.boundary is None:
            self._sweep(state_in.particle_q, h, dt)
        if self.shell_collider is not None:
            self.shell_collider.advance_mpm(state_in.particle_q, h.particle_q, h.particle_qd,
                                            self.model.particle_radius, self.stage_flags, dt)
        if self.boundary:
            self.boundary.check_centres(h.particle_q, h.particle_qd, 1)
        for start, end in self.spans:
            count = end - start
            wp.copy(state_out.particle_q, h.particle_q, dest_offset=start, src_offset=start, count=count)
            wp.copy(state_out.particle_qd, h.particle_qd, dest_offset=start, src_offset=start, count=count)
        self.measures.update(state_out.particle_q, self.body_q_sub, state_in.particle_qd, state_out.particle_qd, dt)

    def _sweep(self, start, h, dt):
        """Keeps every particle on the side of the rigid colliders it started the substep on."""
        model, two_way = self.model, self.feed is not None and self.model.body_count
        n = model.particle_count
        wp.launch(sweep_colliders, n, [start, self.stage_flags, model.particle_mass, model.particle_radius,
                  self.mpm._particle_environment, self.mpm._mpm_model.collider, self.body_q_swept, self.body_q_sub,
                  self.body_qd_sub if two_way else None, dt, h.particle_q, h.particle_qd, h.mpm.particle_qd_grad,
                  *(self.rows if two_way else (None, None, None))], device=model.device)
        if two_way:
            self.feed.add(*self.rows, count=n)
        if self.body_q_sub is not None:
            wp.copy(self.body_q_swept, self.body_q_sub)

    def _collider_velocity(self):
        self.response.collider_velocity(self.free_qd, self.feed.impulse, self.body_qd_sub)

    def _collect_projection(self, h, dt):
        n = self.model.particle_count
        wp.launch(projection_rows, n, [self.before_projection_q, self.before_projection_v, h.particle_qd,
                  self.model.particle_mass, self.mpm._particle_environment, self.mpm._mpm_model.collider,
                  self.mpm._default_query_distance(), self.body_q_sub, self.body_qd_sub, None, dt,
                  self.model.body_com, *self.rows], device=self.model.device)
        self.feed.add(*self.rows, count=n)

    def _collect(self, h):
        ids = h.collider_ids
        n = ids.shape[0]
        if n == 0:
            return
        body, linear, angular = self.rows
        if n > body.shape[0]:  # eager runs only: a captured step keeps its buffers
            self.rows = body, linear, angular = (wp.full(n, -1, dtype=int, device=ids.device),
                                                 *(wp.zeros(n, dtype=wp.vec3, device=ids.device) for _ in range(2)))
        wp.launch(impulse_rows, n, [-self.mpm.voxel_size**3, ids, h.impulse_field.dof_values,
                  h.collider_position_field.dof_values, self.mpm.collider_body_index, self.body_q_sub,
                  self.model.body_com, body, linear, angular], device=ids.device)
        self.feed.add(body, linear, angular, count=n)

    def volume_ratios(self):
        """Current over initial volume per entity: mean det(elastic strain) x plastic volume ratio (Jp)."""
        h = self.history
        ratio = np.linalg.det(h.mpm.particle_elastic_strain.numpy()) * h.mpm.particle_Jp.numpy()
        return {name: float(ratio[start:end].mean()) for name, start, end in self.measures.spans}
