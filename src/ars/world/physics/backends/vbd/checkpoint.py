"""Fixed pure-particle VBD state: scratch rebuilds before its next consumer."""
import hashlib
import inspect
import types
import json
from pathlib import Path
from enum import Enum

import newton
import numpy as np
import warp as wp
from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.world.physics.core.pins import COLLISION_FIELDS, CONTACT_FIELDS, COLLISION_SOURCES, methods_pinned
from ars.world.physics.backends.vbd.history_patch import verify

GUARD = 'vbd.particles_stateless.v1'
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'newton', 'ars.world.physics.core.pins', 'ars.world.physics.backends.vbd.history_patch', 'ars.world.physics.backends.vbd.self_contact_checkpoint'})
# Exact inventory is filled from the audited pinned constructor, not live discovery.
FIELDS = frozenset('_applied_module_options_revision _collision_frequency _collision_frequency_type _deprecated_particle_interval _empty_body_q _integrates_rigid_bodies _joint_mode_deprecation_warned _module_options _pipeline_contacts _rigid_contact_body0 _rigid_contact_body1 _rigid_contact_point0_world _rigid_contact_point1_world _rigid_contact_zero_count _rigid_contact_zero_force _rigid_freq_this_step _rigid_mode_this_step _self_contact_query_radius _update_rigid_history body_inv_inertia_effective body_inv_mass_effective body_particle_contact_material_kd body_particle_contact_material_ke body_particle_contact_material_mu body_particle_contact_penalty_k collision_pipeline friction_epsilon inertia integrate_with_external_rigid_solver iterations model particle_adjacency particle_collision_detection_interval particle_displacements particle_enable_self_contact particle_forces particle_hessians particle_q_prev particle_q_rest particle_rest_shape_contact_exclusion_radius particle_self_contact_evaluation_kernel_launch_size particle_self_contact_gap particle_self_contact_margin particle_topological_contact_filter_threshold pos_prev_collision_detection rigid_angular_beta rigid_avbd_gamma rigid_compliant_alm rigid_contact_alpha rigid_contact_hard rigid_contact_history rigid_contact_k_start_value rigid_joint_alpha rigid_joint_angular_k_start rigid_joint_angular_kd rigid_joint_angular_ke rigid_joint_linear_k_start rigid_joint_linear_kd rigid_joint_linear_ke rigid_linear_beta truncation_ts use_particle_tile_solve _has_joint_mimics _mimic_body_deltas _particle_contact_adjacency_initialized _particle_contact_head _particle_contact_next _particle_contact_use_gather _particle_contact_worker_count _self_contact_freq_this_step _self_contact_mode_this_step _tiled_elasticity_kernel _tiled_elasticity_particles_per_block dat_conservative_bound_relaxation rigid_soft_contact_use_log_barrier rigid_soft_dat_use_interval_arithmetic rigid_soft_enable_dat'.split())
ADJACENCY = ('edge_tri_indices', 'tri_edge_indices', 'v_adj_tris', 'v_adj_tris_offsets',
             'v_adj_edges', 'v_adj_edges_offsets', 'v_adj_springs',
             'v_adj_springs_offsets', 'v_adj_tets', 'v_adj_tets_offsets')
REBUILT = frozenset(('particle_q_prev', 'inertia', 'particle_forces', 'particle_hessians',
    'pos_prev_collision_detection', 'particle_displacements', 'truncation_ts',
    'body_particle_contact_penalty_k', 'body_particle_contact_material_ke',
    'body_particle_contact_material_kd', 'body_particle_contact_material_mu'))
# Newton 1.7 deterministic gather adjacency (int32 linked lists): rebuilt in
# _refresh_body_particle_contact_state together with the body-particle contact lists above.
REBUILT_INDEX = frozenset(('_particle_contact_head', '_particle_contact_next'))
SCHEDULE = frozenset(('_applied_module_options_revision', '_self_contact_mode_this_step',
    '_self_contact_freq_this_step', '_rigid_mode_this_step', '_rigid_freq_this_step',
    '_particle_contact_adjacency_initialized'))

def _plain(value):
    if isinstance(value, Enum):return str(value)
    if type(value) in (str, int, float, bool) or value is None:return value
    if isinstance(value, dict):
        return sorted((getattr(k, '__name__', str(k)), _plain(v)) for k,v in value.items())
    raise ValueError('unadapted VBD launch parameter type: '+type(value).__name__)

class ParticleHistory:
    """Pure-particle VBD (namespace `particles`): no fields of its own. Particle positions and velocities are
    native.state fields; every solver and collision buffer is fixed or rebuilt before its next consumer, which
    this provider verifies (fixed digests, source pins, pinned methods)."""
    namespace = 'particles'
    version = 'ars.vbd-particles-checkpoint.v3'
    json_fields = frozenset()

    def __init__(self, execution, *, one_way=None, texture_sdf=None):
        self.one_way=one_way
        self.texture_sdf=texture_sdf
        solver=execution.solver if one_way is None else one_way.soft
        cls,_ = verify()
        if type(solver) is not cls:raise ValueError('unexpected VBD particle owner')
        self.execution=execution
        self.solver=solver
        self.collision=execution.collision if one_way is None else one_way.collision
        self.contacts=execution.contacts if one_way is None else one_way.contacts
        root=Path(newton.__file__).resolve().parent
        self.sources = sources = {**COLLISION_SOURCES, **({'_src/geometry/soft_contacts_sdf.py': 'd6b9ffc9a70f3352f6eff1adf3e0c1acda93c05381d5c10d056a7da4d6d5173f', '_src/geometry/sdf_texture.py': 'e96a947eea0f857943676b1ffa49b05b1df0d17de1b25bd6558fcbd665bee3e8'} if one_way is not None else {})}
        for name,expected in sources.items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
                raise RuntimeError('VBD particle collision source mismatch: '+name)
        self.model=solver.model
        # Execution restored initial positions after warmup; contact scratch is stale.
        self.derived_valid=False
        self.methods=methods_pinned(cls,root/'_src/solvers/vbd/solver_vbd.py',
            ('__init__','step','reset','_initialize_particles','_refresh_body_particle_contact_state',
             '_solve_particle_iteration','_finalize_particles'))
        self.methods+=methods_pinned(newton.CollisionPipeline,root/'_src/sim/collide.py',('__init__','collide','contacts'))
        self.adjacency=solver.particle_adjacency
        self.self_contact = next((e.collision_history(execution) for e in execution.effects
                                  if hasattr(e, 'collision_history')), None)
        self._validate()
        self.addresses=self._addresses()
        self.fixed=self._fixed()
        self.collision_addresses=self._collision_addresses()
        self.collision_fixed=self._collision_fixed()

    def _validate(self):
        s=self.solver
        if any(getattr(cls,name) is not function for cls,name,function in self.methods):
            raise RuntimeError('VBD particle source method replaced')
        if s.particle_adjacency is not self.adjacency:
            raise ValueError('VBD particle adjacency owner replaced')
        fields=FIELDS
        if self.self_contact is not None:
            from ars.world.physics.backends.vbd.self_contact_checkpoint import SOLVER_FIELDS
            fields=fields|SOLVER_FIELDS
        if set(vars(s)) != fields:
            raise ValueError('unadapted VBD particle fields: '+','.join(sorted(set(vars(s)) ^ fields)))
        adjacency=s.particle_adjacency
        if set(vars(adjacency)) != set(ADJACENCY) | {'_ctype'} | {'_'+n+'_grad' for n in ADJACENCY}:
            raise ValueError('unadapted VBD particle adjacency fields')
        if any(getattr(adjacency,'_'+n+'_grad') is not None for n in ADJACENCY):
            raise ValueError('VBD particle gradients are not adapted')
        self._validate_collision()
        external = self.one_way is not None
        if (s.model is not self.model or not s.model.particle_count
                or (not external and (s.model.body_count or s.model.joint_count))
                or s.particle_enable_self_contact != (self.self_contact is not None) or s.use_particle_tile_solve
                or s.integrate_with_external_rigid_solver != external or s._integrates_rigid_bodies
                or s.collision_pipeline is not None or s._pipeline_contacts is not None
                or not s._update_rigid_history):
            raise ValueError('VBD particle state contract requires pure particles and external per-step collision')

    def _validate_collision(self):
        c=self.collision;p=self.contacts
        owner=self.execution if self.one_way is None else self.one_way
        if (owner.collision is not c or owner.contacts is not p or c.model is not self.model
                or self.one_way is not None and (self.execution.solver is not owner or owner.soft is not self.solver)):
            raise ValueError('VBD collision owner replaced')
        if type(c) is not newton.CollisionPipeline or type(p) is not newton.Contacts:
            raise ValueError('unexpected VBD collision type')
        if set(vars(c)) != COLLISION_FIELDS or set(vars(p)) != CONTACT_FIELDS:
            raise ValueError('unadapted VBD collision fields')
        full_surface=c.enable_rigid_soft_full_surface_contact
        if (full_surface != p._enable_rigid_soft_full_surface_contact
                or full_surface and self.one_way is None
                or c.requires_grad or p.requires_grad or c._soft_self_contact_detector is not None
                or p.soft_self_contact_data is not None or c._matching_enabled or c._matching_sticky
                or c.contact_report or p.contact_matching or p.contact_report
                or c.hydroelastic_sdf is not None or c._contact_sorter is not None
                or c._contact_matcher is not None or c._speculative_enabled):
            raise ValueError('VBD particle collision profile is not adapted')
        pairs=c.soft_contact_pair_count;capacity=c.soft_contact_max
        extra=len(c.soft_edge_rigid_pairs)+len(c.soft_face_rigid_pairs)
        if full_surface and np.any(self.model._shape_sdf_index.numpy() >= 0) and self.texture_sdf is None:
            raise ValueError('OneWay volume SDF resources are not adapted')
        if (pairs!=len(c.soft_rigid_contact_pairs) or capacity<pairs+extra or p.soft_contact_max!=capacity
                or extra and not full_surface):
            raise ValueError('VBD soft contact capacity cannot cover every launch pair')
        for name in ('particle','indices','barycentric','shape','body_pos','body_vel','normal','tids'):
            if len(getattr(p,'soft_contact_'+name))!=capacity:
                raise ValueError('VBD soft contact buffer capacity mismatch')
        count=int(p.soft_contact_count.numpy()[0])
        if not 0<=count<=capacity:raise ValueError('VBD soft contact capacity overflow')

    def _collision_addresses(self):
        return tuple((label,name,id(v),v.ptr,tuple(v.shape),str(v.dtype))
            for label,obj in [('collision',self.collision),('contacts',self.contacts)]
            for name,v in sorted(vars(obj).items()) if isinstance(v,wp.array))

    def _collision_fixed(self):
        c=self.collision;digest=hashlib.sha256()
        for name in ('soft_rigid_contact_pairs','soft_edge_rigid_pairs','soft_face_rigid_pairs'):
            digest.update(name.encode());digest.update(getattr(c,name).numpy().tobytes())
        for label,obj in [('collision',c),('contacts',self.contacts)]:
            for name,v in sorted(vars(obj).items()):
                if type(v) in (str,bool,int,float) or v is None:
                    digest.update(json.dumps([label,name,v],allow_nan=False).encode())
        return digest.hexdigest()

    def _solver_arrays(self):
        for name,value in sorted(vars(self.solver).items()):
            if isinstance(value,wp.array):yield name,value
        for name in ADJACENCY:
            value=getattr(self.solver.particle_adjacency,name)
            if not isinstance(value,wp.array):raise ValueError('VBD adjacency layout mismatch')
            yield 'particle_adjacency.'+name,value

    def _addresses(self):
        return tuple((name,id(value),value.ptr,tuple(value.shape),str(value.dtype)) for name,value in self._solver_arrays())

    def _fixed(self):
        digest=hashlib.sha256()
        rebuilt=REBUILT|REBUILT_INDEX
        if self.self_contact is not None:
            from ars.world.physics.backends.vbd.self_contact_checkpoint import REBUILT_SOLVER
            rebuilt=rebuilt|REBUILT_SOLVER
            digest.update(self.self_contact.fixed.encode())
        for name,value in self._solver_arrays():
            if name not in rebuilt:
                digest.update(name.encode());digest.update(value.numpy().tobytes())
        for name,value in sorted(vars(self.solver).items()):
            if name not in SCHEDULE and name not in ('model','particle_adjacency','trimesh_collision_detector') and not isinstance(value,wp.array):
                digest.update(json.dumps([name,_plain(value)],sort_keys=True,allow_nan=False).encode())
        return digest.hexdigest()

    def identity(self):
        from ars.world.physics.backends.vbd.history_patch import FINGERPRINTS
        return dict(guard=GUARD, fixed=self.fixed, collision=self.collision_fixed, sources=self.sources, vbd=FINGERPRINTS,
                    self_contact=self.self_contact.fixed if self.self_contact is not None else None)

    def capture(self):
        return ()

    def validate(self, fields, step):
        if fields:
            raise ValueError('unexpected particle checkpoint fields: ' + ','.join(sorted(fields)))

    def restore(self, fields, step):
        self.derived_valid = False

    def check_live(self):
        self._validate()
        if self.self_contact is not None:self.self_contact.check_live()
        if self._addresses()!=self.addresses:raise ValueError('VBD particle buffer address/layout changed')
        if self._fixed()!=self.fixed:raise ValueError('VBD fixed particle parameters/topology changed')
        if self._collision_addresses()!=self.collision_addresses:
            raise ValueError('VBD collision buffer address/layout changed')
        if self._collision_fixed()!=self.collision_fixed:
            raise ValueError('VBD collision parameters/pairs changed')

    def ledger(self):
        rebuilt=REBUILT|REBUILT_INDEX
        if self.self_contact is not None:
            from ars.world.physics.backends.vbd.self_contact_checkpoint import REBUILT_SOLVER
            rebuilt=rebuilt|REBUILT_SOLVER
        return [dict(owner='vbd',field='solver.'+name,shape=list(value.shape),dtype=str(value.dtype),
            phase='post-control',strategy='FIXED_ADDRESS' if name=='trimesh_collision_info' else 'INVALIDATE' if name in rebuilt else 'FIXED',
            semantics='local pointer structure checked bytewise; rebuilt by cold constructor' if name=='trimesh_collision_info' else 'next step initializes before use; contacts rebuilt before each substep' if name in rebuilt else 'fixed solver topology or empty rigid state',
            validation='pinned SolverVBD.step/reset/_initialize_particles and independent restore windows')
            for name,value in self._solver_arrays()] + [dict(owner='collision',field='particle_shape_contacts',
            strategy='REBUILD',phase='before-each-substep',dtype=None,shape=None,
            semantics='one output at most per launch pair; fixed capacity covers every pair',
            validation='pinned particle/edge/face kernels write at most one record per pair; full-surface requires external-rigid contract; self-contact separate',
            pairs=self.collision.soft_contact_pair_count,capacity=self.collision.soft_contact_max)] + (self.self_contact.ledger() if self.self_contact is not None else [])


class VBDRigidCheckpoint(ArrayProvider):
    """VBD rigid/joint history exposed by the fingerprinted Newton 1.7 patch (solvers.vbd.history_patch)."""
    namespace = 'vbd'
    version = 'ars.vbd-rigid-checkpoint.v3'

    def __init__(self, execution):
        self.e = execution

    def identity(self):
        from ars.world.physics.backends.vbd.history_patch import FINGERPRINTS, PATCH_ID, SIGNATURES
        return dict(patch=PATCH_ID, fingerprints=FINGERPRINTS, signatures=SIGNATURES)

    def arrays(self):
        return [('vbd.' + name, value) for name, value in self.e.solver._ars_checkpoint_fields()]

    def restore(self, fields, step):
        self.assign_arrays(fields)
        self.e.solver._update_rigid_history = True
