"""MuJoCo integration state (namespace `mujoco`): the official INTEGRATION vector, the solver step counter and,
on MuJoCo Warp, the velocity-stage carry (cuda_codec.CONTINUATION_FIELDS)."""
import copy
import hashlib
import importlib.metadata
import weakref
from inspect import getfile
from pathlib import Path

import mujoco as mj
import numpy as np

from ars.base.contracts.checkpoint import Field
from ars.base.sim.checkpoint.composer import ArrayProvider, array_rows, digest, saved_array


def field(name, value):
    value = np.ascontiguousarray(value)
    if value.dtype.kind not in 'biuf' or not np.isfinite(value).all():
        raise ValueError('invalid MuJoCo checkpoint value: ' + name)
    return Field(name, value.shape, value.dtype.str, value.tobytes())


# Newton model fields the scene may rewrite at run time (execution.model_writes) -> the MuJoCo geom field and column
# they land in. Those entries are saved by the provider that owns the write and left out of the fixed-model digests.
GEOM_WRITES = {'shape_material_mu': ('geom_friction', 0)}
# The same for the solver's own actuators (rows = its actuator indices, both columns): the simulated motors cut it.
ACTUATOR_WRITES = {'actuator_force_range': 'actuator_forcerange'}


def _model_bytes(mj_model, mutable=None):
    """mj_saveModel bytes without the compiler's sameframe shortcuts. Newton 1.9 (shape-property updates on CPU) and
    StaticPositions clear them after runtime edits, which MuJoCo documents as always safe: they carry no semantics.
    ``mutable`` {model field: [(column, bool [rows])]}: run-time written entries (left out)."""
    model = copy.copy(mj_model)
    for name, entries in (mutable or {}).items():
        values = getattr(model, name)
        for column, rows in entries:
            values[rows, column] = 0
    model.geom_sameframe[:] = mj.mjtSameFrame.mjSAMEFRAME_NONE
    model.site_sameframe[:] = mj.mjtSameFrame.mjSAMEFRAME_NONE
    saved = np.empty(mj.mj_sizeModel(model), dtype=np.uint8)
    mj.mj_saveModel(model, buffer=saved)
    return saved


# Reviewed SolverMuJoCo state layout for the native-contact profile, with and without MuJoCo-Warp sleeping.
# MuJoCo-Warp 4.1 sums qfrc_gravcomp per DOF without atomics (passive._gravity_force), so the 3.15 gravcomp
# replay adapter (mujoco_bvh enable_checkpoint_gravcomp) is gone with the adapter class.
# The solver classes effects stack on Newton's SolverMuJoCo carry their own audited pins (ars_checkpoint_pin,
# backends/mujoco/extension.py CheckpointPin); their audit history lives beside those pins.
SOURCE_PINS = {
    'newton': '7e5233c5f06460ddd26e29018ae0bff82c6a8a1cbca23ac6bf12e939491d5804',
}
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'mujoco', 'mujoco_warp', 'newton.solvers', 'ars.world.physics.backends.mujoco.bvh',
                    'ars.world.physics.backends.mujoco.cuda_codec', 'ars.world.physics.backends.mujoco.extension',
                    'ars.world.physics.core.execution.model_writes'})


def _mujoco_sources(solver):
    """{owner: sha256} of Newton's SolverMuJoCo, then of every pinned class stacked on it in pin rank order
    (backends/mujoco/extension.py, ars_checkpoint_pin); raises for an unpinned or unadapted class or a changed source.
    State a stacked class adds must be part of mjSTATE_INTEGRATION (audited with its pin)."""
    from newton.solvers import SolverMuJoCo
    from ars.world.physics.backends.mujoco.extension import ROOT, checkpoint_owners
    owners = [(ROOT, SOURCE_PINS[ROOT], SolverMuJoCo, 'SOURCE_PINS in ars/world/physics/backends/mujoco/checkpoint.py')]
    owners += [(pin.name, pin.sha256, cls, f'the ars_checkpoint_pin of {cls.__module__}')
               for pin, cls in checkpoint_owners(type(solver), SolverMuJoCo)]
    digests = {}
    for name, pinned, owner, where in owners:
        path = Path(getfile(owner))
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if digests[name] != pinned:
            raise RuntimeError(
                f'MuJoCo checkpoint source mismatch: {name}: {path} (newton {importlib.metadata.version("newton")}) '
                f'sha256 {digests[name]}, pinned {pinned}; audit the change for new solver state, then update {where}')
    return digests


MUJOCO_FIELDS = frozenset('_actuator_dampratio _applied_module_options_revision _canonical_body_ipos _canonical_body_iquat _canonical_bvh_aabb _collision_frequency _collision_frequency_type _compact_stale_contacts _compiled_mesh_shape_indices _compiled_mesh_shape_scales _contact_count _contact_tid_to_cid _dampratio_actuator_ids _dampratio_actuators _dampratio_inv_mass_moment _dampratio_invweight_actuators _dampratio_invweight_dofs _dampratio_invweight_ids _dampratio_invweight_tendons _dampratio_moment _deterministic _empty_mesh_recovery _flex_particles _has_site_dependent_constants _initial_body_awake _initial_body_awake_ind _initial_dof_awake_ind _initial_model_sync _initial_nbody_awake _initial_ntree_awake _initial_nv_awake _initial_tree_asleep _initial_tree_awake _jnt_mocap _joint_limit_kd_snapshot _joint_limit_ke_snapshot _joint_limit_solref_snapshot _kinematic_mocap_root_bodies _kinematic_roots_dynamic _kinematic_switchable_roots _kinematic_unsupported_bodies _kinematic_weld_body _kinematic_weld_capacity _kinematic_weld_disabled_by _kinematic_weld_eq _kinematic_weld_eq_np _kinematic_weld_jnt _last_contact_generation _last_contacts_id _last_nacon_count _last_rigid_contact_max _mj_const_data _mjc_site_to_newton_shape _mjw_qfrc_frictionloss _mocap_root_moved _module_options _notify_body_flags _notify_joint_armature _notify_joint_rest_q _notify_qpos_saved _notify_ref_body_q _notify_ref_body_qd _notify_ref_q _notify_ref_qd _option_world _particle_pinned_body _particle_q0 _particle_qpos_adr _particle_qvel_adr _physical_dof_M0 _pipeline_contacts _raw_solreflimit_validated _root_bodies _shape_hfield_offset _sleep_awake_value _sleep_qpos _sleep_qpos_treeid _sleep_tree_changed _solreflimit_mode_snapshot _step _strict_capacity _total_unmapped_joint_coords _update_data_interval _use_mujoco_contacts _use_speculative_contacts _wrap_geoms _zero_contact_count body_free_qd_start collision_pipeline connect_constraint_X_rel enable_sleeping has_connect_constraints has_jnt_connect_constraints jnt_connect_hinge_side mj_data mj_model mj_q_start mj_qd_start mjc_actuator_ctrl_source mjc_actuator_to_newton_actuator_idx mjc_actuator_to_newton_ball_jnt mjc_actuator_to_newton_idx mjc_actuator_to_newton_target_q_idx mjc_actuator_to_target_q_axis_idx mjc_body_to_newton mjc_dof_to_newton_dof mjc_eq_to_newton_eq mjc_eq_to_newton_jnt mjc_eq_to_newton_joint_mimic mjc_geom_to_newton_shape mjc_jnt_to_newton_dof mjc_jnt_to_newton_jnt mjc_mocap_to_newton_jnt mjc_pair_to_newton_pair mjc_tendon_to_newton_tendon mjw_data mjw_model model newton_dof_to_body newton_shape_to_mjc_geom nvmax use_mujoco_cpu'.split())


class MuJoCoCheckpoint(ArrayProvider):
    namespace = 'mujoco'
    version = 'ars.mujoco-checkpoint.v3'

    def __init__(self, execution, *, solver=None):
        self.e = execution
        self.s = s = execution.solver if solver is None else solver
        if s._update_data_interval != 1 or (s.enable_sleeping and s.use_mujoco_cpu):
            raise ValueError('unadapted MuJoCo checkpoint configuration')
        # Sleeping (MuJoCo-Warp only): the sleep state is saved with the step carry (cuda_codec.SLEEP_FIELDS).
        # Newton's _sleep_qpos / _sleep_tree_changed are scratch it rewrites from the Newton state before each use.
        self.sleeping = bool(s.enable_sleeping)
        if int(mj.mjtState.mjSTATE_INTEGRATION) != 32767:
            raise RuntimeError('MuJoCo integration state contract changed')
        versions = {'mujoco': importlib.metadata.version('mujoco')}
        if versions['mujoco'] != '4.1.0':
            raise RuntimeError('MuJoCo checkpoint dependency mismatch')
        solver_sources = _mujoco_sources(s)
        if s.mj_model.nplugin or s.mj_model.nsensor or s.mj_model.nuserdata:
            raise ValueError('MuJoCo plugin/sensor/userdata state owner is not adapted')
        self.derived_valid = True
        self.warp = None
        self.mutable = self._mutable()
        roots = {'mujoco':Path(mj.__file__).parent}
        if not s.use_mujoco_cpu:
            import mujoco_warp
            from ars.world.physics.backends.mujoco.cuda_codec import WarpIntegration
            if importlib.metadata.version('mujoco-warp') != '4.1.0':
                raise RuntimeError('MuJoCo Warp checkpoint dependency mismatch')
            versions['mujoco-warp'] = '4.1.0'
            roots['mujoco_warp'] = Path(mujoco_warp.__file__).parent
            self.warp = WarpIntegration(s, self.mutable)
        size = mj.mj_stateSize(s.mj_model, mj.mjtState.mjSTATE_INTEGRATION)
        self.integration = (tuple(self.warp.buffer.shape), '<f4') if self.warp else ((size,), '<f8')
        binaries = {}
        for label, root in roots.items():
            for path in sorted(root.rglob('*')):
                if path.is_file() and path.suffix in ('.py','.pyd','.dll'):
                    binaries[label + '/' + path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        self._own_graphs()
        self.fixed_bindings = self._fixed_bindings()
        self.semantic = self._semantic()
        self.fixed = dict(versions=versions, binaries=binaries, solver_sources=solver_sources, semantic=self.semantic)
        if self.warp:
            self.fixed['device_model'] = self.warp.model_digest

    def identity(self):
        return self.fixed

    def _own_graphs(self):
        e = self.e
        self.graph_generation = e.graph_generation
        # Weak references detect id reuse without extending closed Graph lifetimes.
        self.graph_references = tuple(weakref.ref(graph) for graph in
            (e._graph, *e._exchange_graphs.values()) if graph is not None)
        self.graph_owners = self._graph_owners()

    def _graph_owners(self):
        e = self.e
        graphs = e._exchange_graphs
        plan_graph = any(eff.exchange_graph for eff in e.effects)
        if e._exchange_graph_mode and not (e.graph_pending and not graphs):
            expected = {id(e.state_0), id(e.state_1)}
            if (not e.use_cuda_graph or not plan_graph or e._graph is not None
                    or set(graphs) != expected
                    or any(g is None for g in graphs.values())
                    or len({id(g) for g in graphs.values()}) != 2):
                raise ValueError('invalid exchange graph owners')
        elif graphs or (plan_graph and e.use_cuda_graph and e.model.device.is_cuda and not e.graph_pending):
            raise ValueError('exchange graph requires actual substep graph execution')
        return (e._exchange_graph_mode, id(e._graph), id(e._compact),
                tuple(sorted((k, id(g)) for k, g in graphs.items())))

    def _fixed_bindings(self):
        s=self.s
        sha=hashlib.sha256()
        for name,value in sorted(vars(s).items()):
            if name.startswith(('mjc_','mj_q','newton_','body_free_','connect_constraint','jnt_connect','jnt_eq_')) and hasattr(value,'numpy'):
                data=value.numpy();sha.update(name.encode());sha.update(data.tobytes())
        return sha.hexdigest()

    def _mutable(self):
        """{model field: [(column, bool [rows])]} of the execution's declared run-time model writes (GEOM_WRITES, ACTUATOR_WRITES)."""
        from ars.world.physics.core.execution.model_writes import declared_writes
        writes = declared_writes(self.e)
        if not writes:
            return {}
        geom_shape = self.s.mjc_geom_to_newton_shape.numpy()[0]
        out = {}
        for name, rows in writes.items():
            if name in ('particle_mass', 'particle_inv_mass', 'tet_materials'):
                continue  # Newton deformable fields have no mirror in the rigid model.
            if name in ACTUATOR_WRITES:
                written = np.isin(np.arange(self.s.mj_model.nu), rows)
                out[ACTUATOR_WRITES[name]] = [(column, written) for column in (0, 1)]
                continue
            if name not in GEOM_WRITES:
                raise ValueError('unadapted run-time model write for MuJoCo: ' + name)
            target, column = GEOM_WRITES[name]
            out.setdefault(target, []).append((column, np.isin(geom_shape, rows)))
        return out

    def model_sha256(self):
        return hashlib.sha256(_model_bytes(self.s.mj_model, self.mutable).tobytes()).hexdigest()

    def _semantic(self):
        s = self.s
        # The IntEnum is deliberately not filtered by type(value) is int.
        launch = dict(deterministic=int(s._deterministic))
        if set(vars(s)) != MUJOCO_FIELDS:
            raise ValueError('unadapted MuJoCo owner fields: '+','.join(sorted(set(vars(s)) ^ MUJOCO_FIELDS)))
        if s.use_mujoco_cpu != (self.warp is None) or s._update_data_interval!=1 or s.enable_sleeping != self.sleeping or not s._use_mujoco_contacts or s._initial_model_sync:
            raise ValueError('MuJoCo execution mode changed or synchronization incomplete')
        if self._fixed_bindings()!=self.fixed_bindings:
            raise ValueError('MuJoCo solver binding content changed')
        if s.mj_model.nplugin or s.mj_model.nsensor or s.mj_model.nuserdata:
            raise ValueError('MuJoCo plugin/sensor/userdata state owner is not adapted')
        return digest(dict(model=self.model_sha256(), launch=launch))

    def check_live(self):
        if self.e.graph_generation != self.graph_generation:
            self._own_graphs()  # the execution itself dropped or captured its graphs since (invalidate_graph)
        if any(ref() is None for ref in self.graph_references) or self._graph_owners() != self.graph_owners:
            raise ValueError('MuJoCo graph owner replaced; rebuild required')
        if self.warp:self.warp.check_live()
        if self._semantic() != self.semantic:
            raise ValueError('fixed MuJoCo semantics changed')

    def _saved(self):
        from ars.world.physics.backends.mujoco.cuda_codec import CONTINUATION_FIELDS, SLEEP_FIELDS
        return CONTINUATION_FIELDS + (SLEEP_FIELDS if self.sleeping else ())

    def arrays(self):
        if not self.warp:
            return []
        return [('mujoco.warp.'+name,getattr(self.s.mjw_data,name)) for name in self._saved()]

    def _integration(self):
        if self.warp:
            return self.warp.capture()
        integration = np.empty(mj.mj_stateSize(self.s.mj_model,mj.mjtState.mjSTATE_INTEGRATION))
        mj.mj_getState(self.s.mj_model,self.s.mj_data,integration,mj.mjtState.mjSTATE_INTEGRATION)
        return integration

    def capture(self):
        return super().capture() + (field('mujoco.integration',self._integration()),
                                    field('mujoco.step',np.array([self.s._step],np.int64)))

    def validate(self, fields, step):
        names = set(self.check_arrays(fields))
        expected = names | {'mujoco.integration', 'mujoco.step'}
        if set(fields) != expected:
            raise ValueError('MuJoCo checkpoint field ledger mismatch: ' + ','.join(sorted(set(fields) ^ expected)))
        for name, (shape, dtype) in (('mujoco.integration', self.integration), ('mujoco.step', ((1,), '<i8'))):
            f = fields[name]
            if f.shape != tuple(shape) or f.dtype != dtype or len(f.data) != int(np.prod(shape))*np.dtype(dtype).itemsize:
                raise ValueError('MuJoCo checkpoint layout mismatch: ' + name)
            if not np.isfinite(saved_array(f)).all():
                raise ValueError('nonfinite MuJoCo checkpoint value')
        if saved_array(fields['mujoco.step'])[0] < 0:
            raise ValueError('invalid MuJoCo checkpoint phase')

    def restore(self, fields, step):
        self.assign_arrays(fields)
        if self.warp:
            self.warp.restore(saved_array(fields['mujoco.integration']))
        else:
            mj.mj_setState(self.s.mj_model,self.s.mj_data,saved_array(fields['mujoco.integration']),mj.mjtState.mjSTATE_INTEGRATION)
        self.derived_valid = False
        self.s._step = int(saved_array(fields['mujoco.step'])[0])

    def ledger(self):
        from ars.world.physics.backends.mujoco.cuda_codec import SLEEP_FIELDS
        rows = array_rows('mujoco', self.arrays())
        for row in rows:
            if row['field'].removeprefix('mujoco.warp.') in SLEEP_FIELDS:
                row.update(semantics='MuJoCo-Warp sleep state: per-tree sleep counter and the awake sets the next step reads',
                    units='counts and indices', validation='sleeping tabletop: exact continuation across sleep and wake')
                continue
            row.update(semantics='previous velocity-stage input consumed by make_constraint before com_vel',
                units='spatial velocity / motion-subspace time derivative in MuJoCo native units',
                validation='xArm7 independent baseline, full-data minimization and single-field omission failures')
        rows.append(dict(owner='mujoco', field='mujoco.integration', semantics='official mjSTATE_INTEGRATION vector',
                         shape=list(self.integration[0]), dtype=self.integration[1], phase='post-control', strategy='SAVE'))
        rows.append(dict(owner='mujoco', field='mujoco.step', semantics='solver step counter',
                         shape=[1], dtype='<i8', phase='post-control', strategy='SAVE'))
        if self.warp:
            rows.extend(self.warp.ledger(self._saved()))
        return rows
