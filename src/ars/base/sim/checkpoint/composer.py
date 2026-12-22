"""Whole-scene fixed-model state at Execution's completed control boundary (checkpoint format v3).

The composer owns no state of its own: the registry (world.scene.checkpoints.CheckpointProviders.providers_for)
gives the providers in restore order (the runtime clocks included), each saving the fields under its namespace
(base.contracts.checkpoint CheckpointProvider). The composer adds the evaluation context, builds the narrow identity
and keeps the restore safety sequence: validate, protection capture, per-provider restore, recapture compare, rollback.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from dataclasses import replace
from copy import deepcopy

import newton
import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import effect
from ars.base.contracts.checkpoint import (CheckpointLayoutError, Field, ProviderEntry, SceneCheckpoint,
                                           MAX_CHECKPOINT_BYTES, MAX_METADATA_BYTES)
from ars.base.sim.readback import host_readbacks

IDENTITY_SCHEMA = 'ars.scene-checkpoint-identity.v3'


def _host(value):
    return value if isinstance(value, np.ndarray) else value.numpy()


def array_field(name, value):
    array = _host(value)
    if array.dtype.kind not in 'biuf' or not np.isfinite(array).all():
        raise ValueError('non-numeric or non-finite checkpoint field: ' + name)
    return Field(name, tuple(array.shape), array.dtype.str, array.tobytes())


field = _field = array_field  # Public L1 name and the name used by in-flight branches.


def saved_array(field):
    return np.frombuffer(field.data, dtype=field.dtype).reshape(field.shape)


def json_field(name, value, *, limit=MAX_METADATA_BYTES):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > limit:
        raise ValueError('checkpoint JSON field byte budget exceeded: ' + name)
    return Field(name, (len(encoded),), '|u1', encoded)


def read_json(fields, name, *, limit=MAX_METADATA_BYTES):
    field = fields.get(name)
    if field is None or field.dtype != '|u1' or field.shape != (len(field.data),) or len(field.data) > limit:
        raise ValueError('invalid checkpoint JSON field: ' + name)
    value = json.loads(field.data)
    json.dumps(value, allow_nan=False)
    return value


def _layout(value):
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str
    scalar = getattr(value.dtype, '_wp_scalar_type_', value.dtype)
    return tuple(value.shape) + tuple(getattr(value.dtype, '_shape_', ())), np.dtype(scalar.__name__).str


def array_rows(owner, pairs, semantics='owned continuation state'):
    return [dict(owner=owner, field=name, semantics=semantics, shape=list(_layout(value)[0]), dtype=_layout(value)[1],
                 phase='post-control', strategy='SAVE') for name, value in pairs]


class ArrayProvider:
    """A provider whose fields are live arrays (Warp or NumPy) saved and assigned by name. Subclasses give
    namespace, version and arrays(); capture/validate/restore of extra fields extend these."""
    json_fields = frozenset()

    def arrays(self):
        return []

    def identity(self):
        return {}

    def check_live(self):
        pass

    def capture(self):
        return tuple(array_field(name, value) for name, value in self.arrays())

    def check_arrays(self, fields):
        """Layout and finiteness of every live array's saved field; returns the names checked."""
        names = []
        for name, value in self.arrays():
            saved = fields.get(name)
            shape, dtype = _layout(value)
            if saved is None:
                raise ValueError('checkpoint field missing: ' + name)
            if saved.shape != tuple(shape) or saved.dtype != dtype or len(saved.data) != int(np.prod(shape)) * np.dtype(dtype).itemsize:
                raise ValueError('checkpoint field layout mismatch: ' + name)
            if not np.isfinite(saved_array(saved)).all():
                raise ValueError('non-finite checkpoint field: ' + name)
            names.append(name)
        return names

    def validate(self, fields, step):
        extra = set(fields) - set(self.check_arrays(fields))
        if extra:
            raise ValueError('unexpected checkpoint fields: ' + ','.join(sorted(extra)))

    def assign_arrays(self, fields):
        for name, value in self.arrays():
            data = saved_array(fields[name])
            if isinstance(value, np.ndarray):
                np.copyto(value, data)
            else:
                value.assign(data)

    def restore(self, fields, step):
        self.assign_arrays(fields)

    def ledger(self):
        return array_rows(self.namespace, self.arrays())


def _model_digest(model, *, native_contacts=False, host_particles=False, boundary_particles=False, texture_sdf=None, portable_bvh=False,
                  surface_fluids=False, mutable=None, emitter_spans=()):
    """sha256 of the fixed model content; ``mutable`` {top-level model field: rows} are run-time writes a checkpoint
    provider saves (left out); ``emitter_spans`` are reservoir particle spans whose ACTIVE flag the particle provider
    carries (left out)."""
    digest = hashlib.sha256()
    def leaves(obj, prefix=''):
        for name, value in sorted(vars(obj).items()):
            if not prefix and name == '_texture_sdf_data' and texture_sdf is not None:
                yield prefix, name, None
                continue
            # Newton 1.8+ derives this leaf mask from bvh_shape_enabled and the shape flags at each BVH build/refit;
            # its allocation tail past bvh_shape_count_enabled is uninitialised, so it is no model content.
            if not prefix and name == '_bvh_shape_active_leaves':
                continue
            # Keep the original exclusions for buffers with no consumer here.
            if not prefix and ((native_contacts and name == 'bvh_shape_enabled') or
                               (host_particles and name == 'particle_colors') or
                               (boundary_particles and name in ('particle_mass','particle_inv_mass')) or
                               (surface_fluids and name == 'particle_flags')):
                continue
            if isinstance(value, newton.Model.AttributeNamespace):
                yield from leaves(value, prefix + name + '.')
            else:
                yield prefix, name, value
    entries = list(leaves(model))
    readbacks = iter(host_readbacks(value for _, _, value in entries if isinstance(value, wp.array)))
    for prefix, name, value in entries:
        key = prefix + name
        if not prefix and name == '_texture_sdf_data' and texture_sdf is not None:
            digest.update(key.encode());digest.update(texture_sdf.fixed.encode())
            continue
        if isinstance(value, wp.array):
            array = next(readbacks)
            if not prefix and mutable and name in mutable:
                array = array.copy()
                array[list(mutable[name])] = 0
            if name == 'particle_flags' and emitter_spans:
                # The particle provider carries only the reservoir slots as mutable flags.
                array = array.copy()
                for start, end in emitter_spans:
                    array[start:end] &= ~int(newton.ParticleFlags.ACTIVE)
            if name == 'bvh_shape_enabled':
                # Model.init_shape_bvh writes only the enabled prefix of this allocation.
                count=model.bvh_shape_count_enabled
                if not 0 <= count <= len(array):
                    raise ValueError('invalid initialized BVH shape count')
                array=array[:count]
                if np.any(array >= model.shape_count) or len(np.unique(array)) != count:
                    raise ValueError('invalid initialized BVH shape mapping')
                if portable_bvh:
                    # CUDA atomic compaction can enumerate the same shapes in a
                    # different order. Each fresh BVH consumes its own mapping;
                    # live ordering is still protected by the local digest.
                    array = np.sort(array)
            if name == 'shape_source_ptr':
                # Resolve the same handles before bounded, fresh geometry reads.
                geometries = []
                for index, pointer in enumerate(array):
                    if not pointer:
                        continue
                    source = model.shape_source[index]
                    if source is None or not hasattr(source, 'vertices') or source.sdf is not None:
                        raise ValueError('unadapted geometry content: shape.' + str(index))
                    meshes = getattr(model, '_mesh_keep_alive', ())
                    mesh = next((m for m in meshes if int(m.id) == int(pointer)), None)
                    if mesh is None:
                        raise ValueError('shape handle does not resolve to declared mesh content')
                    geometries.append((index, source, mesh))
                geometry_reads = iter(host_readbacks(value for _, _, mesh in geometries
                                                     for value in (mesh.points, mesh.indices)))
                for index, source, mesh in geometries:
                    vertices=np.asarray(source.vertices,dtype=np.float32)
                    indices=np.asarray(source.indices,dtype=np.int32)
                    points,triangles=next(geometry_reads),next(geometry_reads)
                    if not np.array_equal(vertices[indices],points[triangles]):
                        raise ValueError('mesh source differs from realized triangle content')
                    for label,content in (('vertices',vertices),('indices',indices),('collision_vertices',points),('collision_indices',triangles)):
                        digest.update(json.dumps([index,label,content.shape,content.dtype.str]).encode())
                        digest.update(content.tobytes())
                array = (array != 0).astype(np.uint8)
            digest.update(key.encode());digest.update(str(array.shape).encode())
            digest.update(array.dtype.str.encode());digest.update(array.tobytes())
        elif type(value) in (bool, int, float, str):
            digest.update(json.dumps([key, value], allow_nan=False).encode())
    return digest.hexdigest()



def _rebase_generation(goals, generation):
    """Restored TCP/joint intents belong to the restored branch: their profiles and IK warm starts continue
    under the new generation instead of failing as stale input."""
    for group in goals.values():
        for goal in (group, group.get('joint_motion'), *group.get('frames', {}).values()):
            if isinstance(goal, dict) and 'generation' in goal:
                goal['generation'] = generation


def source_identity(extra=()):
    """Whole-tree sha of ars and newton plus dependency versions: informational only in format v3 (the narrow
    identity is config, model, assets, dependencies and provider guards)."""
    import ars
    roots = {'ars':Path(ars.__file__).resolve().parent, 'newton':Path(newton.__file__).resolve().parent}
    result = {}
    for label, root in roots.items():
        digest = hashlib.sha256()
        for path in sorted(root.rglob('*.py')):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
        result[label] = digest.hexdigest()
    result['versions'] = _dependencies(extra)
    return result


def _dependencies(extra=()):
    return {name:importlib.metadata.version(name) for name in ('newton','warp-lang','numpy',*extra)}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    """sha256 of the canonical JSON of a provider's fixed identity."""
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


class SceneCheckpoints:
    def __init__(self, execution):
        self.execution = execution
        self.context = execution._checkpoint_context
        # Physics/robot owners come from the scene layer (world.scene.checkpoints, docs/architecture/layers.md).
        self.registry = getattr(execution, '_checkpoint_providers', None)
        if self.registry is None:
            raise ValueError('checkpoint providers required; compile_scene injects them')
        providers = list(self.registry.providers_for(execution))
        named = {p.namespace: p for p in providers}
        for name in ('native', 'vbd', 'particles', 'constraints', 'mujoco', 'superdex', 'one_way', 'fba'):
            setattr(self, name, named.get(name))
        self.worlds = named.get('world')
        if self.context:
            providers.append(self.context)
        namespaces = [p.namespace for p in providers]
        if len(set(namespaces)) != len(namespaces):
            raise ValueError('duplicate checkpoint provider namespace: ' + ','.join(namespaces))
        self.providers = tuple(providers)
        # Model rows rewritten at run time (world execution.model_writes) are state of the provider that declares them
        # (model_writes()); every declared write needs exactly such an owner.
        writes = {}
        for p in providers:
            for name, rows in (p.model_writes() if hasattr(p, 'model_writes') else {}).items():
                writes[name] = tuple(sorted({*writes.get(name, ()), *map(int, rows)}))
        live = dict(getattr(execution, '_model_writes', {}))
        if writes != live:
            raise ValueError(f'run-time model writes {live} differ from the rows checkpoint providers own {writes}')
        self.entries = tuple(ProviderEntry(p.namespace, p.version, hashlib.sha256(_canonical(p.identity()).encode()).hexdigest(),
                                           tuple(sorted(p.json_fields))) for p in providers)
        self.assets = None
        if execution.model_bindings:
            self.assets = self.registry.asset_identity(execution)
        digest = dict(native_contacts=execution.config.solver == 'mujoco' and self.one_way is None,
                      host_particles=effect(execution, 'host') is not None, boundary_particles=self.constraints is not None,
                      surface_fluids=(effect(execution, 'surface_fluid') is not None or effect(execution, 'particle_lifecycle') is not None),
                      emitter_spans=getattr(named.get('particle_solver'), 'emitter_spans', ()),
                      texture_sdf=self.one_way.texture_sdf if self.one_way else None, mutable=writes)
        self._digest_options = digest
        self._local_model_digest = _model_digest(execution.model, **digest)
        self.model_digest = _model_digest(execution.model, **digest, portable_bvh=True)
        self._extra_dependencies = (('mink','qpsolvers','daqp') if any((getattr(r,'ik',None) or {}).get('backend')=='mink'
                                    for r in execution.config.model_robots) else ())
        from dataclasses import replace
        definition = replace(execution.config, initial_checkpoint=None) if execution.config.initial_checkpoint else execution.config
        uipc_mesh = definition.cloth_uipc and any(getattr(c, 'surface', None) for c in definition.cloth_uipc.cloths)
        portable = (self.assets or definition.objects or uipc_mesh or any(c.surface for c in definition.cloths)
                    or any(s.volume for s in definition.softs))
        self.identity = _canonical(dict(schema=IDENTITY_SCHEMA, config=definition.sha256,
            portable_config=self.registry.portable_config(definition) if portable else None,
            model=self.model_digest, device='cuda' if str(execution.model.device).startswith('cuda') else 'cpu',
            graph=execution.captured, assets=self.assets, phase='post-control',
            dependencies=_dependencies(self._extra_dependencies),
            providers={e.namespace: dict(version=e.version, guard_sha256=e.guard_sha256) for e in self.entries}))
        self._addresses = self._address_signature()
        self._execution_fields = frozenset('''_checkpoint_mode _checkpoint_permit _checkpoint_operation _health _health_contacts _cloth_health _sleep_steps
            _checkpoints _initial_checkpoint _checkpoint_context _model_writes _tcp_goals model solver collision config _config_sha256 caps _owner robots
            state_0 state_1 _initial speed_bound bindings model_bindings render_materials render_srgb render_skins particle_spans _deformable_topology rod_spans
            base_drives _wheel_drives _legged _odometry _body_twists _parked _odom_steps
            _rigid_draggers _rigid_body_indices _rigid_effective_mass control contacts step_count generation
            motion_monitor step_progress _gripper_caps _skipped_substeps _last_substep
            steps_eager steps_replayed capture_error _graph _compact _exchange_graphs _substep_graphs _exchange_graph_mode _exchange_plan _recapture graph_generation
            use_cuda_graph _closed _fault _unchecked _static_positions _checkpoint_providers _body_drag cut_wrenches
            effects solve_options _before_control_hooks _before_forces_hooks _before_substep_hooks _before_solve_hooks _after_substep_hooks
            _exchange_hooks _after_control_hooks _check_hooks _reset_hooks _invalidate_graph_hooks _close_hooks
            _iterations_warned _overflow_kept'''.split())  # _overflow_kept: per-substep scratch, rewritten before each solve
        # Effects (instance fields only when a scene has them) are covered by their own providers (Effect.checkpoint);
        # the compiler refuses an effect without one when checkpoints are on.
        # WorldExecution's batched reset/control constants are built once with the layout and never change; its per-world
        # health signals (peaks, fault bits, contact history) are observations, not simulation state, and are not captured.
        if self.worlds:self._execution_fields |= {'layout','_world_steps','_world_generations','_clock_steps','_unfolded','_reset_count','_reset_at','_folded_count','actuators','_initial_control','_all_rows','_ctrl_lower','_ctrl_upper','_policy_driven',
            '_mjw','_gravcomp_map','_free','_robot','_contacted','_contacted_zero','_limit_lower','_limit_upper','_peak','_now','_fault_bits','_zero_int','_ngeom','_geom_body',
            '_reset_rows','_reset_mask','_health_peak','_health_now','_health_faults','_health_overflow','_iteration_cap'}
        self._bindings = deepcopy((execution.bindings, execution.model_bindings))
        self._info = None
        self._owners = (execution.model, execution.solver, execution.collision, execution.effects, execution.render_skins)
        self._configuration = execution.config.sha256
        self._solver_type = type(execution.solver)
        self._solver_fields = (frozenset('''model _module_options _applied_module_options_revision
            collision_pipeline _pipeline_contacts _collision_frequency _collision_frequency_type
            _restitution_module_options iterations soft_body_relaxation soft_contact_relaxation
            joint_linear_relaxation joint_angular_relaxation joint_linear_compliance joint_angular_compliance
            rigid_contact_relaxation rigid_contact_restitution_iterations _restitution_manifold_inner_iterations
            rigid_contact_con_weighting angular_damping enable_restitution _rigid_restitution_enabled
            body_inv_mass_effective body_inv_inertia_effective _particle_delta_counter _body_delta_counter
            _has_joint_mimics _particle_inv_mass_eff _gather_contact_deltas _empty_mesh_recovery _has_dynamic_tendon_guides'''.split())
            # tendon state stays empty: NativeCheckpoint refuses models with tendons
            | frozenset(n for n in vars(execution.solver) if n.startswith(('tendon_', '_tendon_')))
            if execution.config.solver == 'xpbd' else None)
        self._solver_parameters = self._parameters()
        self.ledger = self._ledger()
        self._ledger_digest = self._ledger_identity(self.ledger)
        self._check_live()
        from ars.base.contracts.checkpoint import assess_configuration
        preflight = assess_configuration(execution.config, device=execution.model.device,
            use_cuda_graph=execution.use_cuda_graph, num_worlds=self.worlds.layout.count if self.worlds else None)
        verified = {'mujoco_warp.integration_velocity_history.v1'} if self.mujoco and self.mujoco.warp else set()
        if self.worlds:verified.add('xpbd.whole_world_clocks.v1')
        for p in self.providers:  # a provider that closes its component's ledger names the guard it verifies
            verified.update(getattr(p, 'admission_guards', ()))
        if self.fba:verified.add('fba.complete_control_boundary.v1')
        if self.superdex:
            verified.add('host.native_tet_control_boundary.v1')
            verified.add('host.contact_exchange_control_boundary.v1')
            if self.superdex.permanent_boundaries:
                self.superdex.permanent_boundaries.check_live()
                verified.add('host.permanent_tet_boundaries.v1')
        if self.particles:
            verified.add('vbd.external_rigid_particles.v1' if self.one_way else 'vbd.particles_stateless.v1')
            if self.one_way:verified.add('one_way.control_boundary.v1')
            if self.particles.self_contact is not None:
                verified.add('vbd.self_contact_rebuilt.v1')
        if (execution.checkpoints_enabled and preflight['issues']) or set(preflight['required_guards']) - verified:
            raise ValueError('checkpoint built component admission guards not satisfied')
        self.admission_guards = tuple(sorted(verified))

    def arrays(self):
        """Every provider's live arrays, in registration order."""
        return [pair for p in self.providers if hasattr(p, 'arrays') for pair in p.arrays()]

    def info(self):
        """Not part of the identity: the exact device and the whole-tree source sha (computed once)."""
        if self._info is None:
            self._info = dict(device=str(self.execution.model.device), sources=source_identity(self._extra_dependencies))
        return self._info

    def _parameters(self):
        if self._solver_fields is None:
            return None
        dynamic = {'_particle_delta_counter', '_body_delta_counter', '_applied_module_options_revision'}
        return {name:value for name,value in vars(self.execution.solver).items()
                if type(value) in (int, float, bool, str) and name not in dynamic}

    @staticmethod
    def _ledger_identity(ledger):
        return hashlib.sha256(json.dumps(ledger, sort_keys=True).encode()).hexdigest()

    def _ledger(self):
        rows = []
        for p in self.providers:
            if hasattr(p, 'ledger'):
                rows.extend(p.ledger())
        if self.context:rows.append(dict(owner='evaluation',field='evaluation.context',semantics='episode, terminal flags and goal latch/timer state',shape=['bounded-variable'],dtype='|u1',phase='post-control',strategy='SAVE'))
        for i, state in enumerate((self.execution.state_0, self.execution.state_1)):
            rows.extend(dict(owner='native', field=f'native.state.{i}.{name}', semantics='not allocated',
                             shape=None, dtype=None, phase='post-control', strategy='N/A')
                        for name, value in vars(state).items() if value is None)
        if self.execution.config.solver == 'mujoco':
            rows.append(dict(owner='model',field='bvh_shape_enabled',semantics='unused: native MuJoCo contact owner',
                shape=None,dtype=None,phase='post-control',strategy='N/A'))
        if effect(self.execution, 'host') is not None:
            rows.append(dict(owner='model',field='particle_colors',semantics='unused: inactive Newton particles published by Host',
                shape=None,dtype=None,phase='post-control',strategy='N/A'))
        rows.append(dict(owner='robots', field='ik_scratch', semantics='seeded from restored joint state; LM reset each solve; cache discarded on restore',
                         shape=None, dtype=None, phase='before-action', strategy='REBUILD' if self.assets else 'N/A',
                         dependencies=['model','native.state.0.joint_q'], validation='independent cold-IK action B comparison'))
        rows.append(dict(owner='execution', field='step_count', semantics='completed control steps (the checkpoint step)',
                         shape=[], dtype='int', phase='post-control', strategy='SAVE'))
        if self.execution.config.solver == 'xpbd':
            rows.append(dict(owner='collision', field='contacts', strategy='REBUILD', phase='before-substep',
                shape=None, dtype=None, semantics='collision.collide(state) before solver.step; immediate impulse queries excluded',
                dependencies=['model', 'native.state.0.body_q'], validation='independent uninterrupted continuation comparison'))
            rows.append(dict(owner='solver', field='delta_counters', strategy='REBUILD', phase='before-substep',
                shape=[2], dtype='int', semantics='XPBD step resets both counters to zero before iteration',
                dependencies=['solver.step'], validation='fingerprinted XPBD step and independent continuation'))
        return rows

    def capabilities(self):
        from copy import deepcopy
        from ars.base.contracts.checkpoint import assess_configuration
        e = self.execution
        result = assess_configuration(e.config, device=e.model.device,
            use_cuda_graph=e.use_cuda_graph, num_worlds=self.worlds.layout.count if self.worlds else None)
        if self.worlds:result['limits']['worlds'] = self.worlds.layout.count
        try:
            self._check_live(verify_assets=True)
            snapshot = self.capture()
        except (ValueError, RuntimeError) as exc:
            result['issues'].append(dict(code='BLOCKED_LIVE_LEDGER', owner='execution', field='ledger', reason=str(exc)))
        else:
            result.update(complete=True, state='CAPTURE_RESTORE_SUPPORTED', checkpoint_bytes=snapshot.nbytes)
        mesh_assets = any(c.surface is not None for c in e.config.cloths) or any(
            s.volume is not None for s in e.config.softs)
        external_assets = bool(self.assets) or mesh_assets
        asset_policy = ('EXPLICIT_EXTERNAL_VERIFIED_ROOTS' if self.assets else
            'DECLARED_MESH_SHA_VERIFIED_AT_BUILD' if mesh_assets else 'PROCEDURAL')
        result.update(phase='built_owner', ledger=deepcopy(self.ledger), ledger_digest=self._ledger_digest,
            identity=json.loads(self.identity), info=self.info(), generation=e.generation,
            providers=[dict(namespace=p.namespace, version=p.version, guard_sha256=p.guard_sha256) for p in self.entries],
            continuation='UNQUALIFIED' if not result['issues'] else 'BLOCKED',
            admission=dict(required=result['required_guards'], verified=list(self.admission_guards)),
            performance=dict(status='NOT_QUALIFIED', budgets='existing HC budgets unchanged'),
            deployment=dict(status='SOURCE_CANDIDATE', default_installation='NOT_VERIFIED', server_frontend='NOT_VERIFIED'),
            asset_policy=asset_policy,
            export=dict(coverage='BLOCKED_ASSET_CLOSURE' if external_assets else 'PARTIAL_CHECKPOINTS_ONLY',
                        continuous_frames=False, replay_3d=False),
            scopes={name:result['complete'] and not result['issues'] for name in ('same_instance', 'cold_instance', 'file', 'new_process')})
        result['mode']['actual_graph'] = e.captured
        result['mode']['replay_count'] = e.steps_replayed
        result['scope_qualification'] = {name:dict(status='UNQUALIFIED', evidence=[])
            for name in ('same_instance', 'cold_instance', 'file', 'new_process')}
        if self.mujoco:
            result['derived_queries'] = dict(owner='mujoco_warp' if self.mujoco.warp else 'mujoco',
                valid=self.mujoco.derived_valid, after_restore='INVALID_UNTIL_COMPLETED_CONTROL_STEP',
                published_state='SAVED_NEWTON_STATE', cpu_mirror='NOT_LIVE' if self.mujoco.warp else 'LIVE')
        if (host := effect(e, 'host')) is not None:
            result['native_host_queries'] = dict(valid=getattr(host,'_checkpoint_queries_valid',True),
                after_restore='INVALID_UNTIL_COMPLETED_CONTROL_STEP', publication='SAVED_MEASUREMENT',
                native_serialization='OPAQUE_VERSION_PINNED')
        if self.particles:
            result['derived_queries'] = dict(owner='one_way' if self.one_way else 'vbd', valid=self.particles.derived_valid,
                after_restore='INVALID_UNTIL_COMPLETED_CONTROL_STEP', published_state='SAVED_NEWTON_STATE')
        if result['issues']:
            result.update(complete=False, state='BLOCKED')
        if self.fba:
            result['derived_queries']=dict(owner='fba',valid=self.fba.derived_valid,
                after_restore='INVALID_UNTIL_COMPLETED_CONTROL_STEP',published_state='SAVED_NEWTON_STATE')
        return result

    def completed_step(self):
        """A completed control step made derived solver queries valid again."""
        for owner in (self.fba, self.mujoco, self.particles):
            if owner is not None:
                owner.derived_valid = True

    def _address_signature(self):
        rows = [(name, id(value), value.ptr if isinstance(value, wp.array) else value.ctypes.data)
                for name, value in self.arrays()]
        # A guarded stop after an odd substep leaves the two Newton state buffers swapped; either order
        # is the same owner (fields are saved and restored by role: state.0 is the current state).
        states = frozenset((name.split('.', 3)[3], ident, pointer) for name, ident, pointer in rows if name.startswith('native.state.'))
        return tuple(row for row in rows if not row[0].startswith('native.state.')), states

    def _check_live(self, *, verify_assets=False):
        e = self.execution
        if e._checkpoint_context is not self.context:
            raise ValueError('checkpoint context owner replaced')
        if any(a is not b for a,b in zip(self._owners,(e.model,e.solver,e.collision,e.effects,e.render_skins))):
            raise ValueError('checkpoint component owner replaced; rebuild required')
        if (e.bindings,e.model_bindings) != self._bindings:
            raise ValueError('checkpoint binding layout changed; rebuild required')
        unknown = vars(e).keys() - self._execution_fields
        if unknown:
            raise ValueError('unadapted checkpoint owner field: execution.' + ','.join(sorted(unknown)))
        if e.config.sha256 != self._configuration or type(e.solver) is not self._solver_type:
            raise ValueError('checkpoint configuration or solver changed; rebuild required')
        if self._solver_fields is not None and frozenset(vars(e.solver)) != self._solver_fields:
            raise ValueError('unadapted checkpoint solver fields: ' + ','.join(sorted(set(vars(e.solver)) ^ self._solver_fields)))
        if self._parameters() != self._solver_parameters:
            raise ValueError('checkpoint solver parameters changed; rebuild required')
        if self._solver_fields is not None and (e.solver.collision_pipeline is not None or e.solver._pipeline_contacts is not None):
            raise ValueError('unadapted checkpoint internal solver collision owner')
        if bool(e.use_cuda_graph) != bool(e.captured) and not e.graph_pending:
            raise ValueError('checkpoint actual execution mode differs from requested mode')
        if ((effect(e, 'self_contact') is not None and (self.particles is None or self.particles.self_contact is None))
                or (effect(e, 'particle_constraints') is not None and self.constraints is None)):
            raise ValueError('unadapted checkpoint component owner')
        if self._ledger_identity(self._ledger()) != self._ledger_digest:
            raise ValueError('checkpoint live field ledger changed; rebuild required')
        if self.assets and verify_assets:
            if self.registry.asset_identity(e) != self.assets:
                raise ValueError('checkpoint asset/binding identity changed')
        for p in self.providers:
            p.check_live()
        if self._address_signature() != self._addresses:
            raise RuntimeError('checkpoint live buffers replaced; rebuild required')
        if _model_digest(e.model, **self._digest_options) != self._local_model_digest:
            raise ValueError('fixed checkpoint model was mutated')

    def capture(self):
        self._check_live()
        wp.synchronize_device(self.execution.model.device)
        fields = []
        for p in self.providers:
            captured = tuple(p.capture())
            stray = [f.name for f in captured if f.namespace != p.namespace]
            if stray:
                raise ValueError(f'checkpoint provider {p.namespace} captured fields outside its namespace: ' + ','.join(stray))
            fields.extend(captured)
        result = SceneCheckpoint(self.identity, self.execution.step_count, tuple(fields), self.entries)
        if result.nbytes > MAX_CHECKPOINT_BYTES:
            raise ValueError('checkpoint byte budget exceeded')
        return result

    def restore_start(self, reference):
        checkpoint = self.registry.read_start(reference)
        backend = json.loads(checkpoint.identity)['device']
        if backend != json.loads(self.identity)['device']:
            raise ValueError(f'Scene start requires the {backend} checkpoint backend.')
        self.restore(checkpoint)
        return checkpoint

    def _compatible(self, identity):
        if identity == self.identity:
            return True
        expected, actual = json.loads(self.identity), json.loads(identity)
        for value in (expected, actual):
            if value.get('assets'):
                value['assets'] = self.registry.portable_assets(value['assets'])
        if expected['config'] == actual.get('config'):
            expected.pop('portable_config', None)
            actual.pop('portable_config', None)
            return expected == actual
        if not expected.get('portable_config') or not actual.get('portable_config'):
            return False
        # Config paths can move only when all content, bindings and parameters match.
        expected.pop('config');actual.pop('config',None)
        return expected == actual

    def require_action(self, action):
        self._check_live()
        e=self.execution; name=action['name'];p=action['payload']
        if self.constraints and name in ('pin_particles','move_particles','release_particles'):
            return self.constraints.require_action(name,p)
        if self.superdex and self.superdex.boundaries and name in ('pin_particles','move_particles','release_particles','ride_particles'):
            return self.superdex.boundaries.require_action(name,p)
        if name == 'targets' and any(b.effector_id == p['effector_id'] for b in e.bindings):return
        if name == 'rigid_drag' and p['body'] in e._rigid_draggers:return
        if name in ('tcp_target','actuators','joint_positions') and self.assets and any(b.instance == p['instance'] for b in e.model_bindings):
            if name == 'tcp_target':
                if not any(d['instance'] == p['instance'] and d['tcp'] == p.get('tcp','default') for d in self.registry.tcp_descriptors(e)):
                    raise ValueError('TCP owner is not adapted')
            return
        raise ValueError('checkpoint action owner/state is not adapted: ' + name)

    def validate(self, checkpoint):
        self._check_live(verify_assets=True)
        if type(checkpoint) is not SceneCheckpoint:
            raise ValueError('SceneCheckpoint required')
        saved = {p.namespace: p for p in checkpoint.providers}
        live = {p.namespace: p for p in self.entries}
        missing, extra = sorted(set(live) - set(saved)), sorted(set(saved) - set(live))
        if missing or extra:
            raise CheckpointLayoutError(f'checkpoint provider set differs from the live scene: missing {missing}, extra {extra}')
        for name, entry in live.items():
            if saved[name].version != entry.version:
                raise CheckpointLayoutError(f'checkpoint provider {name} version {saved[name].version} differs from live {entry.version}')
            if saved[name].guard_sha256 != entry.guard_sha256 or saved[name].json_fields != entry.json_fields:
                raise CheckpointLayoutError(f'checkpoint provider {name} guard differs from the live scene (source pins or fixed layout)')
        if not self._compatible(checkpoint.identity):
            expected, actual = json.loads(self.identity), json.loads(checkpoint.identity)
            raise ValueError('checkpoint identity mismatch: ' + ','.join(sorted(k for k in set(expected) | set(actual)
                                                                               if expected.get(k) != actual.get(k))))
        if checkpoint.nbytes > MAX_CHECKPOINT_BYTES:
            raise ValueError('invalid checkpoint byte budget')
        for p in self.providers:
            p.validate(checkpoint.provider_fields(p.namespace), checkpoint.step)

    def _copy(self, checkpoint):
        device = self.execution.model.device
        for p in self.providers:
            p.restore(checkpoint.provider_fields(p.namespace), checkpoint.step)
            wp.synchronize_device(device)

    def restore(self, checkpoint):
        # Prevalidate every field before the first write. The protection point is
        # immutable host storage and remains available if any device copy fails.
        self.validate(checkpoint)
        protection = self.capture()
        try:
            self._copy(checkpoint)
            if self.capture() != replace(checkpoint,identity=self.identity):
                raise RuntimeError('checkpoint post-restore verification failed')
        except Exception as original:
            try:
                self._copy(protection)
                if self.capture() != protection:
                    raise RuntimeError('checkpoint protection verification failed')
            except Exception as rollback:
                self.execution._record_fault('checkpoint_protection', original, protection_error=str(rollback))
                if self.execution.config.solver == 'vbd':
                    self.execution.solver._ars_checkpoint_fault = str(rollback)
            raise
        self.execution.generation += 1
        _rebase_generation(self.execution._tcp_goals, self.execution.generation)
        for p in self.providers:
            if hasattr(p, 'commit'):
                p.commit()
