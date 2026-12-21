"""SuperDex stage state (namespace `superdex`) at the MuJoCo control boundary: native tet bytes, bridge feedback,
pins and the last publication. The MuJoCo half is world.physics.backends.mujoco.checkpoint."""
import hashlib
import importlib.metadata
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from ars.base.contracts.physics.effects import effect
from ars.base.sim.checkpoint.composer import ArrayProvider, array_rows, digest, field, saved_array

# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED = frozenset({'mujoco', 'mochi_physics', 'ars.world.physics.backends.superdex.constraints_checkpoint'})


def _parameters(value):
    """Fingerprint public parameter structures, never native simulation state."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, 'name') and hasattr(value, 'value'):
        return str(value)
    return {k: _parameters(getattr(value, k)) for k in dir(value)
            if not k.startswith('_') and not callable(getattr(value, k))}


class SuperDexCheckpoint(ArrayProvider):
    namespace = 'superdex'
    version = 'ars.superdex-checkpoint.v3'
    json_fields = frozenset(('superdex.measurement',))

    def __init__(self, execution, mujoco):
        self.e = execution
        self.mujoco = mujoco
        self.h = h = effect(execution, 'host')
        self.s = mujoco.s
        if h.entry['kind'] != 'tet' or (h.pins and h.checkpoint_pins is None):
            raise ValueError('unadapted Host checkpoint configuration')
        versions = {'superdex-physics': importlib.metadata.version('superdex-physics')}
        if versions['superdex-physics'] != '1.0.0':
            raise RuntimeError('Host checkpoint dependency mismatch')
        self.permanent_boundaries = None
        if any(s['fixed'] for s in h.sets):
            from ars.world.physics.backends.superdex.constraints_checkpoint import HostPermanentBoundary
            self.permanent_boundaries = HostPermanentBoundary(h)
        self.boundaries = None
        if h.checkpoint_pins is not None:
            from ars.world.physics.backends.superdex.constraints_checkpoint import HostBoundaryCheckpoint
            self.boundaries = HostBoundaryCheckpoint(h)
        import mochi_physics
        binaries = {'mochi_physics': hashlib.sha256(Path(mochi_physics.__file__).read_bytes()).hexdigest()}
        root = Path(h.physics.__file__).parents[1]
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix in ('.py','.pyd','.dll'):
                binaries['superdex/' + path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.output_bindings = (h.entry, h.entry['read'])
        self.native_owners = self._native_owners()
        self.semantic = self._semantic()
        self.fixed = dict(versions=versions, binaries=binaries, semantic=self.semantic)
        self.layout = {f.name:(f.shape,f.dtype) for f in self.capture() if f.name not in ('superdex.native', 'superdex.measurement')}

    def identity(self):
        return self.fixed

    def _exchange_semantic(self):
        h = self.h
        if (len(h.states) != 2 or len({id(state) for state in h.states}) != 2
                or {id(state) for state in h.states} != {id(self.e.state_0), id(self.e.state_1)}):
            raise ValueError('Host output State bindings changed')
        if h.entry is not self.output_bindings[0] or h.entry['read'] is not self.output_bindings[1]:
            raise ValueError('Host output reader binding changed')
        impulse = h.config.host.feedback == 'contact_impulse'
        point = h.config.host.feedback in ('contact_points', 'contact_impulse')
        if (h.config is not self.e.config or h.model is not self.e.model
                or h.feed.model is not self.e.model or h.feed.device != self.e.model.device
                or h.impulse_feedback != impulse or h.point_feedback != point
                or h.feed.origin_mode != impulse or h.feed.impulse is not None
                or (h.feed.applied_impulse is not None) != impulse):
            raise ValueError('Host feedback ownership or mode changed')
        if point and not h.entry['contacts']:
            raise ValueError('Host contact point query capability changed')
        expected = {int(m['actor'].get_handle().value): m for m in h.mirrors}
        if (len(expected) != len(h.mirrors) or set(h.mirror_handles) != set(expected)
                or any(h.mirror_handles[k] is not m for k, m in expected.items())):
            raise ValueError('Host contact mirror handle mapping changed')
        if impulse:
            a = h.feed.applied_impulse
            b = h.feed.array
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError('Host applied impulse buffer layout changed')
        return dict(feedback=h.config.host.feedback, impulse=impulse, point=point,
                    exchange_substeps=h.config.host.exchange_substeps)

    def _native_owners(self):
        h = self.h
        return (h.scene, h.entry['actor'], h.acc, h.feed, *(m['actor'] for m in h.mirrors))

    def _semantic(self):
        h = self.h
        owners = self._native_owners()
        if len(owners) != len(self.native_owners) or any(a is not b for a,b in zip(owners,self.native_owners)):
            raise ValueError('native Host owner replaced; rebuild required')
        expected = set('model config sets physics scene measurement sample_index sample_reference states pins checkpoint_pins previous teleport closed diverged entry mirrors impulse_feedback point_feedback mirror_handles feed acc rest'.split())
        unknown = set(vars(h)) - expected - {'_checkpoint_queries_valid'}
        if unknown or expected - set(vars(h)):
            raise ValueError('unadapted Host owner fields: ' + ','.join(sorted(unknown | (expected-set(vars(h))))))
        for label,actual,fields in [('entry',h.entry,'name kind actor read rest prev stride triangles tets contacts'),
                ('acc',vars(h.acc),'alpha dv_max _com _mass _raw _ema _out'),
                ('feed',vars(h.feed),'model pairing origin_mode device array applied_impulse impulse bodies _partials')]:
            if set(actual) != set(fields.split()):
                raise ValueError('unadapted Host fields: ' + label)
        if any(set(m) != set('actor body local prev shape'.split()) for m in h.mirrors):
            raise ValueError('unadapted Host mirror fields')
        exchange = self._exchange_semantic()
        if h.physics.get_num_threads() != 1:
            raise ValueError('Host checkpoint requires actual single worker thread configuration')
        if h.closed or (h.pins and self.boundaries is None) or h.diverged:
            raise ValueError('Host closed, divergent or topology changed')
        if self.permanent_boundaries:self.permanent_boundaries.check_live()
        if self.boundaries:self.boundaries.check_live()
        launch = dict(deterministic=int(self.s._deterministic))
        actor = h.entry['actor']; material = actor.get_soft_material_params()
        actors = [actor] + [m['actor'] for m in h.mirrors]
        return digest(dict(permanent_boundaries=self.permanent_boundaries.fixed if self.permanent_boundaries else None, boundaries=self.boundaries.fixed if self.boundaries else None, exchange=exchange, launch=launch, threads=h.physics.get_num_threads(), single_threaded=h.physics.is_single_threaded(),
            feedback=dict(alpha=h.acc.alpha,dv_max=h.acc.dv_max,mass=h.acc._mass.tolist(),com=h.acc._com.tolist()),model=self.mujoco.model_sha256(),
            gravity=list(h.scene.get_gravity()), solver=_parameters(h.scene.get_solver_params()),
            counts=[h.scene.get_num_actors(),h.scene.get_num_constraints()],
            material=dict(type=str(material.type), density=material.density,
                mass_damping=material.mass_damping_coefficient,stiffness_damping=material.stiffness_damping_coefficient,
                geometric=material.stiffness_damping_include_geometric_term,neo_hookean=_parameters(material.neo_hookean)),
            actors=[dict(name=a.get_name(),type=str(a.get_type()),contact=_parameters(a.get_contact_params())) for a in actors],
            recentering=_parameters(actor.get_recentering_params()),
            boundary_indices=np.asarray(actor.get_boundary_condition_dof_indices()).tolist(),
            boundary_values=np.asarray(actor.get_boundary_condition_dof_values_world()).tolist(),
            mirrors=[dict(shape=m['shape'],body=m['body'],local=m['local'].tolist()) for m in h.mirrors],
            rest=h.entry['rest'].tolist(),triangles=h.entry['triangles'],tets=h.entry['tets']))

    def check_live(self):
        if self._semantic() != self.semantic:
            raise ValueError('fixed Host semantics changed')

    def arrays(self):
        h = self.h
        native = []
        if h.feed.applied_impulse is not None:
            native.append(('superdex.applied_impulse', h.feed.applied_impulse))
        return native + [('superdex.acc.'+k,getattr(h.acc,k)) for k in ('_raw','_ema','_out')] + [('superdex.feed',h.feed.array)]

    def capture(self):
        h = self.h
        native = h.physics.DynamicArrayUint8();h.scene.capture_state_to_bytes(native)
        fields = [*super().capture(), field('superdex.native',np.asarray(native)),
            field('superdex.flags',np.array([h.teleport,h.diverged,h.previous is not None,h.sample_reference is not None],np.bool_)),
            field('superdex.sample_index',np.array([h.sample_index],np.int64)),
            field('superdex.previous',h.previous if h.previous is not None else np.zeros((self.e.model.body_count,7))),
            field('superdex.sample_reference',h.sample_reference if h.sample_reference is not None else np.zeros((self.e.model.body_count,3))),
            field('superdex.entry.prev',h.entry['prev'])]
        fields.extend(field(f'superdex.mirror.{i}.prev',m['prev']) for i,m in enumerate(h.mirrors))
        if self.boundaries:fields.extend(self.boundaries.capture())
        measurement = json.dumps(h.measurement,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        fields.append(field('superdex.measurement',np.frombuffer(measurement,dtype=np.uint8)))
        return tuple(fields)

    def validate(self, fields, step):
        expected = set(self.layout) | {'superdex.native', 'superdex.measurement'}
        if set(fields) != expected:
            raise ValueError('Host checkpoint field ledger mismatch: ' + ','.join(sorted(set(fields) ^ expected)))
        for f in fields.values():
            if f.name == 'superdex.native':
                if f.dtype != '|u1' or f.shape != (len(f.data),) or not 0 < len(f.data) <= 64*1024*1024:
                    raise ValueError('invalid native Host payload layout')
                continue
            if f.name == 'superdex.measurement':
                if f.dtype != '|u1' or f.shape != (len(f.data),) or len(f.data)>1024*1024:
                    raise ValueError('invalid Host measurement encoding')
                value = json.loads(f.data)
                # This is a publication record, not an executable state codec.
                if value is not None and not isinstance(value,dict):
                    raise ValueError('invalid Host measurement')
                json.dumps(value,allow_nan=False)
                continue
            shape,dtype = self.layout[f.name]
            if f.shape != shape or f.dtype != dtype or len(f.data) != int(np.prod(shape))*np.dtype(dtype).itemsize:
                raise ValueError('Host checkpoint layout mismatch: ' + f.name)
            if not np.isfinite(saved_array(f)).all():
                raise ValueError('nonfinite Host checkpoint value')
        saved = {name:saved_array(f) for name,f in fields.items() if name != 'superdex.measurement'}
        if self.boundaries:self.boundaries.validate(saved)
        if saved['superdex.flags'][1] or saved['superdex.sample_index'][0]<0:
            raise ValueError('invalid Host checkpoint phase')

    def restore(self, fields, step):
        self.assign_arrays(fields)
        h = self.h
        array = lambda name: saved_array(fields[name])
        h.scene.restore_state_from_bytes(h.physics.DynamicArrayUint8(array('superdex.native').copy()))
        if self.boundaries:self.boundaries.restore({name:saved_array(value) for name,value in fields.items() if name.startswith('superdex.pins.')})
        flags = array('superdex.flags')
        h.teleport,h.diverged = bool(flags[0]),bool(flags[1])
        h.previous = array('superdex.previous').copy() if flags[2] else None
        h.sample_reference = array('superdex.sample_reference').copy() if flags[3] else None
        h.sample_index = int(array('superdex.sample_index')[0])
        h.entry['prev'] = array('superdex.entry.prev').copy()
        for i,m in enumerate(h.mirrors):m['prev'] = array(f'superdex.mirror.{i}.prev').copy()
        h.measurement = json.loads(fields['superdex.measurement'].data)
        h._checkpoint_queries_valid = False

    def ledger(self):
        rows = array_rows('superdex', self.arrays(), 'owned native/bridge continuation state')
        names = {name for name, _ in self.arrays()}
        rows.extend(dict(owner='superdex', field=name, semantics='owned native/bridge continuation state',
                         shape=list(shape), dtype=dtype, phase='post-control', strategy='SAVE')
                    for name,(shape,dtype) in self.layout.items() if name not in names)
        rows.extend(dict(owner='superdex', field=name, semantics=semantics, shape=['bounded-variable'], dtype='|u1',
                         phase='post-control', strategy='SAVE')
                    for name, semantics in (('superdex.native', 'opaque version-pinned native tet state'),
                                            ('superdex.measurement', 'last publication')))
        return rows
