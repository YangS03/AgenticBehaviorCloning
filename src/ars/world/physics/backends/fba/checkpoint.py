"""Bounded FBA continuation state (namespace `fba`): `fba.meta` holds the JSON structure (counters, clocks,
feedback samples, array descriptors) and each array is a raw field `fba.history.<ref>`."""
import ast
from copy import deepcopy
import dataclasses
import functools
import hashlib
import json
from pathlib import Path
import inspect
import numpy as np
import warp as wp
from ars.base.contracts.checkpoint import Field, MAX_CHECKPOINT_BYTES
from ars.base.sim.checkpoint.composer import json_field, read_json, saved_array
from .solver import SolverFBA

GUARD='fba.complete_control_boundary.v1'
# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py).
PINNED=frozenset({'ars.world.physics.backends.fba','ars.world.physics.core.pins'})
PREFIX='fba.history.'
DTYPES={t.__name__:t for t in (wp.int32,wp.int64,wp.float32,wp.float64,wp.vec3,wp.vec3i,wp.vec4,wp.vec4i)}
ANCHORS=('_anchor_triangle_d','_anchor_bary_d','_anchor_step_d')
PREVIOUS=('_anchor_previous_key_d','_anchor_previous_point_d','_anchor_previous_pressed_d')
ANCHOR_DTYPES={'_anchor_triangle_d':'vec3i','_anchor_bary_d':'vec3f','_anchor_step_d':'int32',
               '_anchor_previous_key_d':'int64','_anchor_previous_point_d':'vec3f','_anchor_previous_pressed_d':'int32'}
# Audited FBA component classes the history walk may meet; a new component must be reviewed and added here.
AUDITED=frozenset(f'ars.world.physics.backends.fba.{name}' for name in (
    'solver.SolverFBA','contact.self_contact.SelfContact','linear.warm_start.RowGroup','linear.warm_start.ContactWarmStart',
    'integration.coupling.FBACoupler','integration.boundaries.FBABoundaries','contact.face.FaceContactQuery',
    'linear.solver.FactorizedSystem','linear.solver.FBALinearSolver','linear.ldlt.CsrMatrix','linear.ldlt.CscMatrix',
    'linear.pcr.NSNPCRSolver','rigid.joints.JointRows','rigid.joints.BilateralSystem','rigid.contact.RigidContacts',
    'contact.compound.CompoundContacts','contact.surface.RigidSurfaceContacts'))
WARM_ROWS={'particle':3,'rigid':3,'joint':1}
CONSTRAINTS=('_constraint_rows','_constraint_rows_h','_constraint_key','_held_particles','_held_particle_d')
FIXED=('iterations','pin_stiffness','stretching_model','friction','friction_anchors','lambda_cap',
       'integrate_with_external_rigid_solver','nsn_schur_mode','nsn_sparse_storage','nsn_linear_iterations',
       'contact_partition_radius','robot_contact_shapes','nsn_lite_accumulate','face_contacts','face_contact_gap','face_contact_edge_radius','contact_regularization',
       'particle_enable_self_contact','particle_self_contact_margin','particle_self_contact_gap',
       '_rayleigh_alpha','_rayleigh_beta','_shape_omega_h','_shape_omega_d','_shape_radius_d',
       'contact_stiffness','soft_contact_mu')


def _pack(value, count=None, out=None, ref=None):
    """JSON form of a history value. With `out`, an array becomes a descriptor naming `ref` and its data goes to
    out[ref] (saved as raw field fba.history.<ref>); without it the values are inlined (fixed digest, constraint rows)."""
    if value is None or type(value) in (bool,int,float,str):return value
    if isinstance(value,(wp.array,np.ndarray)):
        array=value.numpy() if isinstance(value,wp.array) else value
        if count is not None:array=array[:count]
        if array.dtype.kind not in 'iufb' or not np.isfinite(array).all():raise ValueError('invalid FBA history array')
        packed=dict(kind='warp' if isinstance(value,wp.array) else 'numpy',
                    dtype=value.dtype.__name__ if isinstance(value,wp.array) else array.dtype.str,shape=list(array.shape))
        if out is None:
            packed['values']=array.reshape(-1).tolist()
        else:
            packed['ref']=ref;out[ref]=np.ascontiguousarray(array)
        return packed
    if isinstance(value,(tuple,list)):
        return dict(kind='tuple' if isinstance(value,tuple) else 'list',items=[_pack(v) for v in value])
    raise ValueError('unadapted FBA history type: '+type(value).__name__)


def _refs(value):
    if isinstance(value,dict):
        if value.get('kind') in ('warp','numpy') and 'ref' in value:
            yield value['ref']
        else:
            for v in value.values():yield from _refs(v)
    elif isinstance(value,list):
        for v in value:yield from _refs(v)


def _unpack(value, device, arrays=None, *, allocate=True):
    if value is None or type(value) in (bool,int,str):return value
    if type(value) is float:
        if not np.isfinite(value):raise ValueError('nonfinite FBA scalar')
        return value
    if not isinstance(value,dict):raise ValueError('invalid FBA encoded history')
    kind=value.get('kind')
    if kind in ('list','tuple'):
        if set(value)!={'kind','items'} or not isinstance(value['items'],list) or len(value['items'])>16:raise ValueError('invalid FBA history sequence')
        items=[_unpack(v,device,arrays,allocate=allocate) for v in value['items']]
        return tuple(items) if kind=='tuple' else items
    if set(value)!={'kind','dtype','shape','values' if arrays is None else 'ref'} or kind not in ('numpy','warp'):raise ValueError('invalid FBA history array descriptor')
    shape=value['shape']
    if not isinstance(shape,list) or len(shape)>3 or any(type(n) is not int or n<0 for n in shape):raise ValueError('invalid FBA history shape')
    if kind=='warp':
        if value['dtype'] not in DTYPES:raise ValueError('unsupported FBA history dtype')
        dtype=DTYPES[value['dtype']]
        scalar=getattr(dtype,'_wp_scalar_type_',dtype)
        numpy_dtype=np.dtype(scalar.__name__)
        component_shape=list(getattr(dtype,'_shape_',()))
        if component_shape and shape[-len(component_shape):]!=component_shape:raise ValueError('FBA component shape mismatch')
    else:
        if value['dtype'] not in ('<i4','<i8','<f4','<f8','|b1'):raise ValueError('unsupported FBA numpy dtype')
        numpy_dtype=np.dtype(value['dtype'])
    if arrays is None:
        size=1
        for n in shape:size*=n
        if size*numpy_dtype.itemsize>MAX_CHECKPOINT_BYTES or not isinstance(value['values'],list) or len(value['values'])!=size:raise ValueError('FBA history capacity/layout mismatch')
        if numpy_dtype.kind in 'iu' and any(type(n) is not int for n in value['values']):raise ValueError('FBA integer history contains non-integer values')
        array=np.asarray(value['values'],dtype=numpy_dtype).reshape(shape)
    else:
        array=arrays.get(value['ref'])
        if array is None or array.dtype!=numpy_dtype or list(array.shape)!=shape:raise ValueError('FBA history array layout mismatch')
    if not np.isfinite(array).all():raise ValueError('nonfinite FBA array')
    return wp.array(array,dtype=dtype,device=device) if kind=='warp' and allocate else array


def _warm_arrays(name):
    if name=='bilateral':return ('bilateral_lam','bilateral_omega')
    return ('prev_sorted','prev_order','prev_lam','prev_omega')+(('prev_tangent1','prev_tangent2') if WARM_ROWS[name]==3 else ())


def _warm_dtype(key):
    return 'int64' if key=='prev_sorted' else 'int32' if key=='prev_order' else 'vec3f' if key.startswith('prev_tangent') else 'float64'


@functools.cache
def _known(cls):
    """Attribute names the code of ``cls`` and its bases reads or writes, plus dataclass fields: any other
    attribute on a live FBA object was set from outside and is not covered by the history."""
    names={f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    for base in cls.__mro__[:-1]:
        tree=ast.parse(inspect.getsource(base))
        names|={n.attr for n in ast.walk(tree) if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='self'}
    return frozenset(names)


def _expect(value,arrays,kind,dtype,shape):
    if not isinstance(value,dict) or value.get('kind')!=kind or value.get('dtype')!=dtype or value.get('shape')!=list(shape):
        raise ValueError('FBA history typed layout mismatch')
    return _unpack(value,None,arrays,allocate=False)


class FBAHistory:
    namespace='fba'
    version='ars.fba-checkpoint.v3'
    json_fields=frozenset(('fba.meta',))

    def __init__(self,execution,boundaries=None,extensions=(),declared=()):
        self.e=execution
        self.boundaries=boundaries
        # FbaExtension instances that carry state (backends/fba/integration/extension.py), and the names of every extension the
        # registry passed (an absent one saves None, so a save and a restore agree on the owners).
        self.extensions=tuple(extensions)
        self.declared=tuple(dict.fromkeys([*(cls.name for cls in declared),*(ext.name for ext in self.extensions)]))
        self.coupler=execution.solver if execution.config.fba_coupling else None
        self.solver=self.coupler.soft if self.coupler else execution.solver
        self.options=deepcopy(self.solver._ars_options)
        self.collision=self.coupler.collision if self.coupler else execution.collision
        self.contacts=self.coupler.contacts if self.coupler else execution.contacts
        self.rigid=self.coupler.rigid if self.coupler else None
        self.feed=self.coupler.feed if self.coupler else None
        self.derived_valid=False
        self.source=hashlib.sha256((Path(__file__).parent / 'solver.py').read_bytes()
            +(Path(__file__).parent / 'contact/compound.py').read_bytes()).hexdigest()
        from ars.world.physics.core.pins import methods_pinned
        classes={type(o) for o in (self.solver,self.solver._self_contact,self.solver._warm_start,self.coupler) if o is not None}
        if self.coupler is not None:
            classes.add(type(self.coupler.compound))
            if self.coupler.surface is not None:classes.add(type(self.coupler.surface))
        if self.solver._warm_start:classes.add(type(self.solver._warm_start.particle))
        self.methods=[]
        for cls in classes:
            names=[name for name,value in vars(cls).items() if inspect.isfunction(value)]
            self.methods.extend(methods_pinned(cls,Path(inspect.getfile(cls)),names))
        self.fixed=self._fixed()
        self.layout=self._layout()
        self.fixed_identity=dict(contract=GUARD,source=self.source,parameters=self.fixed,
                           layout=hashlib.sha256(json.dumps(self.layout,sort_keys=True).encode()).hexdigest())
        self.check_live()

    def identity(self):
        return self.fixed_identity

    def _layout(self):
        """Name -> [shape, dtype] of each entry the history saves, read from the live owners. Entries sized by a
        live count (previous anchors, warm-start rows) and the external constraint rows are 'bounded-variable'."""
        s=self.solver;variable=['bounded-variable']
        def array(value):
            if isinstance(value,np.ndarray):return [list(value.shape),value.dtype.str]
            return [list(value.shape)+list(getattr(value.dtype,'_shape_',())),value.dtype.__name__]
        layout={'x_ref':array(s._x_ref),'anchor_step':[[],'int'],'anchor_count':[[],'int']}
        layout.update({'constraints.'+name:[variable,'json'] for name in CONSTRAINTS})
        if s.friction_anchors:
            layout.update({'anchors.'+name:array(getattr(s,name)) for name in ANCHORS})
            layout.update({'previous.'+name:[variable,ANCHOR_DTYPES[name]] for name in PREVIOUS})
        if s._warm_start is not None:
            for group in (*WARM_ROWS,'bilateral'):
                layout.update({f'warm.{group}.{key}':[variable,_warm_dtype(key)] for key in _warm_arrays(group)})
        if self.coupler:
            c=self.coupler
            layout.update({'coupling.pending':array(c.pending),'coupling.applied':array(c.applied),
                           'coupling.clock':[[2],'int'],'coupling.valid':[[],'bool'],'coupling.samples':[variable,'json']})
        for ext in self.extensions:
            for name,value in ext.history().items():layout[f'{ext.name}.{name}']=array(value)
        return layout

    def _fixed(self):
        values={name:_pack(getattr(self.solver,name,None)) for name in FIXED}
        sc=self.solver._self_contact
        if sc is not None:
            values['self_contact']={name:_pack(getattr(sc,name,None)) for name in (
                'mode','query_radius','rest_radius','edge_edge','edge_edge_ratio','truncation','margin','gap','within_groups',
                'rest','ring_offsets','ring','query_mask','tri_indices','edges','groups','group_margins','_groups_h','_group_margins_h')}
        return hashlib.sha256(json.dumps(values,sort_keys=True,allow_nan=False).encode()).hexdigest()

    def check_live(self):
        s=self.solver;e=self.e
        if any(getattr(cls,name) is not method for cls,name,method in self.methods):raise ValueError('FBA checkpoint method replaced')
        if type(s) is not SolverFBA or s.model is not e.model or (self.coupler.soft if self.coupler else e.solver) is not s:
            raise ValueError('FBA checkpoint owner replaced')
        objects=[s,self.boundaries,self.coupler];seen=set()
        while objects:
            obj=objects.pop()
            if obj is None:continue
            if id(obj) in seen:continue
            seen.add(id(obj))
            kind=f'{type(obj).__module__}.{type(obj).__qualname__}'
            if kind not in AUDITED:raise ValueError('unadapted FBA component: '+kind)
            unknown={name for name in vars(obj) if not name.startswith('_ars_')}-_known(type(obj))
            if unknown:raise ValueError('unadapted FBA fields: '+','.join(sorted(unknown)))
            for value in vars(obj).values():
                if type(value).__module__.startswith('ars.world.physics.backends.fba.'):
                    objects.append(value)
        if self._fixed()!=self.fixed:raise ValueError('fixed FBA parameters changed')
        if s.collision_pipeline is not None or s._pipeline_contacts is not None:
            raise ValueError('FBA checkpoint requires compiler-owned collision')
        if s._constraint_rows is not None or s._held_rows is not None:
            raise ValueError('external FBA bilateral rows are not an ARS boundary owner')
        if len(s._anchor_exclude):raise ValueError('external FBA anchor exclusion is not an ARS boundary owner')
        if s._anchor_count>e.config.fba.contact_capacity:raise ValueError('FBA anchor capacity exceeded')
        from ars.world.physics.core.pins import COLLISION_FIELDS, CONTACT_FIELDS
        collision=self.coupler.collision if self.coupler else e.collision
        contacts=self.coupler.contacts if self.coupler else e.contacts
        if collision is not self.collision or contacts is not self.contacts:raise ValueError('FBA collision owner replaced')
        if self.coupler:
            c=self.coupler
            if e.solver is not c or c.model is not e.model or c.config is not e.config or c.rigid is not self.rigid or c.feed is not self.feed:
                raise ValueError('FBA coupling owner replaced')
            if set(vars(c.feed))!={'model','pairing','origin_mode','device','array','applied_impulse','impulse','bodies','_partials'} or c.feed.model is not e.model or c.feed.origin_mode is not True or c.feed.impulse is not None:
                raise ValueError('unadapted FBA wrench feed')
        if set(vars(collision))!=COLLISION_FIELDS or set(vars(contacts))!=CONTACT_FIELDS:
            raise ValueError('unadapted FBA collision fields')
        if collision.model is not e.model or collision._matching_enabled or collision.contact_report or collision.requires_grad:
            raise ValueError('unadapted FBA collision mode')

    def _values(self,out):
        s=self.solver
        values=dict(x_ref=_pack(s._x_ref,None,out,'x_ref'),anchor_step=s._anchor_step,anchor_count=s._anchor_count,
                    constraints={name:_pack(getattr(s,name,None)) for name in CONSTRAINTS},anchors={},previous={},warm=None,coupling=None)
        values.update({name:None for name in self.declared})
        for ext in self.extensions:
            values[ext.name]={k:_pack(a,None,out,f'{ext.name}.{k}') for k,a in ext.history().items()}
        if s.friction_anchors:
            values['anchors']={name:_pack(getattr(s,name),None,out,'anchors.'+name) for name in ANCHORS}
            if s._anchor_count:values['previous']={name:_pack(getattr(s,name),s._anchor_count,out,'previous.'+name) for name in PREVIOUS}
        ws=s._warm_start
        if ws is not None:
            warm={}
            for name in ('particle','rigid','joint'):
                group=getattr(ws,name);count=group.prev_count
                item=dict(count=count,arrays={})
                if count:
                    for attr in ('prev_sorted','prev_order','prev_lam','prev_omega'):
                        item['arrays'][attr]=_pack(getattr(group,attr),count*(group.rows if attr in ('prev_lam','prev_omega') else 1),out,f'warm.{name}.{attr}')
                    if group.rows==3:
                        for attr in ('prev_tangent1','prev_tangent2'):item['arrays'][attr]=_pack(getattr(group,attr),count,out,f'warm.{name}.{attr}')
                warm[name]=item
            count=ws.bilateral_count
            warm['bilateral']=dict(count=count,arrays={name:_pack(getattr(ws,name),count,out,'warm.bilateral.'+name) for name in ('bilateral_lam','bilateral_omega')} if count else {})
            values['warm']=warm
        if self.coupler:
            c=self.coupler
            values['coupling']=dict(pending=_pack(c.pending,None,out,'coupling.pending'),applied=_pack(c.applied,None,out,'coupling.applied'),sample_index=c.sample_index,
                pending_sample=c.pending_sample,valid=c.valid,samples=deepcopy(c.samples))
        return values

    def _budget(self,fields):
        if sum(len(f.data) for f in fields)>min(MAX_CHECKPOINT_BYTES,self.e.config.fba.memory_budget_bytes):
            raise ValueError('FBA history byte budget exceeded')

    def capture(self):
        self.check_live()
        out={}
        fields=(json_field('fba.meta',self._values(out)),)+tuple(
            Field(PREFIX+ref,a.shape,a.dtype.str,a.tobytes()) for ref,a in sorted(out.items()))
        self._budget(fields)
        return fields

    def validate(self,fields,step):
        self._budget(fields.values())
        v=read_json(fields,'fba.meta')
        arrays={name[len(PREFIX):]:saved_array(f) for name,f in fields.items() if name.startswith(PREFIX)}
        if set(fields)!={'fba.meta',*(PREFIX+ref for ref in arrays)}:raise ValueError('unexpected FBA checkpoint fields')
        refs=list(_refs(v))
        if len(refs)!=len(set(refs)) or set(refs)!=set(arrays):raise ValueError('FBA history arrays do not match fba.meta')
        if any(a.dtype.kind=='f' and not np.isfinite(a).all() for a in arrays.values()):raise ValueError('nonfinite FBA array')
        if set(v)!=set(self._values({})):raise ValueError('FBA history fields mismatch')
        limit=self.e.config.fba.contact_capacity
        for name in ('anchor_step','anchor_count'):
            if type(v[name]) is not int or v[name]<0:raise ValueError('invalid FBA anchor counter')
        if v['anchor_count']>limit:raise ValueError('FBA anchor capacity exceeded')
        _expect(v['x_ref'],arrays,'warp','vec3f',(self.e.model.particle_count,3))
        if set(v['constraints'])!=set(CONSTRAINTS):raise ValueError('FBA constraints missing')
        for key,val in v['constraints'].items():
            if _pack(getattr(self.solver,key,None))!=val:raise ValueError('unowned FBA constraint row mutation')
        expected=set(ANCHORS) if self.solver.friction_anchors else set()
        if set(v['anchors'])!=expected or set(v['previous'])!=(set(PREVIOUS) if v['anchor_count'] else set()):raise ValueError('FBA anchor fields mismatch')
        for name,value in {**v['anchors'],**v['previous']}.items():
            count=v['anchor_count'] if name in PREVIOUS else self.e.model.particle_count
            dtype=ANCHOR_DTYPES[name]
            a=_expect(value,arrays,'warp',dtype,(count,3) if dtype.startswith('vec3') else (count,))
            if name=='_anchor_triangle_d' and np.any((a < -1) | (a>=self.e.model.particle_count)):raise ValueError('FBA anchor particle out of range')
            if name=='_anchor_previous_pressed_d' and np.any((a!=0)&(a!=1)):raise ValueError('invalid FBA anchor activation')
        if (v['warm'] is None)!=(self.solver._warm_start is None):raise ValueError('FBA warm-start owner mismatch')
        if v['warm'] is not None:
            if set(v['warm'])!={'particle','rigid','joint','bilateral'}:raise ValueError('FBA warm groups missing')
            for name,item in v['warm'].items():
                if set(item)!={'count','arrays'} or type(item['count']) is not int or not 0<=item['count']<=3*limit:raise ValueError('invalid FBA warm count')
                count=item['count'];rows=WARM_ROWS.get(name,1)
                keys=set(_warm_arrays(name))
                if set(item['arrays'])!=(keys if count else set()):raise ValueError('FBA warm fields missing')
                for key,val in item['arrays'].items():
                    expected=count*rows if key in ('prev_lam','prev_omega') else count
                    dtype=_warm_dtype(key)
                    array=_expect(val,arrays,'warp',dtype,(expected,3) if dtype=='vec3f' else (expected,))
                    if key=='prev_sorted' and np.any(array[1:]<array[:-1]):raise ValueError('FBA warm keys are not sorted')
                    if key=='prev_order' and (np.any(array<0) or np.any(array>=count) or len(np.unique(array))!=count):raise ValueError('invalid FBA warm order')
        live={ext.name:ext for ext in self.extensions}
        for name in self.declared:
            ext,p=live.get(name),v[name]
            if (p is None)!=(ext is None):raise ValueError(f'FBA {name} owner mismatch')
            if p is not None:
                fields=ext.history()
                if set(p)!=set(fields):raise ValueError(f'invalid FBA {name} history')
                ext.validate_history({k:_expect(p[k],arrays,'warp',a.dtype.__name__,(a.shape[0],3)) for k,a in fields.items()})
        c=v['coupling']
        if (c is None)!=(self.coupler is None):raise ValueError('FBA coupling owner mismatch')
        if c is not None:
            if set(c)!={'pending','applied','sample_index','pending_sample','valid','samples'}:raise ValueError('FBA feedback fields missing')
            if any(type(c[key]) is not int for key in ('sample_index','pending_sample')) or type(c['valid']) is not bool:raise ValueError('invalid FBA feedback clock types')
            if c['sample_index']!=step*self.e.config.substeps or c['pending_sample']!=c['sample_index']-1:raise ValueError('FBA feedback clock mismatch')
            for key in ('pending','applied'):
                _expect(c[key],arrays,'numpy','<f8',(self.e.model.body_count,6))
            from ars.base.records.coupling_fba import validate
            snapshot=self.e.coupling_snapshot()
            snapshot.update(step=step,time_s=step/self.e.config.control_hz)
            snapshot['measurement'].update(valid=c['valid'],samples=c['samples'])
            validate(snapshot)
            if c['samples']:
                for field_name,row_name in (('pending','pending_impulse'),('applied','applied_impulse')):
                    if not np.array_equal(_unpack(c[field_name],None,arrays,allocate=False),np.asarray(c['samples'][-1][row_name])):
                        raise ValueError('FBA feedback history disagrees with final sample')
            elif any(np.any(_unpack(c[key],None,arrays,allocate=False)) for key in ('pending','applied')):
                raise ValueError('initial FBA feedback must be empty')
        return v,arrays

    def restore(self,fields,step):
        v,arrays=self.validate(fields,step);s=self.solver;device=self.e.model.device
        # Rebuild on restored dynamic masses; no physical step or forward call.
        fresh=SolverFBA(self.e.model,**deepcopy(self.options))
        fresh._ars_options=deepcopy(self.options)
        fresh._ars_contact_capacity=self.e.config.fba.contact_capacity
        fresh._ars_memory_budget=self.e.config.fba.memory_budget_bytes
        if fresh._self_contact:
            fresh._self_contact._ars_contact_capacity=fresh._ars_contact_capacity
            fresh._self_contact._ars_memory_budget=fresh._ars_memory_budget
        fresh.prepare(1/(self.e.config.control_hz*self.e.config.substeps))
        fresh._x_ref.assign(_unpack(v['x_ref'],None,arrays,allocate=False))
        fresh._anchor_step=v['anchor_step']
        if v['anchor_count']:fresh._ensure_anchor_buffers(v['anchor_count'])
        fresh._anchor_count=v['anchor_count']
        for name,value in v['anchors'].items():getattr(fresh,name).assign(_unpack(value,None,arrays,allocate=False))
        for name,value in v['previous'].items():getattr(fresh,name)[:v['anchor_count']].assign(_unpack(value,None,arrays,allocate=False))
        if v['warm'] is not None:
            ws=fresh._warm_start
            for name,item in v['warm'].items():
                group=ws if name=='bilateral' else getattr(ws,name)
                setattr(group,'bilateral_count' if name=='bilateral' else 'prev_count',item['count'])
                for key,value in item['arrays'].items():setattr(group,key,_unpack(value,device,arrays))
        # The same solver owner survives; all old graphs and factorization addresses are discarded.
        vars(s).clear();vars(s).update(vars(fresh))
        for ext in self.extensions:
            fields=ext.history()
            for k,val in v[ext.name].items():fields[k].assign(_unpack(val,None,arrays,allocate=False))
        if self.boundaries:
            b=self.boundaries
            b.mass=self.e.model.particle_mass.numpy().copy();b.inv_mass=self.e.model.particle_inv_mass.numpy().copy()
        if self.coupler:
            c=self.coupler;data=v['coupling']
            c.invalidate_graph()
            from .contact.compound import CompoundContacts
            c.compound=CompoundContacts(self.e.model,self.e.config.fba.contact_capacity,self.e.config.fba.memory_budget_bytes,s._shape_radius_d)
            c.pending[:]=_unpack(data['pending'],None,arrays,allocate=False)
            c.applied[:]=_unpack(data['applied'],None,arrays,allocate=False)
            c.sample_index=data['sample_index'];c.pending_sample=data['pending_sample']
            c.valid=data['valid'];c.samples=deepcopy(data['samples'])
            c.feed.array.zero_();c.feed.applied_impulse.zero_()
        self.derived_valid=False

    def ledger(self):
        """fba.meta plus one row per history entry (raw fba.history.<ref> arrays; JSON entries live in fba.meta);
        every other FBA attribute is rebuilt by the fresh solver that restore() constructs."""
        rows=[dict(owner='fba',field='fba.meta',shape=['bounded-variable'],dtype='|u1',strategy='SAVE',phase='post-control',semantics='counters, clocks, delayed feedback samples and array descriptors')]
        for name,(shape,dtype) in self.layout.items():
            meta=dtype in ('json','int','bool')
            rows.append(dict(owner='fba',field=('fba.meta.' if meta else PREFIX)+name,shape=shape,dtype=dtype,strategy='SAVE',
                             phase='post-control',semantics='inside fba.meta' if meta else 'raw history array'))
        return rows
