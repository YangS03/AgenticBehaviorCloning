"""Checkpoint view of the existing fixed-topology particle boundary owner."""
from ars.base.contracts.physics.effects import effect
import hashlib
import json
import numpy as np
import warp as wp
from ars.base.contracts.checkpoint import Field
from ars.base.sim.checkpoint.composer import ArrayProvider, array_rows, saved_array
from ars.world.physics.effects.common.particle_constraints.particle_constraints import ParticleConstraints

# Backend modules whose state meaning this file pins (pin-coverage test, tests/unit/test_checkpoint_providers.py); the
# guard is _structure(): the owner type and its exact field and slot sets.
PINNED=frozenset({'ars.world.physics.effects.common.particle_constraints.particle_constraints'})
DEVICE_FIELDS=('offsets','count','start','target','pose','progress')
SLOT_FIELDS=frozenset(('indices','fixed','active','held',*DEVICE_FIELDS))

class BoundaryCheckpoint(ArrayProvider):
    """Particle boundaries (namespace `constraints`): masses and slot device arrays plus activation flags."""
    namespace='constraints'
    version='ars.constraints-checkpoint.v3'
    json_fields=frozenset()

    def __init__(self,execution):
        self.execution=execution
        self.owner=effect(execution,'particle_constraints')
        self.model=execution.model
        self.keys=tuple(sorted(self.owner.slots))
        self.slots=tuple(self.owner.slots[k] for k in self.keys)
        self._structure()
        self.fixed=self._fixed()
        self.addresses=self._addresses()
        self.check_live()

    def _structure(self):
        c=self.owner
        if type(c) is not ParticleConstraints or c.model is not self.model or c is not effect(self.execution,'particle_constraints'):
            raise ValueError('particle boundary owner changed')
        if set(vars(c))!={'model','substeps','commit','mass','inv_mass','variable_mass','slots'} or tuple(sorted(c.slots))!=self.keys:
            raise ValueError('unadapted particle boundary fields/topology')
        if any(c.slots[k] is not s for k,s in zip(self.keys,self.slots)):
            raise ValueError('particle boundary slot replaced')
        for s in self.slots:
            if set(s)!=SLOT_FIELDS or type(s['active']) is not bool or type(s['fixed']) is not bool:
                raise ValueError('unadapted particle boundary slot fields')
            for name in DEVICE_FIELDS+('held',):
                if not isinstance(s[name],wp.array):raise ValueError('particle boundary device field replaced')

    def arrays(self):
        pairs=[('constraints.mass',self.model.particle_mass),('constraints.inv_mass',self.model.particle_inv_mass)]
        for i,s in enumerate(self.slots):
            pairs.extend((f'constraints.{i}.{name}',s[name]) for name in DEVICE_FIELDS)
        return pairs

    def _addresses(self):
        return tuple((n,id(v),v.ptr,tuple(v.shape),str(v.dtype)) for n,v in self.arrays())+tuple(
            (i,id(s['held']),s['held'].ptr,tuple(s['held'].shape),str(s['held'].dtype)) for i,s in enumerate(self.slots))

    def _fixed(self):
        c=self.owner;digest=hashlib.sha256()
        for name in ('mass','inv_mass'):
            v=getattr(c,name)
            if not isinstance(v,np.ndarray) or v.shape!=(self.model.particle_count,) or not np.isfinite(v).all():
                raise ValueError('invalid initial particle boundary mass')
            digest.update(v.dtype.str.encode());digest.update(v.tobytes())
        if c.variable_mass.any():
            digest.update(c.variable_mass.tobytes())
        for key,s in zip(self.keys,self.slots):
            ids=s['indices']
            if (not isinstance(ids,np.ndarray) or ids.dtype!=np.int32 or ids.ndim!=1 or not len(ids)
                    or len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=self.model.particle_count
                    or not np.array_equal(s['held'].numpy(),ids)):
                raise ValueError('invalid particle boundary indices')
            digest.update(json.dumps([key,s['fixed']]).encode());digest.update(ids.tobytes())
        return digest.hexdigest()

    def identity(self):
        return dict(fixed=self.fixed)

    def capture(self):
        return super().capture()+self._flags()

    def _flags(self):
        flags=np.asarray([s['active'] for s in self.slots],dtype=np.uint8)
        return (Field('constraints.active',flags.shape,flags.dtype.str,flags.tobytes()),)

    def validate(self,fields,step):
        names=set(self.check_arrays(fields))
        flags=tuple(fields[name] for name in ('constraints.active',) if name in fields)
        if set(fields)-names-{f.name for f in flags}:raise ValueError('unexpected particle boundary fields')
        self._validate(flags,{name:saved_array(fields[name]) for name in names})

    def _validate(self,fields,arrays):
        if len(fields)!=1:raise ValueError('particle boundary flags missing')
        f=fields[0]
        if f.name!='constraints.active' or f.shape!=(len(self.slots),) or f.dtype!='|u1' or len(f.data)!=len(self.slots):
            raise ValueError('particle boundary flags layout mismatch')
        active=np.frombuffer(f.data,np.uint8)
        if np.any(active>1):raise ValueError('invalid particle boundary active flag')
        mass=self.owner.mass.copy();inv=self.owner.inv_mass.copy();used=set()
        dynamic = self.owner.variable_mass
        if dynamic.any():
            mass[dynamic] = arrays['constraints.mass'][dynamic]
            if np.any(mass[dynamic] <= 0):
                raise ValueError('invalid variable particle mass')
            inv[dynamic] = 1. / mass[dynamic]
        for i,(flag,s) in enumerate(zip(active,self.slots)):
            count=arrays[f'constraints.{i}.count'];progress=arrays[f'constraints.{i}.progress']
            if count.shape!=(1,) or progress.shape!=(2,):raise ValueError('particle boundary progress layout mismatch')
            if int(count[0])!=(len(s['indices']) if flag else 0) or (s['fixed'] and not flag):
                raise ValueError('particle boundary count/active mismatch')
            if not 0<=progress[0]<=progress[1]<=10000*self.execution.config.substeps:
                raise ValueError('invalid particle boundary progress')
            if not flag and np.any(progress):raise ValueError('inactive particle boundary is moving')
            for name in ('pose','start','target'):
                pose=arrays[f'constraints.{i}.{name}']
                if pose.shape!=(1,7) or abs(np.linalg.norm(pose[0,3:])-1)>1e-5:
                    raise ValueError('invalid particle boundary quaternion')
            if flag:
                ids=set(s['indices'].tolist())
                if used & ids:raise ValueError('overlapping active particle boundaries')
                used.update(ids);indices=s['indices'];mass[indices[~dynamic[indices]]]=0;inv[indices]=0
        if not np.array_equal(arrays['constraints.mass'],mass) or not np.array_equal(arrays['constraints.inv_mass'],inv):
            raise ValueError('particle boundary mass/active mismatch')

    def check_live(self):
        self._structure()
        if self._fixed()!=self.fixed:raise ValueError('particle boundary fixed topology/mass changed')
        if self._addresses()!=self.addresses:raise ValueError('particle boundary buffer address/layout changed')
        self._validate(self._flags(),{n:v.numpy() for n,v in self.arrays()})

    def restore(self,fields,step):
        self.assign_arrays(fields)
        for s,active in zip(self.slots,fields['constraints.active'].data):s['active']=bool(active)

    def ledger(self):
        rows=array_rows('constraints',self.arrays())
        rows.append(dict(owner='constraints',field='constraints.active',strategy='SAVE',shape=[len(self.slots)],dtype='|u1',phase='post-control',semantics='fixed topology boundary activation; mass, frame and progress captured with state'))
        return rows

    def require_action(self,name,payload):
        self.check_live()
        key=(payload['entity'],payload['set'])
        if key not in self.keys:raise ValueError('unknown particle boundary')
        slot=self.owner.slots[key]
        if slot['fixed']:raise ValueError('permanent particle boundary is not editable')
        if name=='pin_particles' and slot['active']:raise ValueError('particle boundary already pinned')
        if name!='pin_particles' and not slot['active']:raise ValueError('particle boundary is not pinned')
