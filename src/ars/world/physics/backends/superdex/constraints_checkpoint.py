"""Complete pin interpolation and riding state for the existing Host owner."""
import numpy as np
from ars.base.contracts.checkpoint import Field
from ars.world.physics.backends.superdex.constraints import HostConstraintPool

PIN_FIELDS = frozenset('constraints local pose start target progress duration'.split())


class HostPermanentBoundary:
    """Validate permanent construction semantics omitted by native saved state."""
    def __init__(self, host):
        self.host = host
        self.actor = host.entry['actor']
        self.fixed = self._selections()
        if not self.fixed:
            raise ValueError('permanent Host boundary owner has no fixed selection')
        nodes = sorted({node for _, _, indices in self.fixed for node in indices})
        if not nodes or nodes[0] < 0 or nodes[-1] >= len(host.entry['rest']):
            raise ValueError('invalid permanent Host boundary nodes')
        self.dofs = tuple(node * 3 + axis for node in nodes for axis in range(3))
        self.values = tuple(float(x) for x in host.entry['rest'][nodes].reshape(-1))
        self.check_live()

    def _selections(self):
        return tuple(sorted((s['entity'], s['name'], tuple(s['indices']))
                            for s in self.host.sets if s['fixed']))

    def check_live(self):
        if self.host.entry['actor'] is not self.actor or self._selections() != self.fixed:
            raise ValueError('permanent Host boundary owner or selection changed')
        indices = np.asarray(self.actor.get_boundary_condition_dof_indices())
        values = np.asarray(self.actor.get_boundary_condition_dof_values_world())
        if (indices.shape != (len(self.dofs),) or values.shape != (len(self.values),)
                or not np.array_equal(indices, self.dofs)
                or not np.isfinite(values).all() or not np.array_equal(values, self.values)):
            raise ValueError('permanent Host native boundary semantics changed')



class HostBoundaryCheckpoint:
    def __init__(self, host):
        self.host = host
        self.pool = host.checkpoint_pins
        if type(self.pool) is not HostConstraintPool or self.pool.host is not host:
            raise ValueError('Host checkpoint constraint owner missing')
        self.keys = tuple(self.pool.slots)
        self.slots = tuple(self.pool.slots[key] for key in self.keys)
        self.constraints = tuple(tuple(slot['constraints']) for slot in self.slots)
        self.fixed = [(key, slot['indices']) for key, slot in zip(self.keys, self.slots)]
        self.native_handles = tuple(tuple(int(c.get_handle().value) for c in values) for values in self.constraints)
        self.check_live()

    def check_live(self):
        h = self.host
        if h.checkpoint_pins is not self.pool or self.pool.host is not h or set(vars(self.pool)) != {'host', 'slots'}:
            raise ValueError('Host constraint owner replaced or extended')
        if tuple(self.pool.slots) != self.keys or set(h.pins) - set(self.keys):
            raise ValueError('Host constraint topology changed')
        selections = sorted((s for s in h.sets if not s['fixed']), key=lambda s: (s['entity'],s['name']))
        if [((s['entity'],s['name']),tuple(map(int,s['indices']))) for s in selections] != self.fixed:
            raise ValueError('Host declared constraint selection changed')
        for key, slot, constraints, handles, fixed in zip(self.keys, self.slots, self.constraints, self.native_handles, self.fixed):
            if (self.pool.slots[key] is not slot or set(slot) != {'indices', 'constraints'}
                    or slot['indices'] != fixed[1] or tuple(slot['constraints']) != constraints):
                raise ValueError('Host constraint slot replaced or changed')
            pin = h.pins.get(key)
            if pin is not None and (set(pin) not in (PIN_FIELDS, PIN_FIELDS | {'body'})
                    or tuple(pin['constraints']) != constraints):
                raise ValueError('unadapted Host pin fields or constraint bindings')
            if pin is not None:
                if any(type(pin[name]) is not int for name in ('progress','duration')) or ('body' in pin and type(pin['body']) is not int):
                    raise ValueError('invalid Host pin integer continuation state')
                for name in ('pose','start','target','local'):
                    value=pin[name];shape=(len(slot['indices']),3) if name=='local' else (7,)
                    if not isinstance(value,np.ndarray) or value.shape!=shape or value.dtype!=np.float64 or not np.isfinite(value).all():
                        raise ValueError('invalid Host pin array continuation state')
            for node, constraint, handle in zip(slot['indices'], constraints, handles, strict=True):
                if (int(constraint.get_handle().value) != handle or constraint.get_num_actors() != 1
                        or int(constraint.get_actor(0).get_handle().value) != int(h.entry['actor'].get_handle().value)
                        or tuple(constraint.get_dof_indices_for_actor(0)) != (node*3, node*3+1, node*3+2)
                        or constraint.get_stiffness() != (2000. if pin is not None else 0.)
                        or constraint.get_damping() != (10. if pin is not None else 0.)
                        or constraint.get_saturation() != -1.):
                    raise ValueError('Host constraint native identity or parameters changed')
        self.validate({f.name:np.frombuffer(f.data,dtype=f.dtype).reshape(f.shape) for f in self.capture()})

    def capture(self):
        n = len(self.keys)
        values = {'active':np.zeros(n,np.uint8), 'body':np.full(n,-1,np.int64), 'progress':np.zeros((n,2),np.int64)}
        for name in ('pose','start','target'):
            values[name] = np.zeros((n,7),np.float64);values[name][:,6] = 1.
        values['local'] = np.zeros((sum(len(slot['indices']) for slot in self.slots),3),np.float64)
        offset = 0
        for i,(key,slot) in enumerate(zip(self.keys,self.slots)):
            count=len(slot['indices']);pin=self.host.pins.get(key)
            if pin is not None:
                values['active'][i]=1;values['body'][i]=pin.get('body',-1)
                values['progress'][i]=[pin['progress'],pin['duration']]
                for name in ('pose','start','target'):values[name][i]=pin[name]
                values['local'][offset:offset+count]=pin['local']
            offset+=count
        return tuple(Field('superdex.pins.'+name,value.shape,value.dtype.str,value.tobytes()) for name,value in values.items())

    def validate(self, saved):
        v={name:saved['superdex.pins.'+name] for name in ('active','body','progress','pose','start','target','local')}
        used=set();offset=0
        for i,slot in enumerate(self.slots):
            active=v['active'][i];body=v['body'][i];progress,duration=v['progress'][i]
            if active not in (0,1) or not -1<=body<self.host.model.body_count:
                raise ValueError('invalid Host pin activation or riding body')
            if not 0<=progress<=duration<=10000*self.host.config.host.substeps or (active and duration<1):
                raise ValueError('invalid Host pin interpolation progress')
            for name in ('pose','start','target'):
                if abs(np.linalg.norm(v[name][i,3:])-1.)>1e-6:
                    raise ValueError('invalid Host pin quaternion')
            count=len(slot['indices'])
            if active:
                nodes=set(slot['indices'])
                if used & nodes:raise ValueError('overlapping active Host pins')
                used.update(nodes)
            elif body!=-1 or progress or duration or np.any(v['local'][offset:offset+count]):
                raise ValueError('inactive Host pin retains active continuation state')
            offset+=count
        if any(not np.isfinite(value).all() for value in v.values()):
            raise ValueError('nonfinite Host pin continuation state')

    def restore(self, saved):
        self.validate(saved)
        h=self.host;h.pins.clear();offset=0
        for i,(key,slot) in enumerate(zip(self.keys,self.slots)):
            active=bool(saved['superdex.pins.active'][i]);count=len(slot['indices'])
            self.pool.set_active(key,active)
            if active:
                pin=dict(constraints=list(slot['constraints']),local=saved['superdex.pins.local'][offset:offset+count].copy(),
                    progress=int(saved['superdex.pins.progress'][i,0]),duration=int(saved['superdex.pins.progress'][i,1]))
                for name in ('pose','start','target'):pin[name]=saved['superdex.pins.'+name][i].copy()
                body=int(saved['superdex.pins.body'][i])
                if body>=0:pin['body']=body
                h.pins[key]=pin
            offset+=count

    def require_action(self,name,payload):
        self.check_live()
        key=(payload['entity'],payload['set'])
        if key not in self.keys:raise ValueError('unknown or fixed Host boundary')
        active=key in self.host.pins
        if (name=='pin_particles')==active:raise ValueError('Host pin activation conflicts with action')
