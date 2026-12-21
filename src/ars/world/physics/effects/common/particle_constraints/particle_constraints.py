# SPDX-License-Identifier: Apache-2.0
"""Device-backed kinematic boundaries (the physics effect PARTICLE_CONSTRAINTS)."""
from ars.base.contracts.physics.effects import PARTICLE_CONSTRAINTS, Effect
import numpy as np
import warp as wp
from ars.base.contracts.validate import vector


@wp.kernel
def _hold_kernel(held: wp.array[wp.int32], offsets: wp.array[wp.vec3], count: wp.array[wp.int32],
                 body: int, inv_dt: float, body_q: wp.array[wp.transform],
                 particle_q: wp.array[wp.vec3], particle_qd: wp.array[wp.vec3]):
    slot = wp.tid()
    if slot < count[0]:
        particle = held[slot]
        previous = particle_q[particle]
        position = wp.transform_point(body_q[body], offsets[slot])
        velocity = (position - previous) * inv_dt
        particle_qd[particle] = velocity
        particle_q[particle] = position


@wp.kernel
def _advance_frame(start: wp.array[wp.transform], target: wp.array[wp.transform],
                   current: wp.array[wp.transform], progress: wp.array[wp.int32],
                   count: wp.array[wp.int32]):
    if count[0] == 0 or progress[1] == 0:
        return
    step = wp.min(progress[0] + 1, progress[1])
    alpha = float(step) / float(progress[1])
    a, b = start[0], target[0]
    current[0] = wp.transform(wp.lerp(wp.transform_get_translation(a),wp.transform_get_translation(b),alpha),
                              wp.quat_slerp(wp.transform_get_rotation(a),wp.transform_get_rotation(b),alpha))
    progress[0] = step


class ParticleConstraints(Effect):
    info = PARTICLE_CONSTRAINTS

    def __init__(self, model, bindings, *, substeps, commit):
        # substeps: native substeps per control step (a move lasts steps*substeps); commit: whether after_substep
        # writes the held particles (False when FBA commits them through its pin targets).
        self.model, self.substeps, self.commit = model, substeps, commit
        self.mass = model.particle_mass.numpy().copy()
        self.inv_mass = model.particle_inv_mass.numpy().copy()
        self.variable_mass = np.zeros(model.particle_count, dtype=bool)
        self.slots = {}
        for binding in bindings:
            indices = np.asarray(binding['indices'],dtype=np.int32)
            key = (binding['entity'],binding['name'])
            self.slots[key] = dict(indices=indices,fixed=binding['fixed'],active=False,
                held=wp.array(indices,dtype=wp.int32,device=model.device),
                offsets=wp.zeros(len(indices),dtype=wp.vec3,device=model.device),
                count=wp.zeros(1,dtype=wp.int32,device=model.device),
                start=wp.array([wp.transform_identity()],dtype=wp.transform,device=model.device),
                target=wp.array([wp.transform_identity()],dtype=wp.transform,device=model.device),
                pose=wp.array([wp.transform_identity()],dtype=wp.transform,device=model.device),
                progress=wp.zeros(2,dtype=wp.int32,device=model.device))

    def _slot(self, entity, name):
        try:return self.slots[(entity,name)]
        except KeyError as exc:raise ValueError('unknown particle set') from exc

    def _set_mass(self, slot, held):
        indices=slot['indices']
        for array, initial in ((self.model.particle_mass,self.mass),(self.model.particle_inv_mass,self.inv_mass)):
            values=array.numpy()
            fixed = indices[~self.variable_mass[indices]]
            values[fixed]=0. if held else initial[fixed]
            dynamic = indices[self.variable_mass[indices]]
            if len(dynamic) and array is self.model.particle_inv_mass:
                values[dynamic] = 0. if held else 1. / self.model.particle_mass.numpy()[dynamic]
            array.assign(values)

    def _pin(self, slot, states):
        if slot['active']:raise ValueError('particle set is already pinned')
        for other in self.slots.values():
            if other['active'] and np.intersect1d(slot['indices'],other['indices']).size:
                raise ValueError('particle sets overlap an active constraint')
        points=states[0].particle_q.numpy()[slot['indices']]
        centre=points.astype(np.float64).mean(axis=0).astype(np.float32)
        pose=np.concatenate((centre,np.asarray([0,0,0,1],dtype=np.float32))).reshape(1,7)
        for key in ('pose','start','target'):slot[key].assign(pose)
        slot['offsets'].assign(points-centre)
        slot['progress'].zero_()
        slot['count'].assign([len(slot['indices'])])
        slot['active']=True
        self._set_mass(slot,True)
        for state in states:
            q,qd=state.particle_q.numpy(),state.particle_qd.numpy()
            q[slot['indices']]=points;qd[slot['indices']]=0.
            state.particle_q.assign(q);state.particle_qd.assign(qd)

    def pin(self, entity, name, states):
        slot=self._slot(entity,name)
        self._pin(slot,states)
        return self.describe(entity,name)

    def move(self, entity, name, position, quaternion, steps, substeps):
        slot=self._slot(entity,name)
        if not slot['active'] or slot['fixed']:raise ValueError('move requires a transient pinned set')
        position=vector(position,3,'boundary.position')
        quaternion=vector(quaternion,4,'boundary.quaternion')
        if abs(sum(v*v for v in quaternion)-1)>1e-6:raise ValueError('boundary quaternion must be unit xyzw')
        if type(steps) is not int or not 1<=steps<=10000:raise ValueError('boundary steps must be in [1,10000]')
        wp.copy(slot['start'],slot['pose'])
        slot['target'].assign(np.asarray([(*position,*quaternion)],dtype=np.float32))
        slot['progress'].assign([0,steps*substeps])
        return self.describe(entity,name)

    def release(self, entity, name, states):
        slot=self._slot(entity,name)
        if slot['fixed']:raise ValueError('permanent fixed set cannot be released')
        if not slot['active']:raise ValueError('particle set is not pinned')
        self._release(slot,states)
        return self.describe(entity,name)

    def _release(self, slot, states):
        slot['count'].zero_();slot['progress'].zero_();slot['active']=False
        self._set_mass(slot,False)
        # Retain the last boundary velocity, including motion at mid-trajectory.
        for field in ('particle_q','particle_qd'):
            current=getattr(states[0],field).numpy()
            other=getattr(states[1],field).numpy()
            other[slot['indices']]=current[slot['indices']]
            getattr(states[1],field).assign(other)

    def release_transient(self, states):
        released=[]
        for key,slot in self.slots.items():
            if slot['active'] and not slot['fixed']:
                self._release(slot,states);released.append('/'.join(key))
        return released

    def reset(self, states):
        self.model.particle_mass.assign(self.mass)
        self.model.particle_inv_mass.assign(self.inv_mass)
        for slot in self.slots.values():
            slot['active']=False;slot['count'].zero_();slot['progress'].zero_()
        for slot in self.slots.values():
            if slot['fixed']:self._pin(slot,states)

    def start(self, states):
        self.reset(states)

    def after_substep(self, state, dt):
        if self.commit:
            self.write_targets(state.particle_q,state.particle_qd,dt)

    def boundary(self, action, entity, name, states, **values):
        if action=="pin":return self.pin(entity,name,states)
        if action=="move":return self.move(entity,name,substeps=self.substeps,**values)
        if action=="release":return self.release(entity,name,states)
        if action=="inspect":return self.describe(entity,name)
        raise ValueError("unknown particle boundary operation")

    def checkpoint(self, execution, providers):
        # Its masses and slots are particle state only where particles are checkpointed (VBD history or FBA).
        if 'particles' in providers or execution.config.fba is not None:
            from ars.world.physics.effects.common.particle_constraints.checkpoint import BoundaryCheckpoint
            return BoundaryCheckpoint(execution)
        return None

    def write_targets(self, positions, velocities, dt):
        """Advance core-owned frames and write final targets to caller-owned arrays."""
        # Slots and addresses are stable even while inactive: commands edit device data.
        for slot in self.slots.values():
            wp.launch(_advance_frame,dim=1,inputs=[slot['start'],slot['target'],slot['pose'],slot['progress'],slot['count']],device=self.model.device)
            wp.launch(_hold_kernel,dim=len(slot['indices']),
                inputs=[slot['held'],slot['offsets'],slot['count'],0,1./dt,slot['pose']],
                outputs=[positions,velocities],device=self.model.device)

    def describe(self, entity, name):
        slot=self._slot(entity,name)
        return dict(entity=entity,set=name,active=slot['active'],fixed=slot['fixed'],
                    indices=slot['indices'].tolist(),pose=slot['pose'].numpy()[0].tolist(),
                    target=slot['target'].numpy()[0].tolist(),progress=slot['progress'].numpy().tolist())
