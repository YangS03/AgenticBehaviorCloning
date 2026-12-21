# SPDX-License-Identifier: Apache-2.0
"""Single-world SuperDex stage (the physics effect HOST)."""
import logging
import numpy as np
from ars.base.contracts.physics.effects import HOST, Effect
from ars.base.contracts.physics.coupling import SUPERDEX_MUJOCO
from ars.world.physics.coupling.wrench_feed import WrenchFeed
from ars.world.physics.backends.superdex.feedback import WrenchAccumulator,compose,compose_many,lerp_pose,lerp_poses,quat_rotate
from ars.world.physics.backends.superdex.actors import build_actor

_threads=None


def initialize(threads):
    global _threads
    try:import superdex.physics as p
    except ImportError as exc:raise ImportError("SuperDex requires the optional [superdex] extra on Python 3.12") from exc
    if not p.is_initialized():p.initialize(num_worker_threads=threads);_threads=threads
    elif _threads is not None and threads!=_threads:logging.getLogger(__name__).info("SuperDex keeps first process thread count %s",_threads)
    return p


class Host(Effect):
    blocks_one_way_checkpoint = True
    info = HOST
    checks_every_step = True  # every exchange reads the host state
    checkpoint_particles = True  # the published host particles are Newton state
    boundary_transactional = False  # native setters: a rejected mutation may have changed part of the pins

    def __init__(self,model,config,sets,*,checkpoint_constraints=False):
        from ars.world.physics.backends.superdex.geometry import build_mirrors
        self.model,self.config,self.sets=model,config,sets
        self.physics=p=initialize(config.host.threads);self.scene=scene=p.create_scene('ars:deformable')
        self.checkpoint_pins=None
        self.measurement=None;self.sample_index=0;self.sample_reference=None
        self.states=();self.pins={};self.previous=None;self.teleport=True;self.closed=False;self.diverged=False
        try:
            scene.set_gravity([0.,0.,config.gravity]);self.entry=build_actor(p,scene,model,config,sets)
            self.mirrors=build_mirrors(p,scene,model)
            self.impulse_feedback=config.host.feedback=='contact_impulse'
            self.point_feedback=config.host.feedback in ('contact_points','contact_impulse')
            if self.point_feedback and not self.entry['contacts']:
                raise ValueError('contact_points feedback requires actual CONTACT_POINTS query support')
            self.mirror_handles={int(m['actor'].get_handle().value):m for m in self.mirrors}
            if len(self.mirror_handles)!=len(self.mirrors) or len({m['shape'] for m in self.mirrors})!=len(self.mirrors):
                raise ValueError('duplicate Host collision mirror')
            self.feed=WrenchFeed(model,SUPERDEX_MUJOCO,origin_mode=self.impulse_feedback);self.acc=WrenchAccumulator(model,alpha=config.host.alpha,dv_max=config.host.dv_max)
            if config.host.feedback!='off':self.entry['actor'].register_query(p.QueryType.TOTAL_CONTACT_FORCE)
            if checkpoint_constraints and any(not s['fixed'] for s in sets):
                from ars.world.physics.backends.superdex.constraints import HostConstraintPool
                self.checkpoint_pins=HostConstraintPool(self)
            self.rest=scene.capture_state()
        except Exception:
            p.destroy_scene(scene);self.closed=True;raise

    def transform(self,pose):
        p=self.physics
        return p.TransformRT(rotation=p.Quaternion(*[float(v) for v in pose[3:7]]),translation=[float(v) for v in pose[:3]])

    def attach(self,states):self.states=tuple(states)

    @property
    def exchange_substeps(self):return self.config.host.exchange_substeps

    @property
    def exchange_graph(self):
        # Interval impulse exchange replays captured native substep graphs (no eager fallback when graphs are on).
        return self.config.host.feedback=='contact_impulse' and self.config.host.exchange_substeps is not None

    def before_forces(self,state,dt):self.feed.stage(state,dt)

    def exchange(self,state,dt,index,count):
        if self.exchange_substeps is None:return self.tick(state,dt)
        previous=self.measurement['exchanges'] if index else []
        self.tick(state,dt,substeps=self.config.host.substeps//count,native_substeps=self.exchange_substeps,exchange_index=index)
        # The control step's measurement: one row per exchange interval so far (complete after the last).
        self.measurement=dict(control_period_s=1./self.config.control_hz,native_substeps=self.config.substeps,
            host_substeps=self.config.host.substeps,exchanges=[*previous,self.measurement])

    def tick(self,state,dt,*,substeps=None,native_substeps=None,exchange_index=0):
        host_steps=self.config.host.substeps if substeps is None else substeps
        applied=self.acc.output.copy()
        applied_reference=None if self.sample_reference is None else self.sample_reference.copy()
        applied_origin=self.feed.array.numpy().astype(np.float64) if self.impulse_feedback else None
        actual_impulse=self.feed.applied_impulse.numpy().astype(np.float64) if self.impulse_feedback else None
        impulse=np.zeros((self.model.body_count,6),dtype=np.float64) if self.impulse_feedback else None
        poses=state.body_q.numpy().astype(np.float64)
        old=poses if self.teleport or self.previous is None else self.previous
        for step in range(host_steps):
            fraction=(step+1)/host_steps
            swept=lerp_poses(old,poses,fraction)
            moving=[m for m in self.mirrors if m['body']>=0]
            placed=compose_many(np.asarray([swept[m['body']] for m in moving]),np.asarray([m['local'] for m in moving]))
            for mirror,pose in zip(moving,placed):
                if self.teleport or not np.array_equal(pose,mirror['prev']):
                    mirror['actor'].set_root_transform(self.transform(pose));mirror['prev']=pose.copy()
                    if self.teleport:mirror['actor'].set_velocity([0.,0.,0.],[0.,0.,0.])
            for pin in self.pins.values():
                if 'body' in pin:
                    pose=swept[pin['body']];targets=np.asarray([pose[:3]+quat_rotate(pose[3:],v) for v in pin['local']])
                else:
                    pin['progress']=min(pin['progress']+1,pin['duration'])
                    pose=lerp_pose(pin['start'],pin['target'],pin['progress']/pin['duration']);pin['pose']=pose
                    targets=np.asarray([pose[:3]+quat_rotate(pose[3:],v) for v in pin['local']])
                for constraint,target in zip(pin['constraints'],targets,strict=True):constraint.set_target_position(target.tolist())
            self.scene.step(dt/host_steps)
            if self.impulse_feedback:
                if 'DIVERGED' in str(self.scene.get_solver_stats().convergence_status):
                    self.diverged=True;raise RuntimeError('SuperDex diverged inside impulse interval')
                self.acc.begin();self._point_wrenches(swept)
                value=self.acc.raw
                centres=np.asarray([pose[:3]+quat_rotate(pose[3:],com) for pose,com in zip(swept,self.acc.centres)])
                value[:,3:]+=np.cross(centres,value[:,:3])
                if not np.isfinite(value).all():raise RuntimeError('SuperDex nonfinite substep wrench')
                impulse+=value*(dt/host_steps)
        self.previous=poses.copy();self.teleport=False
        self.diverged='DIVERGED' in str(self.scene.get_solver_stats().convergence_status)
        self.acc.begin()
        if not self.diverged and self.impulse_feedback:
            for body in range(self.model.body_count):
                self.acc.add(body,impulse[body,:3]/dt,np.zeros(3),poses[body],torque=impulse[body,3:]/dt)
        elif not self.diverged and self.point_feedback:
            self._point_wrenches(poses)
        elif not self.diverged and self.config.host.feedback!='off':
            for mirror in moving:
                force=-np.asarray(self.entry['actor'].get_contact_force_from_actor_world(mirror['actor']),dtype=np.float64)
                if np.any(force):self.acc.add_at_shape(mirror['body'],force,poses[mirror['body']],mirror['local'])
        # Keep the velocity-increment budget per control period when exchange is refined.
        shaping_dt=1./self.config.control_hz if self.config.host.exchange_substeps is not None else dt
        shaped=self.acc.shape(shaping_dt,torque_max=self.config.host.torque_max)
        if not np.isfinite(self.acc.raw).all() or not np.isfinite(shaped).all():
            raise RuntimeError("SuperDex nonfinite feedback")
        prepared_origin=None
        if self.impulse_feedback:
            prepared_origin=shaped.copy()
            centres=np.asarray([pose[:3]+quat_rotate(pose[3:],com) for pose,com in zip(poses,self.acc.centres)])
            prepared_origin[:,3:]+=np.cross(centres,prepared_origin[:,:3])
        self.feed.assign(prepared_origin if self.impulse_feedback else shaped)
        q=np.ascontiguousarray(np.asarray(self.entry['read']()).reshape(-1,3),dtype=self.entry['prev'].dtype)
        qd=np.ascontiguousarray((q-self.entry['prev'])*(1./dt),dtype=np.float32)
        for target in self.states:
            target.particle_q.assign(q.astype(np.float32));target.particle_qd.assign(qd.astype(np.float32))
        self.entry['prev']=q.copy()
        if self.diverged:raise RuntimeError("SuperDex diverged; contact records are invalid")
        if not np.isfinite(q).all() or not np.isfinite(qd).all():raise RuntimeError("SuperDex nonfinite state")
        reference=np.asarray([pose[:3]+quat_rotate(pose[3:],com) for pose,com in zip(poses,self.acc.centres)])
        end=(self.sample_index+1)*dt
        self.measurement=dict(
            sample_index=self.sample_index, exchange_index=exchange_index, host_interval_s=[self.sample_index*dt,end],
            sample_interval_s=[end,end], sampling='endpoint_query_not_interval_average',
            application_interval_s=[self.sample_index*dt,end], next_application_interval_s=[end,end+dt],
            applied_source_sample_index=self.sample_index-1 if self.sample_index else None,
            raw=self.acc.raw.tolist(), processed=self.acc.ema.tolist(), prepared=self.acc.output.tolist(),
            applied=applied.tolist(), sample_reference_world=reference.tolist(),
            applied_source_reference_world=applied_reference.tolist() if applied_reference is not None else None,
            axes='world', wrench_order='force_torque', units=['N','N*m'],
            sampled_torque_reference='sampled_body_com', applied_torque_reference='instantaneous_body_com',
            precision='contact_points_pos_b_approx' if self.point_feedback else 'shape_origin_resultant', valid=True, feedback_enabled=self.config.host.feedback!='off',
            native_substeps=self.config.substeps if native_substeps is None else native_substeps, host_substeps=host_steps,
            contact_pairs=[dict(shape=m['shape'],body=m['body']) for m in moving])
        if self.impulse_feedback:
            self.measurement.update(sample_interval_s=[self.sample_index*dt,end],sampling='substep_endpoint_quadrature_average',
                applied_torque_reference='instantaneous_body_com_from_fixed_origin',
                impulse=dict(reference_world=[0.,0.,0.],units=['N*s','N*m*s'],substep_dt_s=dt/host_steps,
                    raw_world_origin=impulse.tolist(),prepared_wrench_world_origin=prepared_origin.tolist(),
                    applied_wrench_world_origin=applied_origin.tolist(),actual_applied_world_origin=actual_impulse.tolist()))
            self.feed.applied_impulse.zero_()
        self.sample_reference=reference.copy();self.sample_index+=1
        if hasattr(self,"_checkpoint_queries_valid"):self._checkpoint_queries_valid=True

    def _point_wrenches(self, poses):
        """Accumulate each queried pair once, without multiplying its area weight."""
        mine=int(self.entry['actor'].get_handle().value)
        for contact in self.entry['actor'].get_contact_points_world():
            a,b=int(contact.actor_a.value),int(contact.actor_b.value)
            if (a==mine)==(b==mine):raise RuntimeError('unexpected Host contact ownership')
            mirror=self.mirror_handles.get(b if a==mine else a)
            if mirror is None:raise RuntimeError('unmapped Host contact actor')
            body=mirror['body']
            if body<0:continue
            # Force is on actor_a. pos_b is the engine's approximate other-side point.
            force=np.asarray(contact.force,dtype=np.float64)*(-1 if a==mine else 1)
            point=np.asarray(contact.pos_b if a==mine else contact.pos_a,dtype=np.float64)
            self.acc.add(body,force,point,poses[body])

    def reset(self,states=()):
        self.release_transient()
        self.scene.restore_state(self.rest,release_immediately=False);self.scene.step(0.)
        q=np.asarray(self.entry['read']()).reshape(-1,3)
        self.entry['prev']=np.ascontiguousarray(q,dtype=self.entry['prev'].dtype).copy()
        for state in self.states:state.particle_q.assign(q.astype(np.float32));state.particle_qd.zero_()
        self.previous=None;self.teleport=True;self.diverged=False;self.feed.assign(self.acc.zero())
        self.measurement=None;self.sample_index=0;self.sample_reference=None
        if self.impulse_feedback:self.feed.applied_impulse.zero_()

    def boundary(self,action,entity,name,states,**values):
        if entity!=self.entry['name']:raise ValueError("unknown host entity")
        selection=next((s for s in self.sets if s['entity']==entity and s['name']==name),None)
        if selection is None:raise ValueError("unknown host particle set")
        key=(entity,name);pin=self.pins.get(key)
        if action=='inspect':
            pose=pin['pose'] if pin is not None else np.r_[self.entry['rest'][selection['indices']].mean(axis=0),[0.,0.,0.,1.]]
            return dict(entity=entity,set=name,fixed=selection['fixed'],active=selection['fixed'] or pin is not None,indices=selection['indices'],
                pose=pose.tolist(),target=(pin['target'] if pin is not None else pose).tolist(),
                progress=[pin['progress'],pin['duration']] if pin is not None else [0,0])
        if selection['fixed']:raise ValueError("permanent host boundary cannot be changed")
        if action=='pin':
            if pin is not None:raise ValueError("set already pinned")
            occupied={i for s in self.sets if s['fixed'] or (s['entity'],s['name']) in self.pins for i in s['indices']}
            if occupied.intersection(selection['indices']):raise ValueError("overlapping active host set")
            points=states[0].particle_q.numpy()[selection['indices']].astype(np.float64);centre=points.mean(axis=0);constraints=[]
            try:
                if self.checkpoint_pins is not None:
                    constraints=self.checkpoint_pins.acquire(key,points)
                else:
                    for node,target in zip(selection['indices'],points):
                        constraints.append(self.scene.create_deformable_node_position_constraint(stiffness=2000.,damping=10.,saturation=-1.,node_index=int(node),position=target.tolist(),actor=self.entry['actor'].get_handle()))
            except Exception:
                if self.checkpoint_pins is not None:self.checkpoint_pins.deactivate(key)
                else:
                    for c in constraints:self.scene.destroy_constraint(c)
                raise
            pose=np.r_[centre,[0.,0.,0.,1.]]
            self.pins[key]=dict(constraints=constraints,local=points-centre,pose=pose,start=pose.copy(),target=pose.copy(),progress=0,duration=1)
        elif action=='release':
            if pin is None:raise ValueError("set is not pinned")
            if self.checkpoint_pins is not None:self.checkpoint_pins.deactivate(key)
            else:
                for constraint in pin['constraints']:self.scene.destroy_constraint(constraint)
            del self.pins[key]
        elif action=='move':
            if pin is None:raise ValueError("set is not pinned")
            if 'body' in pin:raise ValueError("release riding set before independent movement")
            from ars.base.contracts.validate import vector
            position=vector(values['position'],3,'position');rotation=vector(values['quaternion'],4,'quaternion')
            if abs(sum(v*v for v in rotation)-1)>1e-6 or type(values['steps']) is not int or values['steps']<1:raise ValueError("invalid host move")
            pin.update(start=pin['pose'].copy(),target=np.r_[position,rotation],progress=0,duration=values['steps']*self.config.host.substeps)
        elif action=='ride':
            if pin is None:raise ValueError("pin set before riding")
            names=list(self.model.body_label)
            if values['body'] not in names:raise ValueError("unknown rigid body")
            body=names.index(values['body']);local=np.asarray(values['local'],dtype=np.float64)
            if local.shape!=(len(pin['constraints']),3) or not np.isfinite(local).all():raise ValueError("one finite local offset per node required")
            pin.update(body=body,local=local.copy())
        else:raise ValueError("unknown host boundary operation")
        return self.boundary('inspect',entity,name,states)

    def release_transient(self,states=()):
        names=[]
        for key,pin in self.pins.items():
            if self.checkpoint_pins is not None:self.checkpoint_pins.deactivate(key)
            else:
                for constraint in pin['constraints']:self.scene.destroy_constraint(constraint)
            names.append('/'.join(key))
        self.pins.clear();return names

    def contact_points(self,entity):
        if not getattr(self,"_checkpoint_queries_valid",True):
            raise ValueError("Host contact queries unavailable until the next positive completed step")
        if entity!=self.entry['name']:raise ValueError("unknown host entity")
        if not self.entry['contacts']:raise ValueError("SuperDex actor does not support CONTACT_POINTS; aggregate force is not a substitute")
        if self.diverged:raise RuntimeError("diverged contact records are invalid")
        actor=self.entry['actor'];mine=int(actor.get_handle().value)
        bodies={int(m['actor'].get_handle().value):m['body'] for m in self.mirrors}
        out={k:[] for k in ('pos','normal','force','v_soft','v_other','area','gap','body')}
        for c in actor.get_contact_points_world():
            first=int(c.actor_a.value)==mine;other=int(c.actor_b.value if first else c.actor_a.value)
            for key,value in (('pos',c.pos_a if first else c.pos_b),('normal',np.asarray(c.normal)*(1 if first else -1)),('force',np.asarray(c.force)*(1 if first else -1)),('v_soft',c.point_velocity_a if first else c.point_velocity_b),('v_other',c.point_velocity_b if first else c.point_velocity_a)):
                out[key].append(np.asarray(value,dtype=np.float64).tolist())
            out['area'].append(float(c.int_weight));out['gap'].append(float(c.distance));out['body'].append(bodies.get(other,-2))
        return out

    @property
    def supports_static_edits(self):return bool(self.config.cloths)

    def sync_static_pose(self, index, pose):
        for mirror in self.mirrors:
            if mirror['shape'] == index:
                mirror['local'] = np.array(pose, dtype=float)
                mirror['prev'] = mirror['local'].copy()
                mirror['actor'].set_root_transform(self.transform(mirror['local']))
                mirror['actor'].set_velocity([0.,0.,0.], [0.,0.,0.])

    def diagnostics(self):
        return {"backend":"superdex","graph_scope":"native only","substeps":self.config.host.substeps}

    def checkpoint(self, execution, providers):
        if 'mujoco' in providers and 'one_way' not in providers:
            from ars.world.physics.backends.superdex.checkpoint import SuperDexCheckpoint
            return SuperDexCheckpoint(execution, providers['mujoco'])
        return None

    def actor_state(self):
        actor=self.entry['actor'];displacements=np.asarray(actor.get_displacements()).reshape(len(self.entry['rest']),-1)
        return dict(backend='superdex',kind=self.entry['kind'],name=self.entry['name'],rest=self.entry['rest'].tolist(),
            triangles=self.entry['triangles'],tets=self.entry['tets'],displacements=displacements.tolist(),
            feedback=self.feed.array.numpy().tolist(),contact_points_supported=self.entry['contacts'],diverged=self.diverged,
            material=dict(young=self.config.host.young,poisson=self.config.host.poisson,thickness=self.config.host.thickness))

    def close(self):
        if not self.closed:
            try:self.release_transient()
            finally:
                try:self.scene.release_state(self.rest)
                finally:
                    try:self.physics.destroy_scene(self.scene)
                    finally:self.closed=True
