"""One-substep delayed exchange using the existing MuJoCo owner."""
from dataclasses import replace
import numpy as np
import newton
import warp as wp
from ars.base.contracts.physics.coupling import FBA_MUJOCO
from ars.world.physics.coupling.wrench_feed import WrenchFeed


class FBACoupler:
    def __init__(self, model, rigid, soft, config):
        self.model, self.rigid, self.soft, self.config = model, rigid, soft, config
        from ..contact.compound import CompoundContacts
        self.compound = CompoundContacts(model,config.fba.contact_capacity,config.fba.memory_budget_bytes,soft._shape_radius_d)
        self.collision = newton.CollisionPipeline(model, broad_phase='nxn',
            soft_contact_max=config.fba.contact_capacity)
        self.contacts = self.collision.contacts()
        self.feed = WrenchFeed(model,FBA_MUJOCO,origin_mode=True)
        self.pending = np.zeros((model.body_count,6),dtype=np.float64)
        self.applied = np.zeros_like(self.pending)
        self.sample_index = 0
        self.pending_sample = -1
        self.samples = []
        self.valid = False
        self._rigid_graphs = {}
        self._collide_graphs = {}
        self._collide_warmed = set()
        self.boundaries = None
        from ..contact.surface import RigidSurfaceContacts
        self.surface = RigidSurfaceContacts(model) if soft.face_contacts and model.tri_count else None

    def notify_model_changed(self, flags):
        self.rigid.notify_model_changed(flags)
        self.soft.notify_model_changed(flags)

    def invalidate_graph(self):
        self._rigid_graphs.clear()
        self._collide_graphs.clear()

    def _collide_step(self, state_in):
        dev = wp.get_device(self.model.device)
        if not dev.is_cuda or self._collide_graphs is False:
            self.collision.collide(state_in, self.contacts)
            return
        key = (id(state_in), id(self.contacts))
        entry = self._collide_graphs.get(key)
        if entry is None:
            if key not in self._collide_warmed:
                self._collide_warmed.add(key)
                self.collision.collide(state_in, self.contacts)
                return
            if dev.stream.cuda_stream is None:
                dev.set_stream(wp.Stream(dev))
            try:
                with wp.ScopedCapture(device=dev) as capture:
                    self.collision.collide(state_in, self.contacts)
                graph = capture.graph
            except Exception:
                self._collide_graphs = False
                self.collision.collide(state_in, self.contacts)
                return
            if len(self._collide_graphs) >= 2:
                self._collide_graphs.clear()
            entry = (graph, (state_in, self.contacts))
            self._collide_graphs[key] = entry
        wp.capture_launch(entry[0])

    def _rigid_step(self, state_in, state_out, control, dt):
        rigid = self.rigid
        # Only this audited mode has a fixed host schedule. Newton still owns
        # control conversion, integration and state conversion in the graph.
        if (rigid.use_mujoco_cpu or rigid._update_data_interval != 1 or
                rigid.enable_sleeping or not rigid.mjw_model.opt.run_collision_detection):
            rigid.step(state_in, state_out, control, None, dt)
            return
        key = (id(state_in), id(state_out), id(control), float(dt),
               id(rigid.mjw_model), id(rigid.mjw_data))
        entry = self._rigid_graphs.get(key)
        if entry is None:
            # Capture schedules no physics. The public method advances its host
            # call counter once; replay below executes precisely that one step.
            counter = rigid._step
            try:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    rigid.step(state_in, state_out, control, None, dt)
            except Exception:
                rigid._step = counter
                raise
            if len(self._rigid_graphs) >= 2:
                self._rigid_graphs.clear()
            entry = (capture.graph, (state_in, state_out, control, rigid.mjw_model, rigid.mjw_data))
            self._rigid_graphs[key] = entry
        else:
            rigid._step += 1
        wp.capture_launch(entry[0])

    @property
    def mjw_data(self):
        return self.rigid.mjw_data

    def begin_control(self):
        self.samples = []

    def step(self, state_in, state_out, control, contacts, dt):
        self.valid = False
        enabled = self.config.fba_coupling.direction == 'two_way'
        self.feed.applied_impulse.zero_()
        self.feed.assign((self.pending / dt if enabled else np.zeros_like(self.pending)).astype(np.float32))
        self.feed.stage(state_in,dt)
        self.applied = self.feed.applied_impulse.numpy().astype(np.float64)
        self._collide_step(state_in)
        count = int(self.contacts.soft_contact_count.numpy()[0])
        if count > self.contacts.soft_contact_max:
            raise RuntimeError('FBA soft contact capacity overflow before solve')
        self.compound.repair(state_in,self.contacts,count)
        # Neither stage mutates the sampled rigid pose/velocity in state_in.
        self._rigid_step(state_in,state_out,control,dt)
        self.soft.set_external_boundary(state_out.body_q)
        self.soft.step(state_in,state_out,control,self.contacts,dt)
        reaction = self.soft.contact_reactions(dt=dt,sample_time=self.sample_index*dt)
        if not reaction.valid:
            raise RuntimeError('FBA final contact reactions unavailable')
        if self.surface is not None:
            correction = self.surface.correct(self.soft, state_in, state_out, dt)
            if correction is not None:
                shapes, points, forces = correction
                bodies = self.model.shape_body.numpy()[shapes]
                reaction = replace(reaction, shape_indices=np.r_[reaction.shape_indices, shapes],
                    body_indices=np.r_[reaction.body_indices, bodies], anchors=np.vstack((reaction.anchors, points)),
                    forces=np.vstack((reaction.forces, forces)),
                    origin_torques=np.vstack((reaction.origin_torques, np.cross(points, forces))))
        next_pending = reaction.body_impulses(self.model.body_count)
        self.samples.append(dict(sample_index=self.sample_index,sample_time_s=self.sample_index*dt,
            application_interval_s=[self.sample_index*dt,(self.sample_index+1)*dt],
            pending_application_interval_s=[(self.sample_index+1)*dt,(self.sample_index+2)*dt],
            applied_source_sample=self.pending_sample, sampled_impulse=next_pending.tolist(),
            pending_impulse=next_pending.tolist(),applied_impulse=self.applied.tolist(),
            shape_indices=reaction.shape_indices.tolist(),body_indices=reaction.body_indices.tolist(),
            anchors_world=reaction.anchors.tolist(),forces_world=reaction.forces.tolist(),
            torques_world_origin=reaction.origin_torques.tolist(),valid=True))
        self.pending[:] = next_pending
        self.pending_sample = self.sample_index
        self.sample_index += 1
        self.valid = True

    def reset(self, state, **kwargs):
        self.invalidate_graph()
        self.rigid.reset(state,**kwargs)
        self.soft.reset(state,**kwargs)
        self.pending.fill(0);self.applied.fill(0)
        self.feed.array.zero_();self.feed.applied_impulse.zero_()
        self.sample_index = 0;self.pending_sample = -1
        self.samples = [];self.valid = False

    def measurement(self):
        from copy import deepcopy
        return dict(direction=self.config.fba_coupling.direction,axes='world',
                    torque_reference='world_origin',impulse_units=['N*s','N*m*s'],
                    force_units=['N','N*m'],delay_substeps=1,valid=self.valid,
                    control_period_s=1/self.config.control_hz,substeps=self.config.substeps,
                    samples=deepcopy(self.samples))
