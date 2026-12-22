# SPDX-License-Identifier: Apache-2.0
"""Uniform Newton worlds; schedule and device ownership stay in Execution."""
from dataclasses import dataclass, replace
from typing import Any
import newton
import numpy as np
import warp as wp
from ars.base.contracts.physics.seam import FAULT_CONTROL, FAULT_NONFINITE, FAULT_OVERFLOW, MUJOCO_CAPACITY_BITS
from ars.world.physics.core.execution.controls import RobotControls
from ars.world.physics.core.execution.execution import Execution, stored_rounding
from ars.world.physics.core.execution.speed_bounds import impossible_speeds

# Per-world state columns of a batched reset / observation and the layout field giving their per-world width.
STATE_COLUMNS = (('body_q', 'bodies'), ('body_qd', 'bodies'), ('joint_q', 'coords'), ('joint_qd', 'dofs'))
CONTROL_COLUMNS = (('joint_target_q', 'targets'), ('joint_target_qd', 'dofs'), ('joint_f', 'dofs'), ('joint_act', 'dofs'))
# Per-world health signals, reduced on the device after every
# control step. PEAK columns are maxima (nonfinite: a count) since the last health_signals() call or that world's
# reset; NOW columns belong to the last step (ROBOT_CONTACT: a robot geom touched a free body). Fault bits:
# 1 = capacity overflow, 2 = invalid state (non-finite, or a robot speed beyond speed_bounds.impossible_speeds: a
# diverged world passes through speeds of 1e9 m/s and more before its first NaN), 4 = a non-finite actuator input was
# refused (the previous input stayed). PEAK_NONFINITE counts the invalid values of bit 2.
PEAK_NONFINITE, PEAK_SPEED, PEAK_UP, PEAK_DEPTH, PEAK_PAIR_A, PEAK_PAIR_B, PEAK_LIMIT, PEAK_ITER = range(8)
PEAK = wp.constant(8)
NOW_NONFINITE, NOW_CONTACTS, NOW_ENERGY, NOW_DEPTH, NOW_ROBOT_CONTACT = range(5)
NOW = wp.constant(5)
CAPACITY_BITS = wp.constant(MUJOCO_CAPACITY_BITS)


@wp.kernel
def _body_signals(bodies: int, free: wp.array(dtype=wp.uint8), contacted: wp.array(dtype=wp.uint8), mass: wp.array(dtype=float),
                  inertia: wp.array(dtype=wp.mat33), com: wp.array(dtype=wp.vec3), gravity: float, body_q: wp.array(dtype=wp.transform),
                  body_qd: wp.array(dtype=wp.spatial_vector), peak: wp.array(dtype=float), now: wp.array(dtype=float)):
    i = wp.tid()
    w = i // bodies
    q = body_q[i]
    qd = body_qd[i]
    if not (wp.isfinite(wp.transform_get_translation(q)) and wp.isfinite(wp.transform_get_rotation(q)) and wp.isfinite(qd)):
        wp.atomic_add(now, w * NOW + 0, 1.0)
        return
    if free[i] == wp.uint8(0):
        return
    v = wp.spatial_top(qd)
    omega = wp.spatial_bottom(qd)
    wp.atomic_max(peak, w * PEAK + 1, wp.length(v))
    if contacted[i] != wp.uint8(0):
        wp.atomic_max(peak, w * PEAK + 2, v[2])
    omega_body = wp.quat_rotate_inv(wp.transform_get_rotation(q), omega)
    energy = 0.5 * mass[i] * wp.dot(v, v) + 0.5 * wp.dot(omega_body, inertia[i] * omega_body) - mass[i] * gravity * wp.transform_point(q, com[i])[2]
    wp.atomic_add(now, w * NOW + 2, energy)


@wp.kernel
def _coord_signals(coords: int, lower: wp.array(dtype=float), upper: wp.array(dtype=float), joint_q: wp.array(dtype=float),
                   peak: wp.array(dtype=float), now: wp.array(dtype=float)):
    i = wp.tid()
    w = i // coords
    q = joint_q[i]
    if not wp.isfinite(q):
        wp.atomic_add(now, w * NOW + 0, 1.0)
        return
    excess = wp.max(lower[i] - q, q - upper[i])
    if excess > 0.0:
        wp.atomic_max(peak, w * PEAK + 6, excess)


@wp.kernel
def _dof_signals(dofs: int, bound: wp.array(dtype=float), joint_qd: wp.array(dtype=float), now: wp.array(dtype=float)):
    i = wp.tid()
    if not wp.isfinite(joint_qd[i]) or wp.abs(joint_qd[i]) > bound[i]:
        wp.atomic_add(now, (i // dofs) * NOW + 0, 1.0)


@wp.kernel
def _contact_signals(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int), dist: wp.array(dtype=float), geom: wp.array(dtype=wp.vec2i),
                     ngeom: int, geom_body: wp.array(dtype=int), free: wp.array(dtype=wp.uint8), robot: wp.array(dtype=wp.uint8),
                     contacted: wp.array(dtype=wp.uint8), now: wp.array(dtype=float)):
    i = wp.tid()
    if i >= nacon[0]:
        return
    w = worldid[i]
    wp.atomic_add(now, w * NOW + 1, 1.0)
    g = geom[i]
    a = geom_body[w * ngeom + g[0]]
    b = geom_body[w * ngeom + g[1]]
    involved = False
    robots = int(0)
    if a >= 0:
        if free[a] != wp.uint8(0):
            contacted[a] = wp.uint8(1)
            involved = True
        robots += int(robot[a])
    if b >= 0:
        if free[b] != wp.uint8(0):
            contacted[b] = wp.uint8(1)
            involved = True
        robots += int(robot[b])
    if involved and robots > 0:
        now[w * NOW + 4] = 1.0
    if involved and dist[i] < 0.0:
        wp.atomic_max(now, w * NOW + 3, -dist[i])


@wp.kernel
def _contact_pair(nacon: wp.array(dtype=int), worldid: wp.array(dtype=int), dist: wp.array(dtype=float), geom: wp.array(dtype=wp.vec2i),
                  ngeom: int, geom_body: wp.array(dtype=int), free: wp.array(dtype=wp.uint8), now: wp.array(dtype=float), peak: wp.array(dtype=float)):
    # The step's deepest free-body contact becomes the interval's deepest pair when it exceeds the running maximum.
    i = wp.tid()
    if i >= nacon[0]:
        return
    w = worldid[i]
    depth = -dist[i]
    if depth <= 0.0 or depth < now[w * NOW + 3] or depth <= peak[w * PEAK + 3]:
        return
    g = geom[i]
    a = geom_body[w * ngeom + g[0]]
    b = geom_body[w * ngeom + g[1]]
    involved = False
    if a >= 0:
        if free[a] != wp.uint8(0):
            involved = True
    if b >= 0:
        if free[b] != wp.uint8(0):
            involved = True
    if involved:
        peak[w * PEAK + 3] = depth
        peak[w * PEAK + 4] = float(g[0])
        peak[w * PEAK + 5] = float(g[1])


@wp.kernel
def _world_signals(overflow: wp.array(dtype=int), niter: wp.array(dtype=int), now: wp.array(dtype=float), peak: wp.array(dtype=float),
                   faults: wp.array(dtype=int)):
    w = wp.tid()
    bits = faults[w]
    if (overflow[w] & CAPACITY_BITS) != 0:
        bits = bits | 1
    nonfinite = now[w * NOW + 0]
    if nonfinite > 0.0:
        bits = bits | 2
        peak[w * PEAK + 0] = peak[w * PEAK + 0] + nonfinite
    faults[w] = bits
    peak[w * PEAK + 7] = wp.max(peak[w * PEAK + 7], float(niter[w]))


@wp.kernel
def _gather_rows(rows: wp.array(dtype=wp.int32), width: int, src: wp.array(dtype=Any), dst: wp.array(dtype=Any)):
    # dst row `world` (width elements) <- src row rows[world]; rows[world] < 0 leaves the world untouched.
    i = wp.tid()
    row = rows[i // width]
    if row >= 0:
        dst[i] = src[row * width + i % width]


@wp.kernel
def _gather_rows_pair(rows: wp.array(dtype=wp.int32), width: int, src: wp.array(dtype=Any), dst_0: wp.array(dtype=Any),
                      dst_1: wp.array(dtype=Any)):
    # _gather_rows into both state buffers in one launch.
    i = wp.tid()
    row = rows[i // width]
    if row >= 0:
        value = src[row * width + i % width]
        dst_0[i] = value
        dst_1[i] = value


@wp.kernel
def _clear_world_signals(rows: wp.array(dtype=wp.int32), mjw_overflow: wp.array(dtype=int), faults: wp.array(dtype=int),
                         peak: wp.array(dtype=float), count_reset: int, step: wp.int64, resets: wp.array(dtype=wp.int32),
                         reset_at: wp.array(dtype=wp.int64)):
    # Reset worlds start with no overflow, fault bits or peaks (the contacted flags are cleared per body). count_reset:
    # the reset is known only on the device (reset_where), so its world clock is folded in later from resets/reset_at.
    w = wp.tid()
    if rows[w] < 0:
        return
    mjw_overflow[w] = 0
    faults[w] = 0
    for k in range(PEAK):
        peak[w * PEAK + k] = 0.0
    if count_reset != 0:
        resets[w] = resets[w] + 1
        reset_at[w] = step


@wp.kernel
def _mask_rows(mask: wp.array(dtype=wp.bool), count: int, rows: wp.array(dtype=wp.int32), solver_mask: wp.array(dtype=wp.bool)):
    # Device mask -> row map (the world's own row, -1 = untouched) and the solver's (count + 1) world mask.
    w = wp.tid()
    if w == count:
        solver_mask[w] = False
        return
    selected = mask[w]
    solver_mask[w] = selected
    if selected:
        rows[w] = w
    else:
        rows[w] = -1


@wp.kernel
def _take_health(peak: wp.array(dtype=float), now: wp.array(dtype=float), faults: wp.array(dtype=int),
                 overflow: wp.array(dtype=int), overflow_out: wp.array(dtype=int), peak_out: wp.array(dtype=float), now_out: wp.array(dtype=float), faults_out: wp.array(dtype=int)):
    # Snapshot of one world's signals for the device view; the peaks restart, as after health_signals().
    w = wp.tid()
    for k in range(PEAK):
        peak_out[w * PEAK + k] = peak[w * PEAK + k]
        peak[w * PEAK + k] = 0.0
    for k in range(NOW):
        now_out[w * NOW + k] = now[w * NOW + k]
    faults_out[w] = faults[w]
    overflow_out[w] = overflow[w]


@wp.kernel
def _gather_rows_clamped(rows: wp.array(dtype=wp.int32), width: int, src: wp.array(dtype=wp.float32),
                         lower: wp.array(dtype=wp.float32), upper: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32),
                         faults: wp.array(dtype=wp.int32)):
    i = wp.tid()
    row = rows[i // width]
    if row >= 0:
        value = src[row * width + i % width]
        if wp.isfinite(value):
            dst[i] = wp.clamp(value, lower[i], upper[i])
        else:
            wp.atomic_or(faults, i // width, FAULT_CONTROL)


@dataclass(frozen=True)
class WorldLayout:
    count: int
    bodies: int
    shapes: int
    joints: int
    coords: int
    dofs: int
    targets: int

    def check_world(self,world):
        if type(world) is not int or not 0<=world<self.count:raise ValueError('invalid world_id')

    def span(self,world,field):
        self.check_world(world);width=getattr(self,field)
        return slice(world*width,(world+1)*width)

    def validate(self,model):
        for field,attribute in (('bodies','body_count'),('shapes','shape_count'),('joints','joint_count'),('coords','joint_coord_count'),('dofs','joint_dof_count')):
            if getattr(model,attribute)!=getattr(self,field)*self.count:raise ValueError('nonuniform world layout')
        if model.world_count!=self.count or len(model.joint_target_q)!=self.targets*self.count:raise ValueError('invalid world/target layout')
        for field,attribute in (('bodies','body_world_start'),('coords','joint_coord_world_start'),('dofs','joint_dof_world_start')):
            starts=getattr(model,attribute).numpy().tolist()
            if starts[:self.count+1]!=[i*getattr(self,field) for i in range(self.count+1)]:raise ValueError('noncontiguous world layout')


class WorldRobotControls(RobotControls):
    """Robot commands addressed to one world of a WorldExecution (world_id; None: world 0 under the execution's
    generation, else that world's generation)."""

    def set_joint_targets(self,effector_id,values,*,world_id=None,generation=None):
        if world_id is not None:self.execution.layout.check_world(world_id)
        with self.execution._access():
            self.execution._require_checkpoint_action()
            world_id=self.execution._generation_check(world_id,generation)
            binding=next((b for b in self.execution.bindings if b.effector_id==effector_id),None)
            if binding is None:raise ValueError('unknown effector_id')
            values=binding.validate(values,stored_rounding(self.execution.control.joint_target_q))
            for index,value in zip(binding.target_indices,values,strict=True):
                index+=world_id*self.execution.layout.targets
                self.execution.control.joint_target_q[index:index+1].assign([value])

    def set_joint_positions(self, instance, values, *, generation=None):
        raise ValueError('joint positions are not supported for multi-world executions')

    def set_actuator_controls(self, instance, values, *, world_id=None, generation=None):
        world_id = self.execution._generation_check(world_id, generation)
        super().set_actuator_controls(instance, values, world_id=world_id)


class WorldExecution(Execution):
    _robot_controls = WorldRobotControls
    _step_waits = False

    def __init__(self,*args,layout,**kwargs):
        self.layout=layout
        layout.validate(args[0])
        # Per-world clocks (read through world_steps / world_generations): control steps not yet added to every world,
        # and whether a device-side reset (reset_where) still has to be folded in.
        self._world_steps=[0]*layout.count;self._world_generations=[0]*layout.count;self._clock_steps=0;self._unfolded=False
        super().__init__(*args,batched_controls=True,**kwargs)
        device=self.model.device
        # The scene's initial control (targets, zero joint forces, home actuator inputs) next to the initial state.
        self._initial_control=self.model.control()
        for field,_ in CONTROL_COLUMNS:wp.copy(getattr(self._initial_control,field),getattr(self.control,field))
        self.actuators=len(self.control.mujoco.ctrl)//layout.count if self.model_bindings else 0
        if self.actuators:
            wp.copy(self._initial_control.mujoco.ctrl,self.control.mujoco.ctrl)
            lower,upper=np.full(len(self.control.mujoco.ctrl),-np.inf,np.float32),np.full(len(self.control.mujoco.ctrl),np.inf,np.float32)
            for binding in self.model_bindings:
                for name,index in binding.actuators.items():
                    if binding.ranges[name] is not None:lower[index],upper[index]=binding.ranges[name]
            self._policy_driven=len({name for (world,_),drive in self._legged.items() if world==0 for name in ((drive.binding.instance,m) for m in drive.motor)})
            self._ctrl_lower,self._ctrl_upper=wp.array(lower,device=device),wp.array(upper,device=device)
        self._all_rows=wp.array(np.arange(layout.count,dtype=np.int32),device=device)
        self._mjw=self.solver.mjw_data if self.config.solver=="mujoco" and device.is_cuda else None
        self._gravcomp_map=None
        model=self.model
        # Health signals: free (non-robot) bodies, robot bodies, limits per coordinate, MuJoCo geom -> body, running peaks, fault bits.
        free=np.zeros(model.body_count,np.uint8);types=model.joint_type.numpy();children=model.joint_child.numpy()
        free[children[types==int(newton.JointType.FREE)]]=1
        robots=tuple(b.instance+'/' for b in self.model_bindings)
        robot=np.array([label.startswith(robots) for label in model.body_label],np.uint8);free[robot!=0]=0
        self._free,self._robot=wp.array(free,device=device),wp.array(robot,device=device);self._contacted=wp.zeros(model.body_count,dtype=wp.uint8,device=device)
        lower,upper=np.full(model.joint_coord_count,-np.inf,np.float32),np.full(model.joint_coord_count,np.inf,np.float32)
        single=np.flatnonzero(np.isin(types,[int(newton.JointType.PRISMATIC),int(newton.JointType.REVOLUTE)]))
        qs,ds=model.joint_q_start.numpy()[single],model.joint_qd_start.numpy()[single]
        lower[qs],upper[qs]=model.joint_limit_lower.numpy()[ds],model.joint_limit_upper.numpy()[ds]
        self._limit_lower,self._limit_upper=wp.array(lower,device=device),wp.array(upper,device=device)
        self._peak=wp.zeros(layout.count*int(PEAK),dtype=wp.float32,device=device);self._now=wp.zeros(layout.count*int(NOW),dtype=wp.float32,device=device)
        self._fault_bits=wp.zeros(layout.count,dtype=wp.int32,device=device);self._zero_int=wp.zeros(layout.count,dtype=wp.int32,device=device)
        self.speed_bound=wp.array(impossible_speeds(self),dtype=wp.float32,device=device)
        self._contacted_zero=wp.zeros_like(self._contacted)
        # Reused by every reset: row maps (world -> source row, then world -> caller row; -1 = untouched) and the solver's
        # world mask. health_tensors() snapshots.
        self._reset_rows=wp.empty(2*layout.count,dtype=wp.int32,device=device);self._reset_mask=wp.empty(layout.count+1,dtype=wp.bool,device=device)
        cap=int(self.solver.mjw_model.opt.iterations) if self._mjw is not None else self.config.solver_iterations
        self._iteration_cap=wp.full(layout.count,cap,dtype=wp.int32,device=device)
        self._health_overflow=wp.zeros_like(self._fault_bits)
        self._health_peak=wp.zeros_like(self._peak);self._health_now=wp.zeros_like(self._now);self._health_faults=wp.zeros_like(self._fault_bits)
        # reset_where() bookkeeping on the device: resets per world and the global step of the last one.
        self._reset_count=wp.zeros(layout.count,dtype=wp.int32,device=device);self._reset_at=wp.zeros(layout.count,dtype=wp.int64,device=device)
        self._folded_count=np.zeros(layout.count,np.int32)
        if self._mjw is not None:
            shape_body=model.shape_body.numpy();g2s=self.solver.mjc_geom_to_newton_shape.numpy().reshape(layout.count,-1)
            self._ngeom=g2s.shape[1]
            self._geom_body=wp.array(np.where(g2s>=0,shape_body[np.maximum(g2s,0)],-1).reshape(-1).astype(np.int32),device=device)
        self._check_capacity()

    def _root_shape(self):
        return self.layout.count, self.layout.joints

    def step(self,count=1):
        with self._access():
            self._after_torch()
            before = self.step_count
            try:
                super().step(count)
            finally:
                # Preserve completed control steps even when a later step faults.
                self._clock_steps += self.step_count - before

    def _fold_clocks(self):
        if self._clock_steps:
            completed,self._clock_steps=self._clock_steps,0
            self._world_steps[:]=[s+completed for s in self._world_steps]
        if self._unfolded:
            # Worlds reset on the device restart their clock at the recorded global step; one copy each, on read only.
            self._unfolded=False
            with self._access(allow_fault=True):
                counts,at=self._reset_count.numpy(),self._reset_at.numpy()
            for world in np.flatnonzero(counts!=self._folded_count).tolist():
                self._world_generations[world]+=int(counts[world]-self._folded_count[world]);self._world_steps[world]=self.step_count-int(at[world])
            self._folded_count=counts

    @property
    def world_steps(self):
        """Completed control steps per world since its last reset (list, one int per world)."""
        self._fold_clocks()
        return self._world_steps

    @property
    def world_generations(self):
        """Per-world command generation (list); every reset of a world advances it."""
        self._fold_clocks()
        return self._world_generations

    def _generation_check(self,world_id,generation):
        # Without world_id the caller addresses world 0 with the global command generation.
        if world_id is None:
            if generation is not None and generation!=self.generation:raise ValueError('stale generation')
            return 0
        self.layout.check_world(world_id)
        if generation is not None and generation!=self.world_generations[world_id]:raise ValueError('stale world generation')
        return world_id

    def _physics_caps(self):
        caps=super()._physics_caps()
        return replace(caps,batched_observation=True,batched_reset_states=True,batched_controls=bool(self.model_bindings),
                       per_world_faults=True,per_world_params=self.config.solver=="mujoco" and self.model.device.is_cuda)

    def _check_capacity(self):
        """Per-world health reduction after each control step; capacity overflow and invalid state (non-finite, or an impossible
        robot speed) flag their world (``world_faults``) instead of latching the session. Before the signal buffers exist (Execution's warmup) the
        single-world check applies, so a scene whose declared capacity overflows at rest still fails to build."""
        if getattr(self,'_fault_bits',None) is None:return super()._check_capacity()
        layout,device,launch=self.layout,self.model.device,wp.launch
        self._now.zero_()
        launch(_body_signals,dim=self.model.body_count,inputs=[layout.bodies,self._free,self._contacted,self.model.body_mass,self.model.body_inertia,self.model.body_com,
                                                                 self.config.gravity,self.state_0.body_q,self.state_0.body_qd,self._peak,self._now],device=device)
        if layout.coords:launch(_coord_signals,dim=self.model.joint_coord_count,inputs=[layout.coords,self._limit_lower,self._limit_upper,self.state_0.joint_q,self._peak,self._now],device=device)
        if layout.dofs:launch(_dof_signals,dim=self.model.joint_dof_count,inputs=[layout.dofs,self.speed_bound,self.state_0.joint_qd,self._now],device=device)
        for (world,_),drive in self._legged.items():drive.flag(self._fault_bits,world)
        overflow=niter=self._zero_int
        if self._mjw is not None:
            d=self._mjw;contact=[d.nacon,d.contact.worldid,d.contact.dist,d.contact.geom,self._ngeom,self._geom_body,self._free]
            launch(_contact_signals,dim=int(d.naconmax),inputs=contact+[self._robot,self._contacted,self._now],device=device)
            launch(_contact_pair,dim=int(d.naconmax),inputs=contact+[self._now,self._peak],device=device)
            overflow,niter=d.overflow,d.solver_niter
        launch(_world_signals,dim=layout.count,inputs=[overflow,niter,self._now,self._peak,self._fault_bits],device=device)

    @property
    def world_faults(self):
        """Per-world fault bits (int32 numpy, FAULT_* bits) as of the last control step; reading them waits for the
        device. Bits stay set until that world's reset. health_tensors()['faults'] is the same on the device."""
        with self._access(allow_fault=True):
            return self._fault_bits.numpy()

    def _check_finite(self):
        pass  # per world, on the device (_check_capacity); solver_options.nonfinite applies to single-world sessions

    def health_signals(self):
        """Per-world health signals as host numpy arrays (HEALTH-GRADE section 2 names; first dimension = worlds), one
        device copy per call. Peak fields are maxima since the previous call or the world's reset (``nonfinite`` a
        count), the others describe the last control step. Capacities on MuJoCo-Warp: one contact pool shared by all
        worlds (``contact_capacity`` repeats it), constraint rows per world."""
        with self._access(allow_fault=True):
            count=self.layout.count;peak=self._peak.numpy().reshape(count,int(PEAK));now=self._now.numpy().reshape(count,int(NOW))
            if self._mjw is not None:
                d=self._mjw;overflow=d.overflow.numpy()&MUJOCO_CAPACITY_BITS;rows=d.nefc.numpy().astype(np.int32)
                nacon=int(d.nacon.numpy()[0])
                contact_capacity,row_capacity,iteration_cap=int(d.naconmax),int(d.njmax),int(self.solver.mjw_model.opt.iterations)
            else:
                overflow=rows=np.zeros(count,np.int32);nacon=contact_capacity=row_capacity=0;iteration_cap=self.config.solver_iterations
            if self._mjw is not None and (peak[:,PEAK_ITER]>=iteration_cap).any():self._warn_iterations(self.step_count)
            steps=np.array(self.world_steps,np.int64)
            out={'step':steps,'time_s':steps/self.config.control_hz,'nonfinite':peak[:,PEAK_NONFINITE].astype(np.int32),
                 'max_body_speed':peak[:,PEAK_SPEED],'max_body_up_speed':peak[:,PEAK_UP],'max_contact_depth':peak[:,PEAK_DEPTH],
                 'deepest_pair':np.where(peak[:,PEAK_DEPTH:PEAK_DEPTH+1]>0.,peak[:,PEAK_PAIR_A:PEAK_PAIR_B+1],-1).astype(np.int32),
                 'nacon':np.full(count,nacon,np.int32),
                 'contact_count':now[:,NOW_CONTACTS].astype(np.int32),'contact_capacity':np.full(count,contact_capacity,np.int32),
                 'constraint_count':rows,'constraint_capacity':np.full(count,row_capacity,np.int32),
                 'overflow_bits':overflow.astype(np.int32),'overflow_events':(overflow!=0).astype(np.int32),
                 'joint_limit_excess':peak[:,PEAK_LIMIT],'solver_iterations':peak[:,PEAK_ITER].astype(np.int32),
                 'solver_iterations_cap':np.full(count,iteration_cap,np.int32),'energy_j':now[:,NOW_ENERGY],'robot_contact':now[:,NOW_ROBOT_CONTACT]>0.,
                 'particle_max_speed':np.zeros(count,np.float32),'particle_max_edge_stretch':np.zeros(count,np.float32),
                 'det_downgraded':np.full(count,self.model.device.is_cuda)}
            self._peak.zero_()
            return out

    def mujoco_capacity(self,nconmax='allocated'):
        """Per-world MuJoCo-Warp capacity (None off the CUDA mujoco solver): the allocated njmax / nconmax, the formula
        bounds (ars.world.physics.core.assembly) for the allocated contact share (``nconmax``: for that share
        instead; None: the scene's declared or sized share), the bound ``report`` (assembly.capacity_report) and
        ``rows``, a torch view of the per-world constraint rows after the last step (nefc)."""
        if self._mjw is None:return None
        from ars.world.physics.core import assembly
        with self._access(allow_fault=True):
            d=self._mjw;allocated=int(d.naconmax)//max(1,int(d.nworld))
            report=assembly.capacity_report(self.model,self.config,nconmax=allocated if nconmax=='allocated' else nconmax)
            return dict(njmax=int(d.njmax),nconmax=allocated,njmax_bound=report['njmax_bound'],
                        nconmax_bound=report['nconmax_bound'],report=report,rows=wp.to_torch(d.nefc))

    def health_tensors(self):
        """health_signals() as device tensors, without a host copy: torch views with first dimension = worlds, valid
        until the next health_tensors() call. The per-world signal columns only (health_signals names, peaks as float32)
        plus ``faults``, the world_faults bits. Peaks restart as after health_signals()."""
        import torch
        with self._access(allow_fault=True):
            count,device=self.layout.count,self.model.device
            self._after_torch()
            overflow=self._mjw.overflow if self._mjw is not None else self._zero_int
            wp.launch(_take_health,dim=count,inputs=[self._peak,self._now,self._fault_bits,overflow,self._health_overflow,self._health_peak,self._health_now,self._health_faults],device=device)
            if device.is_cuda:torch.cuda.current_stream(device.ordinal).wait_stream(wp.stream_to_torch(device.stream))
            peak,now=wp.to_torch(self._health_peak).view(count,int(PEAK)),wp.to_torch(self._health_now).view(count,int(NOW))
            return {'nonfinite':peak[:,PEAK_NONFINITE],'max_body_speed':peak[:,PEAK_SPEED],'max_body_up_speed':peak[:,PEAK_UP],
                    'max_contact_depth':peak[:,PEAK_DEPTH],'deepest_pair':peak[:,PEAK_PAIR_A:PEAK_PAIR_B+1],
                    'joint_limit_excess':peak[:,PEAK_LIMIT],'solver_iterations':peak[:,PEAK_ITER],
                    'contact_count':now[:,NOW_CONTACTS],'energy_j':now[:,NOW_ENERGY],'robot_contact':now[:,NOW_ROBOT_CONTACT],
                    'overflow_bits':wp.to_torch(self._health_overflow),'solver_iterations_cap':wp.to_torch(self._iteration_cap),
                    'faults':wp.to_torch(self._health_faults)}

    def _worlds(self,world_ids):
        worlds=tuple(range(self.layout.count)) if world_ids is None else tuple(world_ids)
        if not worlds or len(set(worlds))!=len(worlds):raise ValueError('unique nonempty worlds required')
        for world in worlds:self.layout.check_world(world)
        return worlds

    def _rows(self,worlds,compact):
        """World -> source row (int32 per world, -1 = untouched): the world itself, or its position in ``worlds``."""
        if worlds is None or (not compact and len(worlds)==self.layout.count):return self._all_rows
        rows=np.full(self.layout.count,-1,np.int32)
        rows[list(worlds)]=np.arange(len(worlds)) if compact else list(worlds)
        return wp.array(rows,device=self.model.device)

    def _reset_maps(self,worlds):
        """A reset's device row maps (source row, caller row) and the solver's world mask, in the reused buffers: two
        stream-ordered copies, no allocation and no wait."""
        count,index=self.layout.count,list(worlds)
        maps=np.full(2*count,-1,np.int32);maps[index]=index;maps[[count+w for w in index]]=np.arange(len(index))
        mask=np.zeros(count+1,bool);mask[index]=True
        wp.copy(self._reset_rows,wp.array(maps,device='cpu'));wp.copy(self._reset_mask,wp.array(mask,dtype=wp.bool,device='cpu'))
        return self._reset_rows[:count],self._reset_rows[count:],self._reset_mask

    def _column(self,values,column,dst,count,*,keep=False):
        """Caller rows for one column as a flat Warp array of dst's dtype: a torch tensor or Warp array shaped like
        observe_tensors()[column] with ``count`` rows, on this device. ``keep``: Warp may read a torch tensor after the
        call returns, so its memory stays reserved until the Warp stream gets there."""
        width=len(dst)//self.layout.count
        if not isinstance(values,wp.array):
            values=values.contiguous()
            if dst.device.is_cuda:
                # Warp runs on its own stream: order its gather after the caller's pending torch work on the tensor.
                import torch
                dst.device.stream.wait_stream(wp.stream_from_torch(torch.cuda.current_stream(values.device)))
                if keep:values.record_stream(wp.stream_to_torch(dst.device.stream))
            values=wp.from_torch(values,dtype=dst.dtype) if hasattr(dst.dtype,'_length_') else wp.from_torch(values)
        if values.dtype!=dst.dtype or values.size!=count*width or values.device!=dst.device:
            raise ValueError(f'{column}: expected {count} rows of {width} {dst.dtype.__name__} on {dst.device}')
        return values.flatten() if values.ndim>1 else values

    def reset(self,world_ids=None,initial=None):
        """Reset worlds to the scene's initial state, or to caller rows: ``initial`` maps columns (body_q, body_qd,
        joint_q, joint_qd, ctrl) to arrays shaped like observe_tensors() with one row per world in ``world_ids``;
        columns not given keep the scene's initial values. One gather kernel per field, the solver reset per world.
        Stream-ordered: returns without waiting for the device; step() and observe_tensors() come after it in order.
        Caller tensors are kept alive until Warp has read them (record_stream), but that protects their memory only:
        do not change ``initial`` (or reset_where's ``mask``) in place before the next ordered read."""
        worlds=self._worlds(world_ids)
        if self.checkpoints_enabled:
            if initial is not None or set(worlds) != set(range(self.layout.count)):
                raise ValueError('checkpoint mode requires whole-world reset')
            return super().reset()
        # A latched fault (e.g. nonfinite state) is not attributed to one world.
        if self._fault is not None and set(worlds)!=set(range(self.layout.count)):
            raise ValueError('faulted execution requires whole-world reset')
        with self._access(allow_fault=True):
            self._after_torch()
            sources=self._sources(initial,len(worlds))
            rows,given,mask=self._reset_maps(worlds)
            steps,generations=self.world_steps,self.world_generations
            for world in worlds:steps[world]=0;generations[world]+=1
            self._apply_reset(rows,given,mask,sources,device_clock=False)
            self._fault=None

    def reset_where(self,mask,initial=None):
        """reset() of the worlds selected on the device, without the host knowing which: ``mask`` is a bool torch tensor
        (one per world) on this device, ``initial`` maps columns to arrays shaped like observe_tensors() with one row per
        world (rows of unselected worlds are ignored). Stream-ordered and never waits; world_steps / world_generations
        catch up when they are read. The global generation advances even when no world is selected."""
        if self.checkpoints_enabled:raise ValueError('checkpoint mode requires whole-world reset')
        if self._fault is not None:raise ValueError('faulted execution requires whole-world reset')
        with self._access():
            self._after_torch()
            count=self.layout.count
            selected=self._column(mask,'mask',self._reset_mask[:count],count,keep=True)
            sources=self._sources(initial,count)
            rows,solver_mask=self._reset_rows[:count],self._reset_mask
            wp.launch(_mask_rows,dim=count+1,inputs=[selected,count,rows,solver_mask],device=self.model.device)
            self._apply_reset(rows,rows,solver_mask,sources,device_clock=True)
            self._unfolded=True

    def _sources(self,initial,count):
        """Caller reset columns as flat Warp arrays, every one checked before the reset writes anything."""
        columns=dict(initial or {})
        if set(columns)-({c for c,_ in STATE_COLUMNS}|({'ctrl'} if self.actuators else set())):raise ValueError('unknown reset columns')
        sources={field:self._column(columns[field],field,getattr(self._initial,field),count,keep=True) for field,_ in STATE_COLUMNS if field in columns}
        if 'ctrl' in columns:sources['ctrl']=self._column(columns['ctrl'],'ctrl',self.control.mujoco.ctrl,count,keep=True)
        return sources

    def _apply_reset(self,rows,given,mask,sources,*,device_clock):
        """The reset kernels: ``rows`` selects the worlds (scene-initial row = the world, -1 = untouched), ``given`` maps
        them to rows of the caller ``sources``. device_clock: the host does not know the worlds (reset_where), so their
        clocks are recorded on the device and folded in when read."""
        count,device=self.layout.count,self.model.device
        def gather(src,dst,row_map):
            wp.launch(_gather_rows,dim=len(dst),inputs=[row_map,len(dst)//count,src,dst],device=device)
        # body_f is not restored: every substep starts by clearing the forces of both state buffers.
        for field,_ in STATE_COLUMNS:
            dst=getattr(self.state_0,field)
            src,row_map=(sources[field],given) if field in sources else (getattr(self._initial,field),rows)
            wp.launch(_gather_rows_pair,dim=len(dst),inputs=[row_map,len(dst)//count,src,dst,getattr(self.state_1,field)],device=device)
        for field,_ in CONTROL_COLUMNS:gather(getattr(self._initial_control,field),getattr(self.control,field),rows)
        if self.actuators:
            src,row_map=(sources['ctrl'],given) if 'ctrl' in sources else (self._initial_control.mujoco.ctrl,rows)
            gather(src,self.control.mujoco.ctrl,row_map)
        # flags=0: the solver clears its per-world warm-start, applied-force and activation buffers but leaves the
        # joint state the gathers just wrote (the default would put model.joint_q back). MuJoCo-Warp holds these
        # buffers once for both state buffers.
        self._root_kinematics()  # reset rows hold body poses at the scene's root frames (set_root_frames)
        for state in (self.state_0,) if self._mjw is not None else (self.state_0,self.state_1):self.solver.reset(state,world_mask=mask,flags=0)
        overflow=self._mjw.overflow if self._mjw is not None else self._zero_int
        wp.launch(_clear_world_signals,dim=count,inputs=[rows,overflow,self._fault_bits,self._peak,int(device_clock),self.step_count,
                                                         self._reset_count,self._reset_at],device=device)
        gather(self._contacted_zero,self._contacted,rows)
        self._state_written(mask)
        from ars.world.physics.control.stack import control_stack_of
        if (stack:=control_stack_of(self)) is not None:stack.reset_worlds(mask)  # interpolation holds the reset inputs; feed-forward forgets
        # Any world reset invalidates commands stamped with the previous global generation.
        self.generation+=1

    def set_controls(self,values,*,world_ids=None):
        """Batched actuator inputs of the imported robots: one row of ``actuators`` float32 per world in ``world_ids``
        (all worlds when None), torch tensor or Warp array on this device. Each input is clamped to its declared
        ctrlrange on the device; position actuators take joint position targets this way. A non-finite input is refused
        on the device: the actuator keeps its previous input and the world gets the fault bit FAULT_CONTROL. The motors
        of a robot driven by its gait policy (LeggedDrive) ignore their columns. Inputs of control-stack
        robots become joint_target waypoints (ramped at the stack's limits), the others are written directly."""
        if not self.actuators:raise ValueError('scene has no imported robot actuators')
        if self._policy_driven==self.actuators:
            raise ValueError('every actuator of this scene is driven by a gait policy (locomotion pack): set_controls has no '
                             'effect; command the base twist, or train on a pack without a locomotion policy')
        worlds=None if world_ids is None else self._worlds(world_ids)
        with self._access():
            self._require_checkpoint_action()
            ctrl=self.control.mujoco.ctrl
            src=self._column(values,'ctrl',ctrl,self.layout.count if worlds is None else len(worlds),keep=True)
            write=lambda:wp.launch(_gather_rows_clamped,dim=len(ctrl),inputs=[self._rows(worlds,True),self.actuators,src,self._ctrl_lower,self._ctrl_upper,ctrl,self._fault_bits],device=self.model.device)
            from ars.world.physics.control.stack import control_stack_of
            if (stack:=control_stack_of(self)) is None:return write()
            mask=None
            if worlds is not None:
                import torch
                mask=torch.zeros(self.layout.count,dtype=torch.bool,device=wp.device_to_torch(self.model.device))
                mask[list(worlds)]=True
            stack.route_ctrl_write(write,mask)  # stack-driven actuators: joint_target waypoints, ramped

    def world_param_labels(self):
        """Labels of one world's shapes and bodies, in the column order of set_world_params (the same in every world)."""
        layout=self.layout
        return dict(shapes=list(self.model.shape_label[:layout.shapes]),bodies=list(self.model.body_label[:layout.bodies]))

    def _world_param_arrays(self):
        """name -> (model array, per-world shape, notify flag) of every per-world model parameter."""
        import newton
        L,F,attrs=self.layout,newton.ModelFlags,self.model.mujoco
        table=dict(shape_mu=(self.model.shape_material_mu,(L.shapes,),F.SHAPE_PROPERTIES),
                   body_com=(self.model.body_com,(L.bodies,3),F.BODY_INERTIAL_PROPERTIES),
                   body_mass=(self.model.body_mass,(L.bodies,),F.BODY_INERTIAL_PROPERTIES),
                   body_inertia=(self.model.body_inertia,(L.bodies,3,3),F.BODY_INERTIAL_PROPERTIES),
                   body_gravcomp=(getattr(attrs,'gravcomp',None),(L.bodies,),F.BODY_INERTIAL_PROPERTIES),
                   joint_friction=(self.model.joint_friction,(L.dofs,),F.JOINT_DOF_FORCE_PROPERTIES),
                   joint_damping=(self.model.joint_damping,(L.dofs,),F.JOINT_DOF_FORCE_PROPERTIES),
                   joint_armature=(self.model.joint_armature,(L.dofs,),F.JOINT_DOF_INERTIAL_PROPERTIES))
        if self.actuators:
            table.update(actuator_gainprm=(attrs.actuator_gainprm,(self.actuators,10),F.ACTUATOR_PROPERTIES),
                         actuator_biasprm=(attrs.actuator_biasprm,(self.actuators,10),F.ACTUATOR_PROPERTIES),
                         actuator_forcerange=(attrs.actuator_forcerange,(self.actuators,2),F.ACTUATOR_PROPERTIES))
        return {name:(array,(L.count,*shape),flag) for name,(array,shape,flag) in table.items() if array is not None}

    def world_params(self):
        """Copies of the per-world model parameters set_world_params writes, each with a leading world dimension:
        shape_mu (shapes), body_com (bodies, 3), body_mass (bodies), body_inertia (bodies, 3, 3), body_gravcomp (bodies),
        joint_friction / joint_damping / joint_armature (dofs), actuator_gainprm / actuator_biasprm (actuators, 10) and
        actuator_forcerange (actuators, 2) of the imported robots' MuJoCo actuators."""
        import torch
        with self._access():
            if self.model.device.is_cuda:torch.cuda.current_stream(self.model.device.ordinal).wait_stream(wp.stream_to_torch(self.model.device.stream))
            return {name:wp.to_torch(array).view(shape).clone() for name,(array,shape,_) in self._world_param_arrays().items()}

    def set_world_params(self,**values):
        """Per-world model parameters (``per_world_params`` capability): float32 torch tensors on this device shaped as
        world_params() returns them, in world_param_labels() order (shapes, bodies) or the layout's dof and actuator
        order. The solver uses them from the next step on; a parameter not given stays as it is. Mass and inertia are
        written as given (scale both together); contact solref/solimp and geometry stay as built."""
        if not self._physics_caps().per_world_params:raise ValueError('this solver takes no per-world model parameters')
        if self.checkpoints_enabled:raise ValueError('per-world model parameters are not supported in checkpoint mode')
        import torch
        flags=0
        with self._access():
            arrays=self._world_param_arrays()
            if unknown:=sorted(set(values)-set(arrays)):raise ValueError(f'unknown per-world parameters {unknown} (known: {sorted(arrays)})')
            for name,given in values.items():
                if given is None:continue
                array,shape,flag=arrays[name]
                target=wp.to_torch(array).view(shape)
                if not isinstance(given,torch.Tensor) or tuple(given.shape)!=shape or given.dtype!=torch.float32 or given.device!=target.device:
                    raise ValueError(f'{name}: expected a float32 tensor {shape} on {target.device}')
                target.copy_(given)
                flags|=flag
            if flags:  # the copies run on the torch stream; the solver update on Warp's
                self._after_torch()
                self.solver.notify_model_changed(flags)

    def gravity_compensation(self):
        """(W, dofs) torch view of the joint forces the model's body gravity compensation applied in the last step
        (MuJoCo qfrc_gravcomp; zero for bodies without gravcomp), valid until the next step."""
        import torch
        if self._mjw is None:raise ValueError('gravity compensation forces need the MuJoCo-Warp solver')
        with self._access():
            if self._gravcomp_map is None:
                dofs=wp.to_torch(self.solver.mjc_dof_to_newton_dof)[0].long()   # MuJoCo dof -> world-0 Newton dof
                self._gravcomp_map=torch.argsort(dofs) if len(dofs)==self.layout.dofs and bool((torch.sort(dofs).values==torch.arange(self.layout.dofs,device=dofs.device)).all()) else False
            if self._gravcomp_map is False:raise ValueError('scene dofs do not map one-to-one onto MuJoCo dofs')
            torch.cuda.current_stream(self.model.device.ordinal).wait_stream(wp.stream_to_torch(self.model.device.stream))
            return wp.to_torch(self._mjw.qfrc_gravcomp)[:,self._gravcomp_map]

    def set_joint_forces(self,values):
        """Batched joint forces (W, dofs), float32 on this device: applied on top of the actuators at every step until
        set again (Newton control.joint_f); a reset puts the scene's initial values (zero) back for the reset worlds."""
        with self._access():
            self._require_checkpoint_action()
            target=self.control.joint_f
            wp.copy(target,self._column(values,'joint_f',target,self.layout.count,keep=True))
            from ars.world.physics.control.stack import control_stack_of
            stack=control_stack_of(self)
            for gravity in (stack.gravity.values() if stack is not None else ()):
                if gravity is not None:gravity.forget()  # its share was overwritten with the caller's forces

    def observe_tensors(self):
        """Device views of every world's current state, zero copy: torch tensors aliasing the live buffers, valid
        until the next step() or reset(). body_q (W, bodies, 7), body_qd (W, bodies, 6), joint_q (W, coords),
        joint_qd (W, dofs), ctrl (W, actuators; imported robots only). Per-world step and generation stay the
        ``world_steps`` / ``world_generations`` lists."""
        import torch
        with self._access():
            if self.model.device.is_cuda:torch.cuda.current_stream(self.model.device.ordinal).wait_stream(wp.stream_to_torch(self.model.device.stream))
            count=self.layout.count
            out={field:wp.to_torch(getattr(self.state_0,field)).view(count,getattr(self.layout,width),-1) if field.startswith('body') else wp.to_torch(getattr(self.state_0,field)).view(count,-1) for field,width in STATE_COLUMNS}
            if self.actuators:out['ctrl']=wp.to_torch(self.control.mujoco.ctrl).view(count,self.actuators)
            return out

    def snapshots(self):
        with self._access():
            wp.synchronize_device(self.model.device)
            arrays={field:getattr(self.state_0,field).numpy().tolist() for field in ('body_q','body_qd','joint_q','joint_qd')}
            targets=self.control.joint_target_q.numpy().tolist()
            results=[]
            from ars.world.physics.core.execution.health import effect_health
            health=effect_health(self.effects,self.state_0)  # the effects span every world: one row set, in each state
            steps,generations=self.world_steps,self.world_generations
            for world in range(self.layout.count):
                state={'schema':'ars.world-state.v3','world_id':world,'world_count':self.layout.count,'generation':generations[world],
                       'step':steps[world],'time_s':steps[world]/self.config.control_hz,'config_sha256':self.config.sha256,
                       'body_names':list(self.model.body_label[self.layout.span(world,'bodies')]),'effect_health':health}
                for field,width in (('body_q','bodies'),('body_qd','bodies'),('joint_q','coords'),('joint_qd','dofs')):state[field]=arrays[field][self.layout.span(world,width)]
                state['effectors']=[{'id':b.effector_id,'coordinates':list(b.coordinates),'dofs':list(b.dofs),'target_indices':list(b.target_indices),'targets':[targets[world*self.layout.targets+i] for i in b.target_indices]} for b in self.bindings]
                if self.model_bindings:
                    state.update(schema="ars.robot-state.v6", solver=self.config.solver,
                                 model_robots=self._model_snapshot(arrays, world, world*self.layout.coords, world*self.layout.dofs))
                results.append(state)
            return results

    def snapshot(self,world_id=0):
        self.layout.check_world(world_id)
        return self.snapshots()[world_id]
