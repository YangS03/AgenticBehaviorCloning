# SPDX-License-Identifier: Apache-2.0
"""Execution: the single-world physics owner (double buffers, step schedule, CUDA graph, faults)."""
from ars.base.contracts.physics.effects import HOOKS, Effect, effect
from ars.base.contracts.physics.seam import MUJOCO_CAPACITY_BITS, MUJOCO_WARP_STEP_CARRY, active_command
from contextlib import contextmanager
import threading, traceback
import newton
import warp as wp

from .convergence import IterationLimit
from .graphs import GraphOwner

device_lock = threading.RLock()


def activation_slots(mj_model):
    """Per actuator, the activation entry a state write sets to the actuator's ctrl and the one it zeroes (-1: none).
    A filter's state is its input; a MuJoCo 4 PID's slew state (slewmax > 0) is its effective setpoint and its
    integral state (ki != 0, last) starts at zero (ars.world.robots.actuators.pid)."""
    import mujoco
    import numpy as np
    setpoint, zero = np.full(mj_model.nu, -1, np.int32), np.full(mj_model.nu, -1, np.int32)
    for a in range(mj_model.nu):
        adr, count = int(mj_model.actuator_actadr[a]), int(mj_model.actuator_actnum[a])
        if adr < 0 or count == 0: continue
        if int(mj_model.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_PID):
            setpoint[a] = adr
            continue
        if mj_model.actuator_dynprm[a][1] > 0:
            setpoint[a] = adr
        if mj_model.actuator_gainprm[a][0] != 0:
            zero[a] = adr + count - 1
    return setpoint, zero


def _required(factory, name):
    if factory is None:
        raise ValueError(name + ' factory required; compile_scene injects the physics owners')
    return factory


class _MuJoCoCapacityOverflow(RuntimeError):
    def __init__(self, message, row, worlds):
        super().__init__(message)
        from ars.base.sim.health import grade
        self.health = grade([row], worlds=worlds)


class StoredValues:
    """Value -> what a Warp array of this dtype actually stores (monotonic rounding), with the dtype read from the
    destination buffer at call time. Range checks compare value and bounds through it, so a value read back from
    the buffer after a validated write always validates again (a bound the dtype cannot represent exactly is
    stored, and read back, as its nearest representable value). `text` formats a value as that dtype prints it."""
    def __init__(self, array):
        import numpy as np
        self._np = np
        self.cast = np.dtype(wp.dtype_to_numpy(array.dtype)).type

    def __call__(self, value):
        with self._np.errstate(over='ignore'):
            return float(self.cast(value))

    def text(self, value):
        with self._np.errstate(over='ignore'):
            return str(self.cast(value))


def stored_rounding(array):
    return StoredValues(array)


class _CheckpointPort:
    """base.contracts.physics.seam.CheckpointPort over one Execution's SceneCheckpoints owner (owner thread only)."""
    __slots__ = ('_execution',)

    def __init__(self, execution):
        self._execution = execution

    @property
    def gates_file_scope(self):
        owner = self._execution._checkpoints
        return bool(owner.particles or (owner.mujoco and owner.mujoco.warp))

    def require_action(self, action):
        self._execution._checkpoints.require_action(action)

    def validate(self, checkpoint):
        e = self._execution
        with e._access():
            e._checkpoints.validate(checkpoint)

    def bind_operation(self, transaction):
        self._execution._checkpoint_operation = transaction

    def publication_failed(self, error):
        e = self._execution
        e._record_fault('checkpoint_publication', error)


MUJOCO_C_FULL_WARNINGS = ('mjWARN_CONTACTFULL', 'mjWARN_CNSTRFULL')


def mujoco_warning():
    import mujoco
    return mujoco.mjtWarning


@wp.kernel
def _keep_overflow(kept: wp.array(dtype=int), overflow: wp.array(dtype=int)):
    w = wp.tid()
    overflow[w] = overflow[w] | kept[w]


@wp.kernel
def _clear_world_rows(mask: wp.array(dtype=bool), selected: bool, rows: wp.array2d(dtype=float)):
    # Zero the rows (one per world) of the selected worlds; every world when selected is False.
    world, i = wp.tid()
    if not selected or mask[world]:
        rows[world, i] = 0.0


@wp.kernel
def _root_body_frames(joints: int, roots: wp.array(dtype=wp.int32), bodies: wp.array(dtype=wp.int32), joint_X_p: wp.array(dtype=wp.transform),
                      joint_X_c: wp.array(dtype=wp.transform), body_pos: wp.array2d(dtype=wp.vec3), body_quat: wp.array2d(dtype=wp.quat)):
    # MuJoCo frame of a jointed root body (hinge/slide on the world) from its Newton joint frames, as Newton compiles it
    # (SolverMuJoCo update_joint_transforms_kernel): body = X_p * inv(X_c); MuJoCo quaternions are wxyz.
    w, k = wp.tid()
    j = w * joints + roots[k]
    tf = joint_X_p[j] * wp.transform_inverse(joint_X_c[j])
    q = wp.transform_get_rotation(tf)
    body_pos[w, bodies[k]] = wp.transform_get_translation(tf)
    body_quat[w, bodies[k]] = wp.quat(q[3], q[0], q[1], q[2])


class Execution(GraphOwner, IterationLimit):
    # step() waits for the device after every control step. WorldExecution does not wait at all: its faults stay per
    # world on the device, and every later read is ordered after the step (host copies wait, observe_tensors() and
    # health_tensors() order the torch stream).
    _step_waits = True
    # Live physics effects (base.contracts.physics.effects) in schedule order, per hook the bound methods of the
    # effects that override it, fixed when they are built, and keyword arguments effects add to solver.step. They stay
    # class defaults (no instance fields) when a scene has no effects.
    effects = ()
    solve_options = {}
    # The RobotControls class of Execution.robots (WorldExecution: per-world commands); None: RobotControls.
    _robot_controls = None
    _before_control_hooks = _before_forces_hooks = _before_substep_hooks = _before_solve_hooks = _after_substep_hooks = ()
    _exchange_hooks = _after_control_hooks = _check_hooks = _reset_hooks = _invalidate_graph_hooks = _close_hooks = ()
    _exchange_plan, _exchange_graph_mode = None, False  # execution.exchange.ExchangePlan (None without effects); set below

    def __init__(self, model, solver, collision, config, *, use_cuda_graph, sleep_steps, bindings=(), particle_spans=(), rod_spans=(), model_bindings=(), deformable_topology=(), checkpoint_mode=None, checkpoint_context=None, rigid_dragger=None, static_positions=None, checkpoint_providers=None, body_drag=None, effects=(), health_contacts=None, cloth_health=None, base_drives=None, render_materials=None, render_srgb=(), render_skins=(), batched_controls=False, warmup=True):
        from ars.base.contracts.checkpoint import CheckpointMode, validate_profile
        if checkpoint_mode is not None and type(checkpoint_mode) is not CheckpointMode:
            raise ValueError('checkpoint_mode must be an immutable CheckpointMode')
        self._checkpoint_mode = checkpoint_mode if checkpoint_mode is not None else CheckpointMode()
        if self._checkpoint_mode.enabled:
            validate_profile(config, device=model.device, use_cuda_graph=use_cuda_graph,
                             num_worlds=self.layout.count if hasattr(self, 'layout') else None)
        self._checkpoint_permit, self._checkpoint_operation = False, None
        self._checkpoint_context = None if config.initial_checkpoint else checkpoint_context
        self._checkpoint_providers = checkpoint_providers
        self._checkpoints = None
        self._tcp_goals = {}
        self._health = None
        self._sleep_steps = sleep_steps
        self._health_contacts = health_contacts
        self._cloth_health = cloth_health
        self.model, self.solver, self.collision, self.config = model, solver, collision, config
        # Newton 1.9 SolverMuJoCo.step zeroes mjw_data.overflow before every step; _block carries the bits across substeps
        # so the capacity checks still see every overflow since the last clear (reset, world reset), as before 1.9.
        self._overflow_kept = (wp.zeros_like(solver.mjw_data.overflow)
                               if config.solver == "mujoco" and model.device.is_cuda else None)
        self._config_sha256 = config.sha256  # the frozen config this execution was compiled from; read every state publish
        self._owner = threading.get_ident()
        self.state_0, self.state_1 = model.state(), model.state()
        self._initial = model.state()
        self.bindings=tuple(bindings)
        self.model_bindings=tuple(model_bindings)
        self.render_materials, self.render_srgb, self.render_skins = dict(render_materials or {}), tuple(render_srgb), render_skins
        self.particle_spans=tuple(particle_spans)
        from copy import deepcopy
        self._deformable_topology = deepcopy(list(deformable_topology))
        self.rod_spans=tuple(rod_spans)
        # Imported objects may set home coordinates without creating control bindings.
        if self.bindings or self.model_bindings or config.objects:
            newton.eval_fk(model,model.joint_q,model.joint_qd,self._initial)
            for state in (self.state_0,self.state_1):
                for field in ("body_q","body_qd","joint_q","joint_qd"):
                    wp.copy(getattr(state,field),getattr(self._initial,field))
        import numpy as np
        self.base_drives = base_drives or {}
        wheels = {key:drive for key,drive in self.base_drives.items() if drive.mode == 'physics'}
        self._wheel_drives = {} if batched_controls else wheels
        self._legged = {key:drive for key,drive in self.base_drives.items() if drive.mode == 'legged'}
        self._parked = {key: np.ones(1, dtype=np.int32) for key, drive in self.base_drives.items()
                        if not batched_controls and (drive.mode == 'dynamic_planar' or (drive.mode == 'physics' and drive.torque.any()))}
        self._odom_steps = np.zeros(1, dtype=np.int64)
        self._odometry = {key: np.zeros(3) for key in self._wheel_drives}
        self._body_twists = {key: np.zeros(3) for key in self._wheel_drives}
        self._rigid_draggers={body.name:_required(rigid_dragger,'rigid_dragger')(model) for body in config.bodies}
        self._rigid_body_indices={body.name:list(model.body_label).index(body.name) for body in config.bodies}
        self._rigid_effective_mass = {}
        if self.rod_spans:
            masses = model.body_mass.numpy()
            for rod, (name, start, end) in zip(config.rods, self.rod_spans, strict=True):
                anchors = {start if anchor == 'start' else end-1 for anchor in rod.anchors}
                free = [index for index in range(start,end) if index not in anchors]
                if not free:continue
                body = min(free,key=lambda index:abs(index-(start+end-1)/2))
                self._rigid_draggers[name] = _required(rigid_dragger,'rigid_dragger')(model)
                self._rigid_body_indices[name] = body
                self._rigid_effective_mass[name] = float(masses[start:end].sum())
        # Label-addressed link drag (articulation debugging); holds no kernel until first use.
        # Robots are driven through their TCP/control targets: body drag refuses their links.
        self._body_drag = body_drag(model, robots=tuple(binding.instance for binding in self.model_bindings)) if body_drag is not None else None
        self.control = model.control()
        from ars.world.physics.core.execution.controls import RobotControls
        self.robots = (self._robot_controls or RobotControls)(self)
        self.robots.restore_model_controls()
        self._state_written()
        self.contacts = collision.contacts()
        self.step_progress = None
        self.step_count = 0
        self._skipped_substeps = 0
        self._last_substep = self.config.substeps
        self.motion_monitor = None
        self._gripper_caps = {}
        self.generation = 0
        self.steps_eager = self.steps_replayed = 0
        self.capture_error = ""
        self._graph = self._compact = None
        self._exchange_graphs = {}
        self._substep_graphs = {}
        self._recapture = use_cuda_graph and not warmup
        self.graph_generation = 0
        self.use_cuda_graph = bool(use_cuda_graph)
        self._closed = False
        self._fault = None
        # Steps whose device wait and capacity and finite-state checks wait for the next boundary (settle()).
        self._unchecked = False
        if effects:
            # Built in schedule order; a factory may look up the effects built before it (effect()).
            self.effects = ()
            for factory in effects:
                self.effects += (factory(self),)
            for hook in HOOKS:
                setattr(self, f'_{hook}_hooks', tuple(getattr(e, hook) for e in self.effects
                                                       if getattr(type(e), hook) is not getattr(Effect, hook)))
            from ars.world.physics.core.execution.exchange import ExchangePlan  # refuses non-composable exchanges
            self._exchange_plan = ExchangePlan(self.effects, config.substeps, config.control_hz)
            self._exchange_graph_mode = bool(use_cuda_graph and model.device.is_cuda and self._exchange_plan.graph)
        if hasattr(solver, "bind_state_fields"):
            solver.bind_state_fields(self.state_0, self.state_1, self._initial, self.effects)
        self.cut_wrenches = wp.zeros_like(model.body_qd) if config.cuttables else None
        self._static_positions = _required(static_positions,'static_positions')(self)
        # Warmup runs real physics. Restore both buffers without exposing it.
        with self._access():
            for e in self.effects:e.start((self.state_0,self.state_1))
            if warmup:  # compile_scene(warmup=False): a start-state reader (render, inspect) that never steps
                self._warmup(capture=True)
            if self.checkpoints_enabled:
                from ars.base.sim.checkpoint.composer import SceneCheckpoints
                self._checkpoints = SceneCheckpoints(self)
                initial = self._checkpoints.restore_start(config.initial_checkpoint) if config.initial_checkpoint else None
                if self._checkpoint_context is not checkpoint_context:
                    self._checkpoint_context = checkpoint_context
                    self._checkpoints = SceneCheckpoints(self)
                    initial = None
                self._initial_checkpoint = initial or self._checkpoints.capture()
        self.caps = self._physics_caps()

    def _physics_caps(self):
        from ars.base.contracts.physics.seam import PhysicsCaps
        config, layout = self.config, getattr(self, 'layout', None)
        stages = {name for name in ('one_way', 'host', 'self_contact', 'fba_coupling') if getattr(config, name) is not None}
        return PhysicsCaps(backend='newton', solver=config.solver, device=str(self.model.device),
                           devices=frozenset({'cpu', 'cuda'}), stages=frozenset(stages),
                           multi_world=layout is not None or self.model.world_count > 1,
                           world_count=layout.count if layout is not None else int(self.model.world_count),
                           particles=bool(self.model.particle_count), rods=bool(self.rod_spans),
                           cuda_graph=self.use_cuda_graph, checkpoints=self.checkpoints_enabled)

    @property
    def checkpoints_enabled(self):
        return self._checkpoint_mode.enabled

    @property
    def checkpoint_protocol(self):
        """'operations' (transaction barrier, undo) or 'boundaries' (save/restore at paused command boundaries); None when off."""
        return self._checkpoint_mode.protocol if self._checkpoint_mode.enabled else None

    @property
    def checkpoint_derived_valid(self):
        """False between a restore and the next completed control step: solver contacts and accelerations
        still belong to the state before the restore."""
        owner = self._checkpoints
        return not (owner is not None and owner.mujoco and not owner.mujoco.derived_valid)

    @property
    def checkpoints(self):
        """base.contracts.physics.seam.CheckpointPort over this session, or None when scene checkpoints are disabled."""
        return _CheckpointPort(self) if self.checkpoints_enabled else None

    def solver_checkpoint_providers(self):
        return self._checkpoint_providers.providers_for(self, solver_only=True)

    def checkpoint_capabilities(self):
        from ars.base.contracts.checkpoint import assess_configuration
        with self._access(allow_fault=True):
            result = (self._checkpoints.capabilities() if self._checkpoints is not None else
                assess_configuration(self.config, device=self.model.device,
                    use_cuda_graph=self.use_cuda_graph, num_worlds=self.layout.count if hasattr(self, 'layout') else None))
            result.update(enabled=self.checkpoints_enabled, generation=self.generation)
            if self._fault is not None:
                result.update(complete=False, state='BLOCKED', continuation='BLOCKED', fault=dict(self._fault),
                              scopes={name:False for name in ('same_instance','cold_instance','file','new_process')})
            return result

    def scene_snapshots(self, *, rebuild=False):
        """The whole-scene capture owner (base.sim.checkpoint.composer.SceneCheckpoints), built on first use also when checkpoint
        mode is off, so capture_checkpoint/restore_checkpoint serve exploration snapshots (app/runtime/control/explore.py) of a live
        editor; `rebuild` replaces an owner whose live buffers changed. Raises when the scene is not supported."""
        with self._access():
            if self.checkpoints_enabled:
                return self._checkpoints
            if self._checkpoints is None or rebuild:
                from ars.base.sim.checkpoint.composer import SceneCheckpoints
                self._settle()
                self._checkpoints = None
                self._checkpoints = SceneCheckpoints(self)
            return self._checkpoints

    def capture_checkpoint(self, *, fault=True):
        """fault=False (boundary saves) reports a failed capture without faulting this execution."""
        with self._access():
            if self._checkpoints is None:raise ValueError("checkpoints disabled")
            self._settle()
            try:return self._checkpoints.capture()
            except Exception as exc:
                if not fault:raise
                self._record_fault('checkpoint_capture', exc)
                if self.config.solver == 'vbd':self.solver._ars_checkpoint_fault = str(exc)
                raise

    def restore_checkpoint(self, checkpoint):
        with self._access():
            if self._checkpoints is None:raise ValueError("checkpoints disabled")
            self._settle()
            self._checkpoint_operation = None
            return self._checkpoints.restore(checkpoint)

    @contextmanager
    def checkpoint_action(self, transaction):
        with self._access():
            if self._checkpoint_mode.barrier and (transaction is not self._checkpoint_operation or not transaction or transaction.get("status") != "ACTIVE" or not transaction.get("checkpoint", {}).get("ready") or transaction.get("generation") != self.generation):
                raise ValueError("checkpoint ready barrier required")
            self._checkpoint_permit = True
            try:yield
            finally:self._checkpoint_permit = False

    def _require_checkpoint_action(self):
        if self._checkpoint_mode.barrier and not self._checkpoint_permit:
            raise ValueError("checkpoint ready barrier required")

    @contextmanager
    def _access(self, *, allow_fault=False):
        if threading.get_ident() != self._owner:
            raise RuntimeError("execution must be accessed from its owning thread")
        if self._closed:
            raise RuntimeError("execution is closed")
        with device_lock, wp.ScopedDevice(self.model.device):
            if self.checkpoints_enabled and getattr(self.solver, "_ars_checkpoint_fault", None) and not allow_fault:
                raise RuntimeError("VBD checkpoint fault; rebuild required")
            if self._fault is not None and not allow_fault:
                raise RuntimeError("execution faulted; reset, rebuild or close required")
            yield

    @contextmanager
    def read_state(self):
        """Borrow current Newton state within the owner/device lock; do not mutate it."""
        with self._access():
            self._settle()
            wp.synchronize_device(self.model.device)
            yield self.state_0

    @property
    def sim_time(self):
        return (self.step_count - self._skipped_substeps / self.config.substeps) / self.config.control_hz

    def _before_control(self):
        for key, parked in self._parked.items():
            if parked[0]:
                drive = self.base_drives[key]
                values = drive.controls(None, self.state_0.joint_q.numpy(), self.state_0.joint_qd.numpy(),
                                        0., 1./self.config.control_hz)
                for name in drive.motor:
                    index = drive.binding.actuators[name]
                    self.control.mujoco.ctrl[index:index+1].assign([values[name]])
        for drive in self._legged.values():
            state = self.state_0
            drive.step(state.body_q, state.body_qd, state.joint_q, state.joint_qd, self.control.mujoco.ctrl, self.step_count)
        for hook in self._before_control_hooks:hook(self.state_0)
        if self.config.particles and self.use_cuda_graph:self.solver.before_replay(self.state_0)

    def _block(self, substeps=None, *, check_capacity=False):
        dt = 1. / (self.config.control_hz * self.config.substeps)
        solve = self.solver.step
        if self.solve_options:
            from functools import partial
            solve = partial(solve, **self.solve_options)
        for _ in range(self.config.substeps if substeps is None else substeps):
            self.state_0.clear_forces()
            self.state_1.clear_forces()
            if self.cut_wrenches is not None:wp.copy(self.state_0.body_f,self.cut_wrenches)
            for hook in self._before_forces_hooks:hook(self.state_0,dt)
            for dragger in self._rigid_draggers.values():dragger.apply(self.state_0,dt)
            if self._body_drag is not None and self._body_drag.dragger is not None:self._body_drag.apply(self.state_0,dt)
            for hook in self._before_substep_hooks:hook(self.state_0,dt)
            if self.config.solver != "mujoco":
                self.collision.collide(self.state_0, self.contacts)
            for hook in self._before_solve_hooks:hook(self.state_0)
            kept = self._overflow_kept
            if kept is not None:wp.copy(kept, self.solver.mjw_data.overflow)
            solve(self.state_0, self.state_1, self.control, self.contacts, dt)
            if kept is not None:
                wp.launch(_keep_overflow, dim=kept.shape[0], inputs=[kept, self.solver.mjw_data.overflow], device=self.model.device)
            for hook in self._after_substep_hooks:hook(self.state_1,dt)
            self.state_0, self.state_1 = self.state_1, self.state_0
            if self.model.joint_count and self.config.solver != "mujoco":
                newton.eval_ik(self.model, self.state_0, self.state_0.joint_q, self.state_0.joint_qd)
            if check_capacity:self._check_capacity()

    def _capture(self):
        self._recapture = False
        self.graph_generation += 1
        if not self.use_cuda_graph or not self.model.device.is_cuda:
            self._compact = self._sleep_steps.capture(self, self._block)
            return
        try:
            # Warp's stream is process-wide; hold the same lock as readback.
            if self.model.device.stream.cuda_stream is None:
                self.model.device.set_stream(wp.Stream(self.model.device))
            if self._exchange_graph_mode:
                # Capture both buffer orientations; Host work and capacity reads stay outside.
                buffers = self.state_0, self.state_1
                graphs = {}
                try:
                    for _ in range(2):
                        key = id(self.state_0)
                        with wp.ScopedCapture(device=self.model.device) as capture:
                            self._block(1)
                        graphs[key] = capture.graph
                finally:
                    self.state_0, self.state_1 = buffers
                self._exchange_graphs = graphs
            else:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self._block()
                self._graph = capture.graph
                self._compact = self._sleep_steps.capture(self, self._block)
            self.capture_error = ""
        except Exception as exc:
            self._graph = self._compact = None
            self.capture_error = f"{type(exc).__name__}: {exc}"
            self._exchange_graphs = {}
            if self._exchange_graph_mode or self.checkpoints_enabled:
                raise RuntimeError('checkpoint/Host graph capture failed; no eager fallback') from exc

    def _substep(self):
        """One native substep of a substep-sampled control step (motion monitor). In CUDA graph mode it replays a
        captured one-substep graph, one per buffer orientation, of the same _block(1) work the eager path launches;
        otherwise, or when that capture fails, it runs eager. Returns True when replayed."""
        if not self.use_cuda_graph or not self.model.device.is_cuda or self._exchange_graph_mode:
            self._block(1)
            return False
        key = id(self.state_0)
        graph = self._substep_graphs.get(key)
        if graph is None:
            buffers = self.state_0, self.state_1
            try:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self._block(1)
                graph = capture.graph
            except Exception as exc:
                graph = False
                self.capture_error = f"substep graph {type(exc).__name__}: {exc}"
            finally:
                self.state_0, self.state_1 = buffers
            self._substep_graphs[key] = graph
        if graph is False:
            self._block(1)
            return False
        wp.capture_launch(graph)
        self.state_0, self.state_1 = self.state_1, self.state_0
        return True

    def step(self, count=1):
        if type(count) is not int or count < 0:
            raise ValueError("step count must be a nonnegative integer")
        with self._access():
            # Sticky overflow permits boundary checks unless a consumer needs each step.
            options = self.config.solver_options
            deferred = (self._step_waits and not self._after_control_hooks
                        and not any(e.checks_every_step for e in self.effects) and (options is None or options.nonfinite != 'fault'))
            for _ in range(count):
                stage = 'before_control'
                try:
                    self._before_control()
                    plan=self._exchange_plan  # blocks of the common substep divisor, then the effects whose interval ends
                    if plan is not None and plan.block is not None:
                        for index,calls in enumerate(plan.boundaries):
                            stage=f'native_interval_{index}'
                            if self._exchange_graph_mode:
                                if self._recapture:self._capture()
                                for _ in range(plan.block):
                                    wp.capture_launch(self._exchange_graphs[id(self.state_0)])
                                    self.state_0, self.state_1 = self.state_1, self.state_0
                                    self._check_capacity()
                            else:
                                self._block(plan.block,check_capacity=True)
                            for effect,interval_index,interval_count,interval in calls:
                                stage=f'{effect.info.name}_interval_{interval_index}'
                                effect.exchange(self.state_0,interval,interval_index,interval_count)
                        for hook in plan.per_step:  # the effects that exchange once per control step
                            stage=f'{hook.__self__.info.name}_tick';hook(self.state_0,1./self.config.control_hz,0,1)
                        if self._exchange_graph_mode:self.steps_replayed+=1
                        else:self.steps_eager+=1
                    else:
                        stage = 'native_block'
                        self._last_substep = self.config.substeps
                        monitor = getattr(self, 'motion_monitor', None)
                        if monitor is not None:
                            replayed = True
                            for substep in range(1,self.config.substeps+1):
                                replayed = self._substep() and replayed
                                if monitor.sample(self.state_0,substep):
                                    self._skipped_substeps += self.config.substeps-substep
                                    self._last_substep = substep
                                    if self._graph is not None and substep%2:
                                        # The control-step graph is bound to the buffer orientation this flips; the
                                        # substep graphs are keyed by orientation and stay valid.
                                        self._graph = self._compact = None
                                        self._recapture = True
                                        self.graph_generation += 1
                                    break
                            if replayed:self.steps_replayed += 1
                            else:self.steps_eager += 1
                        else:
                            self._sleep_steps.launch(self._graph, self._compact, self.solver, self._block)
                            if self._graph is None:
                                self.steps_eager += 1
                                if self._recapture:self._capture()
                            else:self.steps_replayed += 1
                        stage = 'capacity'
                        if not deferred:self._check_capacity()
                        for hook in self._exchange_hooks:
                            stage = f'{hook.__self__.info.name}_tick'
                            hook(self.state_0,1./self.config.control_hz,0,1)
                    self._check_c_iterations(self.step_count + 1)
                    if deferred:self._unchecked = True
                    else:
                        if self._step_waits:
                            stage = 'device_completion'
                            wp.synchronize_device(self.model.device)
                        stage = 'finite_state'
                        self._check_finite()
                    if self._wheel_drives:
                        self._odom_steps[0] += 1
                        if self._odom_steps[0] == 8:
                            self._settle()
                            self.robots.update_odometry()
                    for hook in self._after_control_hooks:
                        stage = hook.__self__.info.name
                        hook(self.state_0, self._last_substep / (self.config.substeps * self.config.control_hz))
                except Exception as exc:
                    self._record_fault(stage, exc)
                    raise
                self.step_count += 1
                if self.step_progress is not None:self.step_progress()
                if self._health is not None:self._health.publication = None
                if self._checkpoints is not None:self._checkpoints.completed_step()

    def _record_fault(self, stage, exc, *, completed=0, **detail):  # detail: added to the recorded (first) fault
        if self._fault is None:
            self._fault = dict(stage=stage, step=self.step_count-completed, generation=self.generation,
                               time_s=self.sim_time-completed/self.config.control_hz,
                               type=type(exc).__name__, message=str(exc), error=f'{type(exc).__name__}: {exc}',
                               traceback=''.join(traceback.format_exception(exc)), command=active_command.get())
            if isinstance(exc, _MuJoCoCapacityOverflow):self._fault['health'] = exc.health
        self._fault.update(detail)

    @property
    def fault(self):
        from copy import deepcopy
        return deepcopy(self._fault)

    def settle(self):
        """Runs the checks of the steps since the last boundary (commands call it before their receipt)."""
        if self._unchecked:
            with self._access():self._settle()

    def _settle(self):
        if not self._unchecked:return
        self._unchecked = False
        stage = 'device_completion'
        try:
            wp.synchronize_device(self.model.device)
            stage = 'capacity'
            self._check_capacity(ahead=0)
            stage = 'finite_state'
            self._check_finite()
        except Exception as exc:
            # The fault of the last step: the flags do not say which step of the batch overflowed.
            self._record_fault(stage, exc, completed=1)
            raise

    def _check_capacity(self, *, ahead=1):
        # ahead: steps between step_count and the checked state (1 inside a step, 0 at a boundary).
        for hook in self._check_hooks:hook()
        if self.config.solver=="mujoco" and self.model.device.is_cuda:
            d=self.solver.mjw_data
            flags=d.overflow.numpy()
            self._check_iteration_flags(flags, self.step_count + ahead)
            if (flags & MUJOCO_CAPACITY_BITS).any():
                import mujoco_warp
                names=sorted({kind.name for x in flags for kind in mujoco_warp.OverflowType if int(x)&int(kind)&MUJOCO_CAPACITY_BITS})
                nacon, nefc = int(d.nacon.numpy()[0]), d.nefc.numpy()
                bits = flags & MUJOCO_CAPACITY_BITS
                row = dict(step=self.step_count + ahead, time_s=self.sim_time + ahead / self.config.control_hz,
                           nacon=nacon, contact_capacity=int(d.naconmax), constraint_count=nefc,
                           constraint_capacity=int(d.njmax), overflow_events=bits != 0, overflow_bits=bits)
                raise _MuJoCoCapacityOverflow(
                    f"MuJoCo-Warp capacity overflow; state is not a valid result: {flags.tolist()}; "
                    f"overflow={names}; {self._capacity_text()}; nacon={nacon}/{d.naconmax}, nefc={nefc.tolist()}/{d.njmax}",
                    row, len(flags))
        elif (d:=self._mujoco_c_data()) is not None:
            # MuJoCo C sizes contacts and constraint rows from one arena (declared mujoco_nconmax/njmax do not apply);
            # when it fills, mj_step drops contacts or rows and warns. Same fault as a MuJoCo-Warp overflow.
            full=[name for name in MUJOCO_C_FULL_WARNINGS if d.warning[getattr(mujoco_warning(),name)].number]
            if full:
                import numpy as np
                row = dict(step=self.step_count + ahead, time_s=self.sim_time + ahead / self.config.control_hz,
                           nacon=int(d.ncon), contact_capacity=0, constraint_count=np.array([int(d.nefc)]),
                           constraint_capacity=0, overflow_events=np.array([True]), overflow_bits=np.array([1]))
                raise _MuJoCoCapacityOverflow(
                    f"MuJoCo C arena full; state is not a valid result: warnings={full}; ncon={int(d.ncon)}, "
                    f"nefc={int(d.nefc)}", row, 1)

    def _mujoco_c_data(self):
        # The MuJoCo C mjData of a cpu MuJoCo scene (a one-way coupled scene keeps it on its rigid solver), else None.
        if self.config.solver!="mujoco" or self.model.device.is_cuda:return None
        return getattr(getattr(self.solver,'rigid',self.solver),'mj_data',None)

    def _capacity_text(self):
        # Declared values are the scene's; values left at the default are what the backend sized (per world).
        from ars.base.contracts.scene.solver import DEFAULT_CAPACITY
        d=self.solver.mjw_data
        allocated=dict(mujoco_njmax=int(d.njmax),mujoco_nconmax=int(d.naconmax)//max(1,int(d.nworld)))
        auto=[k for k in allocated if getattr(self.config,k)==DEFAULT_CAPACITY[k]]
        text=", ".join(f"auto-sized {k}={v}" if k in auto else f"declared {k}={getattr(self.config,k)}" for k,v in allocated.items())
        return text+" (declare larger mujoco_njmax/mujoco_nconmax in the scene)" if auto else text

    def _check_finite(self):
        # Declared policy only: legacy scenes and evaluation divergence keep their behavior.
        options=self.config.solver_options
        if options is None or options.nonfinite!='fault':return
        import numpy as np
        for name in ('body_q','body_qd','joint_q','joint_qd','particle_q','particle_qd'):
            value=getattr(self.state_0,name,None)
            if value is None or not len(value):continue
            rows=value.numpy().reshape(len(value),-1)
            bad=np.flatnonzero(~np.isfinite(rows).all(axis=1))
            if len(bad):
                index=int(bad[0])
                label=self.model.body_label[index] if name.startswith('body_') else str(index)
                raise FloatingPointError(f'non-finite {name}[{index}] ({label}) after control step; state is not a valid result')

    def _warmup(self, capture=False):
        """Two real control blocks, then the restore to the initial state; the startup captures its CUDA graph between
        them. reset() runs it too, so that what a step leaves outside the state (the solver's contact and constraint
        buffers, read by the step-0 health row; the MuJoCo clock) is what a fresh execution has."""
        self._before_control()
        self._block()
        self._check_capacity()
        self._before_control()
        self._block()
        if capture:self._capture()
        self._check_capacity()
        self._restore()

    def _restart_solver_clock(self):
        """MuJoCo's own clock (data.time; only solver_time_s diagnostics read it) back to 0, where a new solver starts."""
        if self.config.solver != "mujoco":return
        rigid = getattr(self.solver, 'rigid', self.solver)
        if rigid.use_mujoco_cpu:
            rigid.mj_data.time = 0.
            if hasattr(rigid, 'batch'):rigid.field('time')[:] = 0.
        else:rigid.mjw_data.time.zero_()

    def _restore(self):
        for dragger in self._rigid_draggers.values():dragger.detach()
        if self._body_drag is not None and self._body_drag.release():
            self._drop_graphs()
        for state in (self.state_0, self.state_1):
            for field in ("body_q", "body_qd", "joint_q", "joint_qd", "particle_q", "particle_qd", "particle_temperature"):
                if getattr(state,field,None) is not None:
                    wp.copy(getattr(state, field), getattr(self._initial, field))
            state.clear_forces()
            self.solver.reset(state)
        self._root_kinematics()  # the initial state holds body poses at the scene's root frames
        if self.config.solver=="mujoco" and self.model.device.is_cuda:
            self.solver.mjw_data.overflow.zero_()
        elif (d:=self._mujoco_c_data()) is not None:
            for name in MUJOCO_C_FULL_WARNINGS:
                d.warning[getattr(mujoco_warning(),name)].number = 0
        self._unchecked = False
        self.control.clear(self.model)
        self.robots.restore_model_controls()
        self._state_written()
        self._odom_steps.fill(0)
        for parked in self._parked.values():parked.fill(1)
        for drive in self._legged.values():drive.reset()
        for key in self._wheel_drives:
            self._odometry[key].fill(0.)
            self._body_twists[key].fill(0.)
        self.step_count = 0
        self._skipped_substeps = 0
        self._last_substep = self.config.substeps
        self.motion_monitor = None
        if self._health is not None:self._health.reset()
        for hook in self._reset_hooks:hook((self.state_0,self.state_1))
        if self._exchange_graph_mode and not self._exchange_graphs:
            self._recapture = True
        wp.synchronize_device(self.model.device)

    def _state_written(self, mask=None):
        """Completes a physical state write (reset, carry, joint positions) of the selected worlds: all when ``mask``
        is None, else the solver's (worlds + 1) bool world mask. Every state writer ends here, after its state and
        actuator inputs are written. Sets each filter actuator activation (act) to its ctrl, then clears the MuJoCo-Warp
        buffers a step reads before it writes them (base.contracts.physics.seam.MUJOCO_WARP_STEP_CARRY); SolverMuJoCo.reset leaves
        them, and a world that went non-finite would otherwise stay non-finite after every reset, whatever state is written."""
        self.robots.restore_actuator_filters(mask)
        if self.config.solver != "mujoco" or not self.model.device.is_cuda:
            return  # MuJoCo C recomputes them before use; the other solvers carry nothing outside the state
        for name in MUJOCO_WARP_STEP_CARRY:
            rows = getattr(self.solver.mjw_data, name)
            if not rows.is_contiguous:
                raise TypeError(f"mujoco_warp Data.{name}: expected contiguous float32 rows")
            flat = wp.array(ptr=rows.ptr, dtype=wp.float32, shape=(rows.shape[0], rows.strides[0] // 4), device=rows.device)
            wp.launch(_clear_world_rows, dim=flat.shape, inputs=[mask, mask is not None, flat], device=rows.device)

    def reset(self):
        with self._access(allow_fault=True):
            if self.checkpoints_enabled:
                self._checkpoint_operation = None
                self._checkpoints.restore(self._initial_checkpoint)
                self._fault = None
                return
            try:
                for cap in self._gripper_caps.values():cap.restore()
                self._gripper_caps.clear()
                self._static_positions.reset()
                # The startup sequence from the initial state: a reset execution equals a fresh one (trial reset in place).
                self._restore()
                self._restart_solver_clock()
                self._warmup()
            except Exception as exc:
                self._record_fault('reset', exc)
                raise
            self._fault = None
            self.generation += 1

    @property
    def environment_version(self):
        return self._static_positions.version

    # ---------------------------------------------------------------- root frames (pose of fixed bodies per world)
    def _root_shape(self):
        """(worlds, joints per world) of the joint_X_p rows set_root_frames writes."""
        return 1, self.model.joint_count

    def _after_torch(self):
        """Order the Warp stream after the caller's torch work: step/reset/health_tensors write buffers that earlier
        observe_tensors()/health_tensors() views may still be reading. Without torch CUDA work there is nothing to wait for."""
        import sys
        device,torch=self.model.device,sys.modules.get('torch')
        if device.is_cuda and torch is not None and torch.cuda.is_initialized():
            device.stream.wait_stream(wp.stream_from_torch(torch.cuda.current_stream(device.ordinal)))

    def _root_table(self):
        """{world-0 body label: (template joint, MuJoCo body of a jointed root or -1)} for every root joint (parent =
        world) that is not FREE: fixed roots (MuJoCo mocap bodies, which Newton poses from joint_X_p at every step) and
        jointed roots (hinge/slide on the world, whose MuJoCo body frame is model data, batched per world on MuJoCo-Warp)."""
        if self.config.solver != 'mujoco' or not isinstance(self.solver, newton.solvers.SolverMuJoCo):return {}
        cached = getattr(self, '_roots', None)
        if cached is not None:return cached['table']
        import numpy as np
        m, J = self.model, self._root_shape()[1]
        types, parents, children = m.joint_type.numpy()[:J], m.joint_parent.numpy()[:J], m.joint_child.numpy()[:J]
        mocap = self.solver._jnt_mocap.numpy() if self.solver._jnt_mocap is not None else np.full(J, -1)
        to_newton = self.solver.mjc_body_to_newton.numpy()[0]
        table = {}
        for j in np.flatnonzero((parents == -1) & (types != int(newton.JointType.FREE))).tolist():
            jointed = mocap[j] < 0
            if jointed and int(types[j]) not in (int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC)):
                continue  # a ball or D6 root: not validated
            table[m.body_label[int(children[j])]] = (j, int(np.flatnonzero(to_newton == children[j])[0]) if jointed else -1)
        return table

    def root_frame_labels(self):
        """Body labels (world 0) of the roots set_root_frames may move: every non-free root joint to the world (fixed
        bodies such as a task board or a fixed robot base, and bodies hinged or sliding on the world). MuJoCo only."""
        return list(self._root_table())

    def root_bodies(self):
        """{world-0 body label: (body index, joint kind, q start, qd start, identity joint frames)} for every root joint
        (parent = world); kind is 'free' or 'other'."""
        import numpy as np
        m, J = self.model, self._root_shape()[1]
        parents, children, types = m.joint_parent.numpy()[:J], m.joint_child.numpy()[:J], m.joint_type.numpy()[:J]
        q_start, qd_start = m.joint_q_start.numpy(), m.joint_qd_start.numpy()
        frames = (m.joint_X_p.numpy()[:J], m.joint_X_c.numpy()[:J])
        identity = np.array((0., 0., 0., 0., 0., 0., 1.))
        return {m.body_label[int(children[j])]: (int(children[j]), 'free' if types[j] == int(newton.JointType.FREE) else 'other',
                                                 int(q_start[j]), int(qd_start[j]),
                                                 all(np.abs(f[j] - identity).max() < 1e-6 for f in frames))
                for j in np.flatnonzero(parents == -1).tolist()}

    def root_frames(self, bodies, *, nominal=False):
        """Copy of the root joint frames (joint_X_p: the joint's parent frame in the world, p + quaternion xyzw) of
        ``bodies`` (root_frame_labels() names): float32 torch (worlds, len(bodies), 7); ``nominal``: the compiled
        scene's frames, before any set_root_frames."""
        import torch
        columns = self._root_columns(bodies, self._root_table())
        with self._access():
            if self.model.device.is_cuda:torch.cuda.current_stream(self.model.device.ordinal).wait_stream(wp.stream_to_torch(self.model.device.stream))
            source = getattr(self, '_root_nominal', None) if nominal else None
            source = wp.to_torch(self.model.joint_X_p) if source is None else source
            return source.view(*self._root_shape(), 7)[:, columns].clone()

    @staticmethod
    def _root_columns(bodies, table):
        bodies = list(bodies)
        unknown = [b for b in bodies if b not in table]
        if unknown or not bodies or len(set(bodies)) != len(bodies):
            raise ValueError(f'root frames: unique bodies among root_frame_labels() required, unknown: {unknown}')
        return [table[b][0] for b in bodies]

    def _root_group(self, bodies):
        """Cached device constants of one set_root_frames body list (frame columns, jointed roots and their MuJoCo
        bodies); widens the FK joint mask: the moved roots and every joint below them, in every world."""
        import numpy as np
        import torch
        count, joints = self._root_shape()
        if getattr(self, '_roots', None) is None:
            self._roots = dict(table=self._root_table(), groups={}, selected=np.zeros(joints, bool), fk=None)
        cache, key = self._roots, tuple(bodies)
        if key not in cache['groups']:
            table, device = cache['table'], self.model.device
            columns = self._root_columns(bodies, table)
            jointed = [table[b] for b in bodies if table[b][1] >= 0]
            group = dict(index=torch.tensor(columns, dtype=torch.long, device=wp.device_to_torch(device)),
                         ids=[b for _, b in jointed], roots=None)
            if jointed:
                group['roots'] = (wp.array([j for j, _ in jointed], dtype=wp.int32, device=device),
                                  wp.array(group['ids'], dtype=wp.int32, device=device))
            parents, children = self.model.joint_parent.numpy()[:joints], self.model.joint_child.numpy()[:joints]
            selected = cache['selected'].copy()
            selected[columns] = True
            while True:
                below = np.isin(parents, children[selected]) & ~selected
                if not below.any():break
                selected |= below
            if cache['fk'] is None or (selected != cache['selected']).any():
                cache['selected'] = selected
                cache['fk'] = wp.array(np.tile(selected, count), dtype=wp.bool, device=device)
            cache['groups'][key] = group
        return cache['groups'][key]

    def set_root_frames(self, bodies, frames, *, kinematics=True):
        """Move the root joint frames of ``bodies`` per world: ``frames`` float32 torch (worlds, len(bodies), 7) on this
        device, the new joint_X_p (p, quaternion xyzw) of each root, in root_frames() layout. Everything attached to a
        root (welded parts, hinged or sliding children) moves with it. Stream-ordered like reset(), no host wait (MuJoCo
        C copies the jointed roots' frames to its model); the worlds' model from the next step on. body_q / body_qd of
        the moved subtrees are recomputed at once, and after every later reset (reset rows and the initial state hold
        poses at the scene's frames). Worlds whose frames are unchanged keep their state. reset() keeps the frames.
        MuJoCo solver only; not in checkpoint mode (the checkpoint model digest pins joint_X_p). kinematics=False
        skips the body_q update for a caller that resets these worlds next (reset recomputes it)."""
        if not self._root_table():raise ValueError('root frames require the mujoco solver')
        if self.checkpoints_enabled:raise ValueError('root frames are not supported in checkpoint mode')
        import torch
        bodies = list(bodies)
        count, joints = self._root_shape()
        device = self.model.device
        with self._access():
            group = self._root_group(bodies)
            target = wp.to_torch(self.model.joint_X_p).view(count, joints, 7)
            if (not isinstance(frames, torch.Tensor) or tuple(frames.shape) != (count, len(bodies), 7)
                    or frames.dtype != torch.float32 or frames.device != target.device):
                raise ValueError(f'expected a float32 tensor {(count, len(bodies), 7)} on {target.device}')
            if getattr(self, '_root_nominal', None) is None:
                self._root_nominal = target.clone()   # root_frames(nominal=True)
            target.index_copy_(1, group['index'], frames)
            self._after_torch()  # the write runs on the torch stream, the MuJoCo frames and FK on Warp's
            if group['roots'] is not None:
                # Fixed roots are MuJoCo mocap bodies, which Newton poses from joint_X_p at every step. Jointed roots
                # keep their frame in the MuJoCo model: per world on MuJoCo-Warp, per-world models in cpu_worlds.
                m = self.solver.mjw_model
                wp.launch(_root_body_frames, dim=(count, len(group['ids'])),
                          inputs=[joints, *group['roots'], self.model.joint_X_p, self.model.joint_X_c, m.body_pos, m.body_quat],
                          device=device)
                if self.solver.use_mujoco_cpu:
                    ids = group['ids']
                    pos, quat = m.body_pos.numpy()[:, ids], m.body_quat.numpy()[:, ids]
                    if hasattr(self.solver, 'set_world_body_frames'):
                        self.solver.set_world_body_frames(ids, pos, quat)
                    else:
                        self.solver.mj_model.body_pos[ids], self.solver.mj_model.body_quat[ids] = pos[0], quat[0]
            if kinematics:
                self._root_kinematics()

    def _root_kinematics(self):
        """body_q / body_qd of the moved root subtrees from the joint state and the current root frames, both buffers."""
        cache = getattr(self, '_roots', None)
        if cache is None or cache['fk'] is None:return
        for state in (self.state_0, self.state_1):
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state, joint_mask=cache['fk'])

    def static_position_capability(self):
        return dict(supported=self._static_positions.supported,
            reason='' if self._static_positions.supported else 'backend combination not validated for live static edits')

    def static_positions(self):
        with self._access(): return self._static_positions.snapshot()

    def set_static_position(self, entity, position, *, generation=None):
        if self.checkpoints_enabled:raise ValueError('fixed checkpoint model cannot be edited')
        with self._access():
            if generation is not None and generation != self.generation: raise ValueError('stale generation')
            return self._static_positions.set(entity, position)

    def drag_rigid(self, body, position, quaternion, *, generation=None):
        self._require_checkpoint_action()
        from ars.base.contracts.validate import vector
        with self._access():
            if generation is not None and generation!=self.generation:raise ValueError("stale generation")
            if body not in self._rigid_draggers:raise ValueError("unknown configured rigid or rod drag target")
            p=vector(position,3,'drag.position');q=vector(quaternion,4,'drag.quaternion')
            if abs(sum(v*v for v in q)-1)>1e-6:raise ValueError("drag quaternion must be unit xyzw")
            self._rigid_draggers[body].attach(self._rigid_body_indices[body],p,q,effective_mass=self._rigid_effective_mass.get(body))
            return self.rigid_drag_state()

    def release_rigid(self, body=None, *, internal=False):
        """Detach rigid drags; internal=True is the owner's own release (an interrupted drag), outside the checkpoint ready barrier."""
        if not internal:self._require_checkpoint_action()
        return self._release_rigid(body)

    def _release_rigid(self, body=None):
        with self._access():
            if body is not None and body not in self._rigid_draggers:raise ValueError("unknown draggable rigid body")
            for name,dragger in self._rigid_draggers.items():
                if body is None or name==body:dragger.detach()
            return self.rigid_drag_state()

    def rigid_drag_state(self):
        with self._access():
            return [dict(body=name,body_index=self._rigid_body_indices[name],active=d.active,
                         target=d._target_host[0].tolist() if d.active else None)
                    for name,d in self._rigid_draggers.items()]

    def drag_body(self, body, position, quaternion, *, generation=None):
        """Pull any movable model body (by label) towards a pose through the simulation."""
        from ars.base.contracts.validate import vector
        if self._body_drag is None:raise ValueError("body drag owner is not configured")
        if self.checkpoints_enabled:raise ValueError("body drag is not available with scene checkpoints")
        if getattr(self,'layout',None) is not None:raise ValueError("body drag supports a single world")
        with self._access():
            if generation is not None and generation!=self.generation:raise ValueError("stale generation")
            p=vector(position,3,'body_drag.position');q=vector(quaternion,4,'body_drag.quaternion')
            if abs(sum(v*v for v in q)-1)>1e-6:raise ValueError("drag quaternion must be unit xyzw")
            # A new kernel is outside the captured graph: recapture before the next replay.
            if self._body_drag.attach(body,p,q):self.invalidate_graph()
            return self.body_drag_state()

    def release_body(self):
        with self._access():
            if self._body_drag is not None and self._body_drag.release():self.invalidate_graph()
            return self.body_drag_state()

    def body_drag_state(self):
        with self._access():
            return self._body_drag.state() if self._body_drag is not None else None

    def particle_boundary(self, action, entity, name, *, generation=None, **values):
        with self._access():
            if self.checkpoints_enabled and action != "inspect":
                self._require_checkpoint_action()
                if self._checkpoints.constraints is None and not (self._checkpoints.superdex and self._checkpoints.superdex.boundaries):
                    raise ValueError("checkpoint particle boundary owner is not adapted")
            if generation is not None and generation!=self.generation:raise ValueError("stale generation")
            owner=self._boundaries()
            if owner is None:raise ValueError("scene has no declared particle sets")
            try:return owner.boundary(action,entity,name,(self.state_0,self.state_1),**values)
            except Exception as exc:
                # A non-transactional owner may already have changed part of its active constraints.
                if not owner.boundary_transactional and self.checkpoints_enabled and action != 'inspect':
                    self._record_fault(f'{owner.info.name}_boundary_mutation', exc)
                raise

    def release_transient_particles(self):
        with self._access():
            owner=self._boundaries()
            if owner is None:return []
            try:return owner.release_transient((self.state_0,self.state_1))
            except Exception as exc:
                # Disconnect/lease cleanup can partially mutate a non-transactional owner's pins.
                if not owner.boundary_transactional and self.checkpoints_enabled:
                    self._record_fault(f'{owner.info.name}_boundary_release', exc)
                raise

    def _boundaries(self):
        """The effect that owns the scene's particle boundary commands, or None."""
        return next((e for e in self.effects if type(e).boundary is not Effect.boundary), None)

    def _model_snapshot(self, host, world_id=0, coordinate_offset=0, dof_offset=0):
        from ars.base.contracts.world_frame import planar_base_state
        controls = self.control.mujoco.ctrl.numpy()
        def base_state(binding):
            mode = binding.semantics.get('base', {}).get('kind', 'fixed')
            if mode == 'fixed':
                return {}
            body = binding.base_body
            state = (planar_base_state(host['body_q'][body], host['body_qd'][body], binding.base_com)
                     if body is not None else planar_base_state(binding.mount_pose, (0.,)*6, (0.,)*3))
            return dict(base_mode=mode, support_class=binding.support.get('class'),
                        **state, **self.robots.wheel_state((world_id, binding.instance)))
        return [{"instance":b.instance, "model_sha256":b.model_sha256, "source_revision":b.source["revision"],
                 "coordinates":{n:i-coordinate_offset for n,i in b.coordinates.items()},
                 "dofs":{n:i-dof_offset for n,i in b.dofs.items()}, "actuators":b.actuators,
                 "inputs":{n:float(controls[i]) for n,i in b.actuators.items()}, "control_semantics":b.semantics.get("channels",{}),
                 **base_state(b)}
                for b in self.model_bindings if b.world_id == world_id]

    @property
    def rule_events(self):
        rules = effect(self, 'scene_rules')
        return rules.events() if rules is not None else None

    def object_states(self):
        """Named scalar measurements from behaviour and physics effects."""
        publishers = (effect(self, key) for key in ('scene_rules', 'cloth_uipc', 'peeling'))
        return {k: v for stage in publishers if stage is not None for k, v in stage.states().items()}

    @property
    def initial_state(self):
        """The start state a reset restores (read only)."""
        return self._initial

    def health_signals(self):
        """One ars.run-health.v1 signal row (dict of arrays, first dim = 1 world); see ars.base.sim.health."""
        with self.read_state():
            return self._health_row()

    @property
    def particle_report(self):
        return self.solver.report if self.config.particles else None

    def _health_row(self, host=None):
        if self._health is None:
            from ars.world.physics.core.execution.health import SingleWorldSignals
            contacts = _required(self._health_contacts, 'health_contacts')(self) if self.config.solver == 'mujoco' else None
            self._health = SingleWorldSignals(self, contacts)
        if host is None:host = self._health_host()
        return self._health.row(host)

    def _health_host(self):
        return {name: getattr(self.state_0, name).numpy() if count else None
                for count, names in ((self.model.body_count, ('body_q', 'body_qd')),
                                     (self.model.joint_count, ('joint_q', 'joint_qd')),
                                     (self.model.particle_count, ('particle_q', 'particle_qd')))
                for name in names}

    def snapshot(self):
        with self._access():
            self._settle()
            wp.synchronize_device(self.model.device)
            host = self._health_host()
            result = {
                "schema": "ars.rigid-state.v1", "world_id": 0,
                "generation": self.generation, "step": self.step_count, "time_s": self.sim_time,
                "config_sha256": self._config_sha256,
                "body_names": list(self.model.body_label),
                "body_q": host['body_q'].tolist() if self.model.body_count else [],
                "body_qd": host['body_qd'].tolist() if self.model.body_count else [],
            }

            if self.config.particles:
                result.update(self.solver.snapshot(host['particle_qd'], host['particle_q']))
            for e in self.effects:result.update(e.snapshot() or {})
            from ars.world.physics.core.execution.health import effect_health, row_to_json
            result['run_health'] = row_to_json(self._health_row(host))
            result['free_root_bodies'] = self._health.free.tolist()
            result['run_health']['robot_touched'] = self._health.touched_instances()
            result['effect_health'] = effect_health(self.effects, self.state_0)
            if self.bindings:
                target=self.control.joint_target_q.numpy()
                result.update(schema="ars.articulated-state.v2",joint_q=host['joint_q'].tolist(),
                              joint_qd=host['joint_qd'].tolist(),
                              effectors=[{"id":b.effector_id,"coordinates":list(b.coordinates),"dofs":list(b.dofs),
                                          "target_indices":list(b.target_indices),"targets":[float(target[i]) for i in b.target_indices]} for b in self.bindings])
            if self.model_bindings:
                result.update(schema="ars.robot-state.v6", joint_q=host['joint_q'].tolist(),
                              joint_qd=host['joint_qd'].tolist(), solver=self.config.solver,
                              model_robots=self._model_snapshot(host))
            if self.rod_spans:
                result.update(schema="ars.rod-state.v5",joint_q=host['joint_q'].tolist(),
                              joint_qd=host['joint_qd'].tolist(),
                              rod_spans=[{"name":name,"start":start,"end":end} for name,start,end in self.rod_spans])
            if self.config.objects and 'joint_q' not in result:result.update(joint_q=host['joint_q'].tolist(),joint_qd=host['joint_qd'].tolist())
            uipc = effect(self, 'cloth_uipc')
            if self.particle_spans:
                result.update(schema="ars.particle-state.v4",particle_q=host['particle_q'].tolist(),particle_qd=host['particle_qd'].tolist(),
                              particle_spans=[{"name":name,"start":start,"end":end} for name,start,end in self.particle_spans],
                              particle_sets={e["name"]+"/"+s["name"]:[e["start"]+i for i in s["indices"]] for e in self._deformable_topology for s in e.get("sets",[])})
                if self.config.particles:
                    result['particle_flags'] = self.model.particle_flags.numpy().tolist()
                if uipc is not None:
                    result['effect_q'] = uipc.vertices.numpy().tolist()
            elif uipc is not None:result.update(uipc.snapshot_particles())
            if self.model_bindings and (self.particle_spans or uipc is not None):result["schema"]="ars.robot-particle-state.v1"
            return result

    def host_snapshot(self):
        with self._access():
            if (host := effect(self, 'host')) is None:raise ValueError("scene has no host")
            return dict(schema="ars.host-state.v1",config_sha256=self.config.sha256,generation=self.generation,
                step=self.step_count,time_s=self.sim_time,publication_only=True,actor=host.actor_state())

    def coupling_snapshot(self):
        """Read aggregate coupling diagnostics, not a restart checkpoint."""
        with self._access():
            if self.config.fba_coupling is not None:
                from importlib.metadata import version
                return dict(schema='ars.coupling-measurement.v4',config_sha256=self.config.sha256,
                    generation=self.generation,world_id=0,step=self.step_count,time_s=self.sim_time,
                    body_names=list(self.model.body_label),actors=[s[0] for s in self.particle_spans],
                    source=dict(repository='PranaLabs/newton',commit='13d5371a4fe98b705f5cddfb1ef5fac53b346e94'),
                    dependencies={n:version(n) for n in ('newton','warp-lang','numpy','mujoco','mujoco-warp')},
                    measurement=self.solver.measurement())
            if (host := effect(self, 'host')) is None:raise ValueError("coupling measurement requires Host")
            from copy import deepcopy
            from importlib.metadata import version
            dependencies={name:version(name) for name in ('newton','warp-lang','numpy','mujoco','mujoco-warp','superdex-physics')}
            return dict(schema='ars.coupling-measurement.v3' if self.config.host.exchange_substeps is not None else 'ars.coupling-measurement.v2' if self.config.host.feedback=='contact_impulse' else 'ars.coupling-measurement.v1', config_sha256=self.config.sha256,
                        generation=self.generation, world_id=0, step=self.step_count, time_s=self.sim_time,
                        body_names=list(self.model.body_label), actor=host.entry['name'], dependencies=dependencies,
                        measurement=deepcopy(host.measurement))

    def host_contacts(self,entity):
        with self._access():
            if (host := effect(self, 'host')) is None:raise ValueError("scene has no host")
            return host.contact_points(entity)

    def topology_snapshot(self):
        from copy import deepcopy
        with self._access():
            return {"schema": "ars.deformable-topology.v1", "config_sha256": self.config.sha256,
                    "particle_count": self.model.particle_count, "entities": deepcopy(self._deformable_topology)}

    def diagnostics(self):
        from ars.base.contracts.physics.coupling import describe_coupling
        with self._access(allow_fault=True):
            result = {"device": str(self.model.device), "captured": self.captured,
                    "checkpoints": {"enabled":self.checkpoints_enabled,"protocol":self.checkpoint_protocol,"profile":self.config.sha256 if self.checkpoints_enabled else None},
                    "capture_error": self.capture_error,
                    "coupling": describe_coupling(self.config),
                    "fault": self.fault,
                    "host": None,
                    "steps_eager": self.steps_eager, "steps_replayed": self.steps_replayed, "self_contact": None}
            for e in self.effects:
                if (value := e.diagnostics()) is not None:result[e.info.name] = value
            if (loads := getattr(self.solver, 'cloth_loads', None)) is not None:result['cloth_coupling'] = loads()
            if self.config.vbd_backend == 'nedo':result['nedo'] = (self.solver.soft if self.config.one_way is not None else self.solver).diagnostics()
            if self.config.fba is not None:
                soft = self.solver.soft if self.config.fba_coupling else self.solver
                graphs={}
                for name in ('_lg_iter_graph','_lite_iter_graph','_nsn_graph'):
                    value=getattr(soft,name)
                    if isinstance(value,tuple):value=value[1] if value[1] is not None else False
                    graphs[name]='not_prepared' if value is None else 'capture_failed' if value is False else 'captured'
                if self.config.fba_coupling:
                    graphs['mujoco_substep']='captured' if self.solver._rigid_graphs else 'not_prepared'
                    values=list(self.solver.compound._graphs.values())
                    graphs['compound_projection']='captured' if any(v is not None for v in values) else 'capture_failed' if values else 'not_prepared'
                result['fba'] = {**result.get('fba', {}), 'outer_schedule':'eager', 'internal_graphs': graphs,
                    'boundary_motion':'same_owner_endpoints' if self.config.fba_coupling else 'native',
                    'contact_capacity':self.config.fba.contact_capacity,
                    'memory_budget_bytes':self.config.fba.memory_budget_bytes}
            return result

    def close(self):
        if self._closed:
            return
        with self._access(allow_fault=True):
            wp.synchronize_device(self.model.device)
            self._graph = self._compact = None
            self._exchange_graphs = {}
            self._substep_graphs = {}
            for hook in self._close_hooks:hook()
            for hook in self._invalidate_graph_hooks:hook()
            self._closed = True
