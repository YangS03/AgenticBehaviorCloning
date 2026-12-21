"""The control stack of one Execution (base.contracts.robots.control): per robot instance ONE JointSetpoints over all
its joint actuators (arm, hand and gripper alike), attached as a substep hook, and the L4 gravity feed-forward of its
pack controller (world.physics.control.joint_controller). There is no per-device branch here: what differs between an
arm joint and a gripper is only the per-joint limits in the pack and the pack's own actuator model (the lowest layer,
which mimics the real device's controller, e.g. a gripper's internal force limit).

Entry points:
- ControlStack.of(execution)                         the stack of an Execution (its CONTROL_STACK effect)
- stack.joints(instance)                             the robot's JointSetpoints (all worlds), attached on first use
- stack.set_joint_target(instance, values, ...)      one world, named actuators: an agent or expert waypoint
- stack.seconds_to(instance, values)                 the time the speed limits need for a waypoint
- stack.set_speed_fraction(instance, fraction)       per-task override (rl-task); the scene's robot entry may set
                                                     speed_fraction; else DEFAULT_SPEED_FRACTION
- stack.reset_to_state(instance=None, mask=None)     after a direct state write (set-state): restart every layer there
- stack.reset_worlds(mask=None)                      after a world reset (WorldExecution)
- stack.carry_from(other)                           a rebuilt execution continues another's stack (cutting)
- stack.motor_spec / motor_state / motor_arrays / enable_motors   the simulated motors (effects.mujoco.motors, robots with
                                                     motor_model in the scene; base.contracts.robots.motor_state)
- stack.record_stream() / stack.stream_recorder      record the applied control stream (control.stream)
- stack.replay_stream(stream) / stack.stream_player  re-issue a recorded stream tick by tick (control.stream)
"""
import numpy as np

from ars.base.contracts.physics.effects import CONTROL_STACK, MOTORS, Effect
from ars.base.contracts.robots.control import ACCEL_RAMP_S, speed_fraction as checked_fraction
from ars.world.physics.control.setpoints import JointSetpoints, substeps_for


def control_stack_of(execution):
    """The ControlStack effect of an execution, or None (no imported robots)."""
    return next((e for e in getattr(execution, 'effects', ()) if isinstance(e, ControlStack)), None)


def wp_to_torch(array):
    import warp as wp
    return wp.to_torch(array)


def robot_frame(execution, instance, tcp='default'):
    """(TCP descriptor, world-0 binding) of ``instance``."""
    from ars.world.robots.tcp import descriptors
    frames = [d for d in descriptors(execution, worlds=True) if d['instance'] == instance and d['world_id'] == 0]
    frame = next((d for d in frames if d['tcp'] == tcp), frames[0] if frames and tcp == 'default' else None)
    binding = next((b for b in execution.model_bindings if b.instance == instance and b.world_id == 0), None)
    if frame is None or binding is None:
        raise ValueError(f'control stack: no robot {instance!r} with TCP {tcp!r}')
    return frame, binding


def joint_actuators(execution, binding):
    """The joint actuators of a robot the stack drives: all except the fixed chassis's base channel or its active drive's (the
    drive's actuator NAMES, drive.motor; a legged drive's .actuators is a device index array)."""
    base = set()
    if binding.semantics.get('base', {}).get('kind') == 'fixed':
        base.update(binding.semantics.get('channels', {}).get('base', {}).get('actuators', ()))
    for (world, owner), drive in getattr(execution, 'base_drives', {}).items():
        if owner == binding.instance:
            base |= set(getattr(drive, 'motor', ()) or ())
            names = getattr(drive, 'actuators', ())
            if isinstance(names, (list, tuple, set)):
                base |= {a for a in names if isinstance(a, str)}
    return [a for a in binding.actuators if a not in base]


def missing_limits(binding, actuators):
    """Actuators whose pack row cannot give an input speed: no max_speed, or a tendon row without its stroke."""
    declared = binding.source.get('actuator_limits', {})
    return [a for a in actuators if 'max_speed' not in declared.get(a, {})
            or ('tendon' in declared[a] and 'stroke' not in declared[a])]


def _si(value, unit):
    return float(value) * (1e-3 if unit.startswith('mm') else 1.)


def row_input_speed(row, slope, input_range, name='actuator'):
    """The datasheet speed of one pack actuator_limits row in its actuator's INPUT units per second, the same rule for
    every motor: a joint row (rad/s, m/s, mm/s) x ``slope`` = |d input / d joint| of the actuator's own law; a stroke
    row (the coordinate the datasheet speaks of, e.g. a gripper opening width) x input range / its declared stroke.
    Any row that declares a stroke (joint or tendon) uses the stroke rule: e.g. a jaw on a hinge whose datasheet gives
    a linear opening speed."""
    speed = _si(row['max_speed']['value'], row['speed_unit'])
    if 'stroke' in row:
        if input_range is None or input_range[0] is None:
            raise ValueError(f'control stack: {name} has no input range to scale its stroke')
        stroke = _si(row['stroke']['value'], row['stroke'].get('unit', row['speed_unit'].split('/')[0]))
        return speed * (input_range[1] - input_range[0]) / stroke
    if not slope > 0.:
        raise ValueError(f'control stack: the input of {name} is not a position law of joint {row["joint"]!r}; '
                         'its speed cannot be limited')
    return speed * slope


def speed_and_accel(speeds, fraction=None):
    """(speed, accel) lists: the input speeds x speed_fraction, accel = speed / ACCEL_RAMP_S."""
    fraction = checked_fraction(fraction)
    speed = [fraction * v for v in speeds]
    return speed, [v / ACCEL_RAMP_S for v in speed]


def input_speeds(execution, binding, actuators):
    """row_input_speed of each actuator of ``binding`` (Execution path; raw MuJoCo/MJWarp: control.raw)."""
    from ars.world.physics.control.joint_controller import actuator_equilibrium
    declared = binding.source['actuator_limits']
    coords, coefs, _, mapped = actuator_equilibrium(execution, [binding.actuators[a] for a in actuators])
    speeds = []
    for k, name in enumerate(actuators):
        row = declared[name]
        coordinate = binding.coordinates.get(row.get('joint'))
        slope = float(np.abs(coefs[k][coords[k] == coordinate].sum())) if mapped[k] and coordinate is not None else 0.
        speeds.append(row_input_speed(row, slope, binding.ranges[name], f'{binding.instance!r} {name}'))
    return speeds


def channel_limits(execution, binding, actuators, fraction=None):
    """(speed, accel) per actuator input from the robot pack (part.json actuator_limits), the same rule for every
    motor: speed = the datasheet speed in input units x speed_fraction; accel = speed / ACCEL_RAMP_S. An actuator
    without a usable declaration is refused."""
    missing = missing_limits(binding, actuators)
    if missing:
        raise ValueError(f'control stack: robot pack of {binding.instance!r} declares no usable max_speed for '
                         f'{missing} (part.json actuator_limits)')
    return speed_and_accel(input_speeds(execution, binding, actuators), fraction)


class ControlStack(Effect):
    """The control stack as a physics effect (base.contracts.physics.effects CONTROL_STACK, built for scenes with
    imported robots): before every substep it advances each robot's interpolation and gravity feed-forward; a reset
    holds the reset actuator inputs; a checkpoint restores its interpolation exactly (control.checkpoint)."""
    info = CONTROL_STACK

    def __init__(self, execution):
        self.execution = execution
        self.groups = {}  # instance -> JointSetpoints
        self.fractions = {}
        self.gravity = {}
        self._ctrl0 = {}  # instance -> world-0 ctrl indices of its channels
        self._equilibrium = {}
        self.started = False
        self.stream_recorder = None  # control.stream.ControlStreamRecorder while a recording runs
        self.stream_player = None    # control.stream.ControlStreamPlayer while a replay runs

    @classmethod
    def of(cls, execution):
        stack = control_stack_of(execution)
        if stack is None:
            raise ValueError('control stack: this execution has no imported robots')
        return stack

    # -- Effect hooks
    def start(self, states):
        """Every robot whose pack declares a usable speed for all its joint actuators goes under the stack."""
        for binding in self.execution.model_bindings:
            if binding.world_id == 0 and binding.instance not in self.groups:
                actuators = joint_actuators(self.execution, binding)
                if actuators and not missing_limits(binding, actuators):
                    self.joints(binding.instance)
        self.started = True

    def step_writes(self):
        """joint_f only while a robot's pack declares a gravity feed-forward (factors other than 1)."""
        return ('joint_f',) if any(g is not None for g in self.gravity.values()) else ()
    def before_control(self, state):
        """Start of a control tick, after the tick's commands: replay, then record, the applied control stream."""
        if self.stream_player is None and self.stream_recorder is None:
            return
        e = self.execution
        if self.stream_player is not None:
            self.stream_player.apply(e.step_count)
        if self.stream_recorder is not None:
            self.stream_recorder.record(e.step_count, e.generation)

    def record_stream(self):
        """Start recording the applied control stream (a new recorder; the previous one is dropped)."""
        from ars.world.physics.control.stream import ControlStreamRecorder
        self.stream_recorder = ControlStreamRecorder(self)
        return self.stream_recorder

    def stop_stream(self):
        """Detach the recorder; returns its stream (base.records.control_stream) or None."""
        recorder, self.stream_recorder = self.stream_recorder, None
        return None if recorder is None else recorder.collect()

    def replay_stream(self, stream):
        """Re-issue `stream` from its first tick on (None: stop a replay); returns the player."""
        from ars.world.physics.control.stream import ControlStreamPlayer
        self.stream_player = None if stream is None else ControlStreamPlayer(self, stream)
        return self.stream_player

    def before_substep(self, state, dt):
        for gravity in self.gravity.values():
            if gravity is not None:
                gravity.before_substep()
        for setpoints in self.groups.values():
            setpoints.before_substep()

    def reset(self, states):
        self.reset_worlds()

    def checkpoint(self, execution, providers):
        """The interpolation and feed-forward state of every stack-driven robot (namespace control_stack)."""
        if not self.groups:
            return None
        from ars.world.physics.control.checkpoint import ControlStackCheckpoint
        return ControlStackCheckpoint(self)

    @property
    def dt(self):
        config = self.execution.config
        return 1. / (config.control_hz * config.substeps)

    def joints(self, instance):
        """The JointSetpoints of ``instance`` (all worlds; created and attached on first use)."""
        existing = self.groups.get(instance)
        if existing is not None:
            return existing
        e = self.execution
        binding = next((b for b in e.model_bindings if b.instance == instance and b.world_id == 0), None)
        if binding is None:
            raise ValueError(f'control stack: unknown robot instance {instance!r}')
        actuators = joint_actuators(e, binding)
        fraction = self.fractions.get(instance)
        if fraction is None:  # the scene's own setting for this robot (ModelRobotInstance.speed_fraction)
            fraction = next((r.speed_fraction for r in e.config.model_robots if r.name == instance), None)
        speed, accel = channel_limits(e, binding, actuators, fraction)
        worlds = getattr(getattr(e, 'layout', None), 'count', 1)
        per_world = len(e.control.mujoco.ctrl) // worlds
        if worlds > 1:  # WorldExecution: world w's actuator a is entry w * per_world + world 0's index
            index = [[w * per_world + binding.actuators[a] for a in actuators] for w in range(worlds)]
        else:
            index = [[binding.actuators[a] for a in actuators]]
        ranges = [binding.ranges[a] or (-np.inf, np.inf) for a in actuators]
        setpoints = JointSetpoints(e.control.mujoco.ctrl, index, speed, accel, [r[0] for r in ranges],
                                   [r[1] for r in ranges], self.dt, names=actuators)
        from ars.world.physics.control.joint_controller import gravity_feedforward
        self.gravity[instance] = gravity_feedforward(e, instance, binding)
        if self.started:  # a captured CUDA graph does not hold the new group's kernels
            e.invalidate_graph()
        self._ctrl0[instance] = [binding.actuators[a] for a in actuators]
        self.fractions[instance] = checked_fraction(fraction)
        self.groups[instance] = setpoints
        return setpoints

    def set_speed_fraction(self, instance, fraction):
        """Per-task speed fraction of ``instance`` (rl-task action.joint.speed_fraction, agent policy)."""
        fraction = checked_fraction(fraction)
        setpoints = self.joints(instance)
        binding = next(b for b in self.execution.model_bindings if b.instance == instance and b.world_id == 0)
        speed, accel = channel_limits(self.execution, binding, list(setpoints.names), fraction)
        setpoints.set_limits(speed, accel)
        self.fractions[instance] = fraction
        return dict(zip(setpoints.names, speed))

    def set_default_speed(self, fraction):
        """`fraction` for every stack-driven robot whose scene entry sets no speed_fraction."""
        own = {r.name for r in self.execution.config.model_robots if r.speed_fraction is not None}
        for instance in [i for i in self.groups if i not in own]:
            self.set_speed_fraction(instance, fraction)

    def set_joint_target(self, instance, values, *, duration_s=None, world_id=0):
        """One waypoint for the named actuators of one world (the others keep their targets). duration_s: reach it in
        this long (stretched when the speed limit needs longer); None: as fast as the limits allow. Returns the
        projected target and whether the projection changed it (``limited``)."""
        setpoints = self.joints(instance)
        unknown = set(values) - set(setpoints.names)
        if unknown:
            raise ValueError(f'joint_target: {instance!r} has no stack-driven actuators {sorted(unknown)} '
                             f'(driven: {list(setpoints.names)})')
        current = setpoints.target_numpy(world_id)
        row = np.array(current, np.float32)
        for k, name in enumerate(setpoints.names):
            if name in values:
                row[k] = float(values[name])
        steps = None
        if duration_s is not None:
            need = np.abs(row - current) / (setpoints.speed_limits * self.dt)
            steps = max(substeps_for(float(duration_s), self.dt), int(np.ceil(need.max(initial=0.) - 1e-6)))
        setpoints.set_world(world_id, row, steps=steps)
        target = setpoints.target_numpy(world_id)
        clipped = np.clip(row, setpoints.lower_limits, setpoints.upper_limits)
        return dict(target={n: float(target[k]) for k, n in enumerate(setpoints.names) if n in values},
                    limited=bool(np.any(np.abs(target - clipped) > 1e-6)))

    def seconds_to(self, instance, values, *, world_id=0):
        """The time the speed limits and the acceleration ramp need for the named waypoint `values`, from where the
        ramps are now. Actuators the stack does not drive take none."""
        setpoints = self.joints(instance)
        here = setpoints.reference_numpy(world_id)
        travel = max((abs(values[name] - float(here[k]))/float(setpoints.speed_limits[k])
                      for k, name in enumerate(setpoints.names) if name in values), default=0.)
        return travel + ACCEL_RAMP_S if travel > 1e-6 else 0.

    def hold(self, instance=None, values=None, world_id=0):
        """Restart the interpolation of ``instance`` (all when None) from the current actuator inputs, or, for one
        instance, at ``values`` {actuator: input} (a teleport, joint_positions: D10)."""
        for owner, setpoints in self.groups.items():
            if instance is not None and owner != instance:
                continue
            if values is None:
                setpoints.hold()
            else:
                row = np.array(setpoints.setpoint_numpy(world_id), np.float32)
                for k, name in enumerate(setpoints.names):
                    if name in values:
                        row[k] = float(values[name])
                setpoints.hold_world(world_id, row)

    def reset_worlds(self, mask=None):
        """Every robot after a reset of the masked worlds (WorldExecution reset/reset_where; all when None): the
        interpolation holds the reset actuator inputs, the gravity feed-forward forgets its joint-force share, simulated motors
        start again at their start temperature."""
        for setpoints in self.groups.values():
            setpoints.hold(mask=mask)
        for gravity in self.gravity.values():
            if gravity is not None:
                gravity.forget(mask)
        if (motors := self.motors()) is not None:
            motors.reset_worlds(mask)

    def reset_to_state(self, instance=None, mask=None):
        """The set-state hook: after joint positions were written directly (a debug set-state, joint_positions), every
        layer restarts at the new state so the next substep neither jumps nor pulls back. The interpolation of
        ``instance`` (all when None) holds, in the masked worlds (all when None), the actuator inputs at which the
        robot's own actuator law holds the new joint positions (joint_controller.actuator_equilibrium; inputs it
        cannot map keep their value); joint_target becomes that hold; the gravity feed-forward needs nothing (it
        reads the solver's gravity terms every substep). Device-side, no host wait."""
        import torch
        e = self.execution
        state = wp_to_torch(e.state_0.joint_q)
        for owner, setpoints in self.groups.items():
            if instance is not None and owner != instance:
                continue
            setpoints._before_torch()
            maps = self._equilibrium.get(owner)
            if maps is None:
                from ars.world.physics.control.joint_controller import actuator_equilibrium
                coords, coefs, offset, mapped = actuator_equilibrium(e, self._ctrl0[owner])
                device = state.device
                maps = self._equilibrium[owner] = (torch.as_tensor(coords, device=device),
                                                   torch.as_tensor(coefs, device=device),
                                                   torch.as_tensor(offset, device=device),
                                                   torch.as_tensor(mapped, device=device))
            coords, coefs, offset, mapped = maps
            q = state.view(setpoints.worlds, -1)
            held = offset + (q[:, coords] * coefs).sum(-1)
            current = wp_to_torch(e.control.mujoco.ctrl)[wp_to_torch(setpoints._index).long()].view(held.shape)
            held = torch.where(mapped, held, current)
            lower = torch.as_tensor(setpoints.lower_limits, device=held.device)
            upper = torch.as_tensor(setpoints.upper_limits, device=held.device)
            setpoints.hold(torch.minimum(torch.maximum(held, lower), upper), mask=mask)

    def route_ctrl_write(self, write, mask=None):
        """Run a batched ctrl writer (``write()``, WorldExecution.set_controls) so that the entries it writes for
        stack-driven actuators become joint_target waypoints of the masked worlds (all when None), ramped by the
        interpolation, instead of jumps the next substep would undo. Device-side."""
        if not self.groups:
            return write()
        ctrl = wp_to_torch(self.execution.control.mujoco.ctrl)
        kept = []
        for setpoints in self.groups.values():
            setpoints._before_torch()
            index = wp_to_torch(setpoints._index).long()
            kept.append((setpoints, index, ctrl[index].clone()))
        write()
        for setpoints, index, old in kept:
            setpoints._before_torch()
            new = ctrl[index].view(setpoints.worlds, setpoints.channels).clone()
            ctrl[index] = old
            setpoints.set(new, mask=mask)

    # -- simulated motors (base.contracts.robots.motor_state)
    def motors(self, instance=None):
        """The Motors effect of this execution (that simulates ``instance``), or None."""
        found = next((e for e in self.execution.effects if e.info is MOTORS), None)
        return found if found is None or instance is None or found.spec(instance) is not None else None

    def motor_spec(self, instance):
        """MotorSpec of a robot with the motor model, else None."""
        found = self.motors(instance)
        return None if found is None else found.spec(instance)

    def motor_state(self, instance, world_id=0):
        """{field: one value per joint} after the last substep, or None; one device read."""
        found = self.motors(instance)
        return None if found is None else found.read(instance, world_id)

    def motor_arrays(self, instance):
        """The same fields as device arrays [worlds, joints] (int32 for flags), or None; no host copy."""
        found = self.motors(instance)
        return None if found is None else found.arrays(instance)

    def enable_motors(self, instance, joints=None, world_id=0):
        """The device's enable request for the named joints (all when None): {joint: reason}, '' = enabled. An enabled
        motor moves to its present target at once."""
        found = self.motors(instance)
        if found is None:
            raise ValueError(f'enable_motors: robot {instance!r} has no motor model in this scene (model_robots motor_model)')
        result = found.enable(instance, joints, world_id)
        if self.stream_recorder is not None and world_id == 0:
            found.requests.append((instance, tuple(result)))
        return result

    def owned(self, instance):
        setpoints = self.groups.get(instance)
        return set() if setpoints is None else set(setpoints.names)

    def state(self):
        return {owner: s.state() for owner, s in self.groups.items()}

    def restore(self, saved):
        for owner, state in saved.items():
            if owner in self.groups:
                self.groups[owner].restore(state)

    def carry_from(self, other, mapping=None):
        """Continue ``other``'s interpolation and feed-forward in this execution (a rebuilt topology, cutting): the
        carried actuator inputs keep ramping to the same joint_target; joint_f, carried too, keeps its feed-forward share."""
        import warp as wp
        self.restore(other.state())
        self.stream_player, self.stream_recorder = other.stream_player, other.stream_recorder
        if self.stream_player is not None:
            self.stream_player.rebind(self)
        if self.stream_recorder is not None:
            self.stream_recorder.rebind(self)
        for owner, gravity in self.gravity.items():
            if gravity is not None and (source := other.gravity.get(owner)) is not None:
                wp.copy(gravity.last, source.last)
        if (motors := self.motors()) is not None:
            motors.carry_from(other.motors())
