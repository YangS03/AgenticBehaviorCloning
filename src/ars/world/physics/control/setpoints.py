"""L3 of the control stack (base.contracts.robots.control): the interpolation controller between joint_target
waypoints and the actuator setpoints, for one group of actuator channels (an arm, or a gripper) in every world.

Every physics substep it advances a linear ramp from the previous commanded waypoint to the new one and moves the
setpoint after it with an acceleration-limited follower: velocity command = the time-optimal catch-up to the ramp's
next point, sign(e) min(|e| / dt, sqrt(2 accel |e|)), capped at the speed limit, its change per substep capped at
accel x dt. On a ramp it moves with the ramp (no lag); after a jump it brakes onto the ramp. (A linear gain
1 / tau would lag every streamed waypoint by tau = speed / accel = 50 ms.) The setpoint is written
into the actuator inputs (ctrl). Waypoints are projected first: clipped to the channel range, then to speed x duration
from the ramp's current position. The projected waypoint (``target``) is what callers record.

JointSetpoints works on any flat float32 ctrl array (an Execution's control.mujoco.ctrl, or a raw MuJoCo-Warp
mjw_data.ctrl), so raw-MuJoCo playgrounds use the same kernels as Execution and RL.
"""
import math

import numpy as np
import warp as wp


@wp.func
def _reference(start: float, goal: float, step: int, steps: int):
    if step <= 0:
        return start
    if step >= steps:
        return goal
    return start + (goal - start) * float(step) / float(steps)


@wp.kernel
def _advance(channels: int, dt: float, start: wp.array(dtype=float), goal: wp.array(dtype=float),
             step: wp.array(dtype=wp.int32), steps: wp.array(dtype=wp.int32), q: wp.array(dtype=float),
             v: wp.array(dtype=float), speed: wp.array(dtype=float), accel: wp.array(dtype=float),
             lower: wp.array(dtype=float), upper: wp.array(dtype=float), index: wp.array(dtype=wp.int32),
             ctrl: wp.array(dtype=float)):
    i = wp.tid()
    j = i % channels
    n, total = step[i], steps[i]
    after = _reference(start[i], goal[i], n + 1, total)
    if n < total:
        step[i] = n + 1
    vmax, amax = speed[j], accel[j]
    if amax > 0.:
        error = after - q[i]
        catch = wp.min(wp.abs(error) / dt, wp.sqrt(2. * amax * wp.abs(error)))
        command = wp.clamp(wp.sign(error) * catch, -vmax, vmax)
        change = amax * dt
        velocity = v[i] + wp.clamp(command - v[i], -change, change)
    else:  # no acceleration limit (grippers): the setpoint is the speed-capped reference
        velocity = wp.clamp((after - q[i]) / dt, -vmax, vmax)
    value = q[i] + velocity * dt
    if value <= lower[j] or value >= upper[j]:
        value = wp.clamp(value, lower[j], upper[j])
        velocity = 0.
    q[i] = value
    v[i] = velocity
    ctrl[index[i]] = value


@wp.kernel
def _waypoint(channels: int, dt: float, targets: wp.array(dtype=float), mask: wp.array(dtype=wp.bool),
              masked: int, fixed: int, delay: wp.array(dtype=wp.int32), delayed: int, start: wp.array(dtype=float),
              goal: wp.array(dtype=float), step: wp.array(dtype=wp.int32), steps: wp.array(dtype=wp.int32),
              speed: wp.array(dtype=float), lower: wp.array(dtype=float), upper: wp.array(dtype=float),
              force: wp.array(dtype=wp.int32), forced: int, issued: wp.array(dtype=wp.int32)):
    w = wp.tid()
    if masked != 0 and not mask[w]:
        return
    wait = int(0)
    if delayed != 0:
        wait = delay[w]
    total = fixed - wait
    # Channels whose new target equals their current one keep their ramp (unless forced: a recorded re-issue whose
    # projection kept the goal); the changed ones arrive together. `issued` marks them for the control stream.
    if fixed <= 0:  # as fast as the limits allow
        total = int(1)
        for j in range(channels):
            i = w * channels + j
            if targets[i] != goal[i] or (forced != 0 and force[i] != 0):
                here = _reference(start[i], goal[i], step[i], steps[i])
                distance = wp.abs(wp.clamp(targets[i], lower[j], upper[j]) - here)
                total = wp.max(total, int(wp.ceil(distance / (speed[j] * dt) - 1.e-6)))
    total = wp.max(total, int(1))
    for j in range(channels):
        i = w * channels + j
        if targets[i] == goal[i] and (forced == 0 or force[i] == 0):
            continue
        here = _reference(start[i], goal[i], step[i], steps[i])
        reach = speed[j] * dt * float(total)
        target = wp.clamp(wp.clamp(targets[i], lower[j], upper[j]), here - reach, here + reach)
        start[i] = here
        goal[i] = target
        step[i] = -wait
        steps[i] = total
        issued[i] = 1


@wp.kernel
def _hold(channels: int, values: wp.array(dtype=float), from_ctrl: int, mask: wp.array(dtype=wp.bool), masked: int,
          start: wp.array(dtype=float), goal: wp.array(dtype=float), step: wp.array(dtype=wp.int32),
          steps: wp.array(dtype=wp.int32), q: wp.array(dtype=float), v: wp.array(dtype=float),
          index: wp.array(dtype=wp.int32), ctrl: wp.array(dtype=float)):
    i = wp.tid()
    if masked != 0 and not mask[i // channels]:
        return
    value = float(0.)
    if from_ctrl != 0:
        value = ctrl[index[i]]
    else:
        value = values[i]
    start[i] = value
    goal[i] = value
    step[i] = 0
    steps[i] = 0
    q[i] = value
    v[i] = 0.
    ctrl[index[i]] = value


class JointSetpoints:
    """The interpolation state of ``channels`` actuator inputs in ``worlds`` worlds.

    index: (worlds, channels) ctrl entries; speed, accel: per channel (units/s, units/s^2; accel 0 = unlimited);
    lower, upper: per channel input range; dt: the physics substep. Starts holding the current ctrl values."""

    def __init__(self, ctrl, index, speed, accel, lower, upper, dt, *, names=()):
        index = np.asarray(index, np.int32)
        self.worlds, self.channels = index.shape
        self.names = tuple(names)
        self.dt = float(dt)
        speed = np.asarray(speed, np.float32)
        if not (np.isfinite(speed) & (speed > 0)).all():
            raise ValueError('joint setpoints: every channel needs a positive finite speed limit')
        self.speed_limits = speed
        self.ctrl = ctrl
        device = self.device = ctrl.device
        n = index.size
        self._index = wp.array(index.reshape(-1), dtype=wp.int32, device=device)
        self._speed = wp.array(speed, dtype=float, device=device)
        self._accel = wp.array(np.asarray(accel, np.float32), dtype=float, device=device)
        self._lower = wp.array(np.asarray(lower, np.float32), dtype=float, device=device)
        self._upper = wp.array(np.asarray(upper, np.float32), dtype=float, device=device)
        self._start, self._goal, self._q, self._v = (wp.zeros(n, dtype=float, device=device) for _ in range(4))
        self._step, self._steps = (wp.zeros(n, dtype=wp.int32, device=device) for _ in range(2))
        self._targets = wp.zeros(n, dtype=float, device=device)
        # Channels a waypoint re-commanded since the control stream last read them (world.physics.control.stream).
        self._issued = wp.zeros(n, dtype=wp.int32, device=device)
        self._force = wp.zeros(n, dtype=wp.int32, device=device)
        self._no_mask = wp.zeros(1, dtype=wp.bool, device=device)
        self._no_delay = wp.zeros(1, dtype=wp.int32, device=device)
        self.hold()

    # -- stream order between torch callers and the Warp stream these kernels run on (as WorldExecution does)
    def _after_torch(self, tensor):
        if self.device.is_cuda:
            import torch
            self.device.stream.wait_stream(wp.stream_from_torch(torch.cuda.current_stream(tensor.device)))
            tensor.record_stream(wp.stream_to_torch(self.device.stream))

    def _before_torch(self):
        if self.device.is_cuda:
            import torch
            torch.cuda.current_stream(self.device.ordinal).wait_stream(wp.stream_to_torch(self.device.stream))

    # -- state, as torch views (W, channels)
    @property
    def target(self):
        """The commanded (projected) waypoints: what a recorder stores and what relative actions build on."""
        self._before_torch()
        return wp.to_torch(self._goal).view(self.worlds, self.channels)

    @property
    def setpoint(self):
        """The interpolated setpoints written into ctrl at the last substep."""
        self._before_torch()
        return wp.to_torch(self._q).view(self.worlds, self.channels)

    def target_numpy(self, world=0):
        return self._goal.numpy().reshape(self.worlds, self.channels)[world]

    def setpoint_numpy(self, world=0):
        return self._q.numpy().reshape(self.worlds, self.channels)[world]

    def reference_numpy(self, world=0):
        """Where the ramps are now: what the next waypoint starts from."""
        rows = slice(world * self.channels, (world + 1) * self.channels)
        start, goal, step, steps = (getattr(self, a).numpy()[rows] for a in ('_start', '_goal', '_step', '_steps'))
        part = np.where(step >= steps, 1., np.clip(step / np.maximum(steps, 1), 0., 1.))
        return np.where(part == 1., goal, start + (goal - start) * part)

    @property
    def lower_limits(self):
        return self._lower.numpy()

    @property
    def upper_limits(self):
        return self._upper.numpy()

    def set_limits(self, speed, accel):
        speed = np.asarray(speed, np.float32)
        if not (np.isfinite(speed) & (speed > 0)).all():
            raise ValueError('joint setpoints: every channel needs a positive finite speed limit')
        self.speed_limits = speed
        self._speed.assign(speed)
        self._accel.assign(np.asarray(accel, np.float32))

    def _world_rows(self, world, row, source):
        rows = source.numpy().reshape(self.worlds, self.channels).copy()
        rows[world] = row
        mask = None
        if self.worlds > 1:
            flags = np.zeros(self.worlds, bool)
            flags[world] = True
            mask = wp.array(flags, dtype=wp.bool, device=self.device)
        return rows, mask

    def set_world(self, world, row, *, steps=None):
        """set() for one world from the host (agent and expert commands)."""
        rows, mask = self._world_rows(world, row, self._goal)
        self.set(rows, steps=steps, mask=mask)

    def hold_world(self, world, row):
        rows, mask = self._world_rows(world, row, self._q)
        self.hold(rows, mask=mask)

    def moving(self, world=0):
        """True while a ramp is unfinished or the setpoint has not settled on the target."""
        rows = slice(world * self.channels, (world + 1) * self.channels)
        step, steps = self._step.numpy()[rows], self._steps.numpy()[rows]
        return bool((step < steps).any() or np.abs(self._v.numpy()[rows]).max(initial=0.) > 0.)

    # -- commands
    def _flat(self, values):
        if isinstance(values, wp.array):
            return values.flatten()
        try:
            import torch
            if isinstance(values, torch.Tensor):
                if values.shape != (self.worlds, self.channels):
                    raise ValueError(f'joint setpoints: values must be shaped ({self.worlds}, {self.channels})')
                values = values.detach().to(dtype=torch.float32).contiguous()
                self._after_torch(values)
                return wp.from_torch(values.view(-1))
        except ImportError:
            pass
        array = np.asarray(values, np.float32)
        if array.shape != (self.worlds, self.channels):
            raise ValueError(f'joint setpoints: values must be shaped ({self.worlds}, {self.channels})')
        self._targets.assign(array.reshape(-1))
        return self._targets

    def _mask(self, mask):
        if mask is None:
            return self._no_mask, 0
        if not isinstance(mask, wp.array):
            import torch
            mask = mask.to(torch.bool).contiguous()
            self._after_torch(mask)
            mask = wp.from_torch(mask)
        return mask, 1

    def set(self, targets, *, steps=None, mask=None, delay=None, force=None):
        """New waypoints (worlds, channels). steps: the ramp length in substeps (an RL policy period; the waypoint is
        projected to reach no farther than speed x steps); None: as fast as the limits allow. delay: (worlds,) int32
        substeps the ramp waits first (randomised action delay), counted inside ``steps``. force: (worlds, channels)
        bools of channels re-commanded even when their target equals the current goal (a control-stream replay of a
        waypoint whose projection kept the goal); None: only changed targets start a ramp."""
        mask, masked = self._mask(mask)
        if delay is not None and not isinstance(delay, wp.array):
            if isinstance(delay, np.ndarray):
                delay = wp.array(delay.astype(np.int32), dtype=wp.int32, device=self.device)
            else:
                import torch
                delay = delay.to(torch.int32).contiguous()
                self._after_torch(delay)
                delay = wp.from_torch(delay)
        if force is not None:
            self._force.assign(np.asarray(force, np.int32).reshape(-1))
        wp.launch(_waypoint, dim=self.worlds, device=self.device,
                  inputs=[self.channels, self.dt, self._flat(targets), mask, masked, int(steps or 0),
                          self._no_delay if delay is None else delay, int(delay is not None), self._start, self._goal,
                          self._step, self._steps, self._speed, self._lower, self._upper, self._force,
                          int(force is not None), self._issued])

    def hold(self, values=None, mask=None):
        """Stop and hold ``values`` (worlds, channels) (default: the current ctrl entries, read on the device), in the
        masked worlds (a bool array per world): a reset, a scene carry or a set-state restarts the
        interpolation here. Not a motion command: callers pass the inputs the actuators already hold, or the ones
        that hold the robot still where a set-state put it (ControlStack.reset_to_state)."""
        mask, masked = self._mask(mask)
        wp.launch(_hold, dim=self.worlds * self.channels, device=self.device,
                  inputs=[self.channels, self._targets if values is None else self._flat(values), int(values is None),
                          mask, masked, self._start, self._goal, self._step,
                          self._steps, self._q, self._v, self._index, self.ctrl])

    # -- the substep hook (Execution._before_substep_hooks; raw playgrounds call it before each mj step)
    def before_substep(self, state=None, dt=None):
        wp.launch(_advance, dim=self.worlds * self.channels, device=self.device,
                  inputs=[self.channels, self.dt, self._start, self._goal, self._step, self._steps, self._q, self._v,
                          self._speed, self._accel, self._lower, self._upper, self._index, self.ctrl])

    def state(self):
        """Host copy of the interpolation state (checkpoint/history payload)."""
        return {name: getattr(self, '_' + name).numpy().copy() for name in ('start', 'goal', 'step', 'steps', 'q', 'v')}

    def restore(self, saved):
        for name, values in saved.items():
            getattr(self, '_' + name).assign(values)

    def resume_where(self, mask, start, goal, step, steps, v):
        """Continue a recorded ramp in the masked (worlds, channels) entries (torch, on the device): start, goal, step,
        steps and the follower velocity v as given, the setpoint q (and ctrl) unchanged. A reset to a moving recorded
        state uses it after hold(): the actuators keep the recorded input, the interpolation goes on toward the
        recorded waypoint instead of stopping there. goal is clipped to the channel range."""
        import torch
        self._before_torch()
        lower, upper = (wp.to_torch(a).view(1, self.channels) for a in (self._lower, self._upper))
        values = dict(start=start, goal=torch.minimum(torch.maximum(goal, lower), upper), step=step, steps=steps, v=v)
        for name, value in values.items():
            view = wp.to_torch(getattr(self, '_' + name)).view(self.worlds, self.channels)
            view.copy_(torch.where(mask, value.to(view.dtype), view))
            self._after_torch(view)


def substeps_for(seconds, dt):
    """Whole substeps covering ``seconds`` (at least 1)."""
    return max(1, math.ceil(seconds / dt - 1e-9))
