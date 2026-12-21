"""The applied control stream of the control stack (base.records.control_stream, ars.control-stream.v1): recording and
replay, one mechanism for every tier, tool and backend.

Every robot command ends in the ControlStack: a joint_target waypoint (JointSetpoints.set, whoever issued it: an agent
tool, a policy action, a planner, a controller, RL) or a direct actuator input for the actuators the stack does not drive.
ControlStreamRecorder runs in the stack's before_control hook, i.e. at the start of every control tick after all
commands for that tick were applied, and copies on the device what the tick will execute: per robot the projected
waypoints, their ramp length and phase, the channels re-commanded since the last tick and the direct inputs; effort
caps and speed fractions are host events. One small kernel per robot per tick, no device wait: full chunks go to
pinned host memory asynchronously and are read when the stream is collected.

ControlStreamPlayer is the replay: in the same hook, before the recorder, it re-issues the recorded waypoints through
JointSetpoints.set (the path every command takes) with the recorded ramp length and delay, writes the recorded direct
inputs and applies the recorded effort caps and speed fractions. The stack's command state (and so every actuator
input) depends only on the commands, never on the measured physics, so a replay from the same start checkpoint
executes the recorded actuator inputs exactly; the recorder running during a replay records the same stream.

Engines never see this: Execution only calls the stack's hook. World 0 of a multi-world execution is recorded."""
import numpy as np
import warp as wp

from ars.base.records.control_stream import ENABLE, EVENTS, ROW_FIELDS, SCHEMA, concatenate, empty, events_of

CHUNK = 1024  # ticks per device buffer before an asynchronous copy to (newly allocated, pinned) host memory


@wp.kernel
def _record(channels: int, direct: int, slot: int, goal: wp.array(dtype=float), step: wp.array(dtype=wp.int32),
            steps: wp.array(dtype=wp.int32), issued: wp.array(dtype=wp.int32), ctrl: wp.array(dtype=float),
            direct_index: wp.array(dtype=wp.int32), target: wp.array2d(dtype=float), ramp: wp.array2d(dtype=wp.int32),
            phase: wp.array2d(dtype=wp.int32), fresh: wp.array2d(dtype=wp.int32), inputs: wp.array2d(dtype=float)):
    i = wp.tid()
    if i < channels:
        target[slot, i] = goal[i]
        ramp[slot, i] = steps[i]
        phase[slot, i] = step[i]
        fresh[slot, i] = issued[i]
        issued[i] = 0
    if i < direct:
        inputs[slot, i] = ctrl[direct_index[i]]


@wp.kernel
def _write_inputs(index: wp.array(dtype=wp.int32), values: wp.array(dtype=float), ctrl: wp.array(dtype=float)):
    i = wp.tid()
    ctrl[index[i]] = values[i]


def robots_of(stack):
    """[(binding, JointSetpoints or None, direct actuator names)] of world 0, in model order."""
    rows = []
    for binding in stack.execution.model_bindings:
        if binding.world_id != 0:
            continue
        setpoints = stack.groups.get(binding.instance)
        owned = set(setpoints.names) if setpoints is not None else set()
        rows.append((binding, setpoints, [a for a in binding.actuators if a not in owned]))
    return rows


def _effort(execution, instance):
    return {name: tuple(float(v) for v in limits) for name, limits in execution.robots.actuator_effort_limits(instance).items()}


class _Track:
    """Device buffers of one robot."""

    def __init__(self, binding, setpoints, direct, device):
        self.instance, self.setpoints = binding.instance, setpoints
        self.channels = 0 if setpoints is None else setpoints.channels
        self.direct = direct
        self.width = max(self.channels, len(direct), 1)
        one = lambda dtype: wp.zeros(1, dtype=dtype, device=device)
        self.goal = setpoints._goal if setpoints else one(float)
        self.step = setpoints._step if setpoints else one(wp.int32)
        self.steps = setpoints._steps if setpoints else one(wp.int32)
        self.issued = setpoints._issued if setpoints else one(wp.int32)
        self.direct_index = wp.array([binding.actuators[a] for a in direct] or [0], dtype=wp.int32, device=device)
        c, d = max(self.channels, 1), max(len(direct), 1)
        self.buffers = dict(target=wp.zeros((CHUNK, c), dtype=float, device=device),
                            ramp=wp.zeros((CHUNK, c), dtype=wp.int32, device=device),
                            phase=wp.zeros((CHUNK, c), dtype=wp.int32, device=device),
                            issued=wp.zeros((CHUNK, c), dtype=wp.int32, device=device),
                            input=wp.zeros((CHUNK, d), dtype=float, device=device))
        self.command = self.ctrl = None

    def launch(self, ctrl, slot, device):
        # A recorded launch: per tick only the slot changes (no argument packing on the host).
        if self.command is None or self.ctrl is not ctrl:
            b = self.buffers
            self.ctrl = ctrl
            self.command = wp.launch(_record, dim=self.width, device=device, record_cmd=True,
                                     inputs=[self.channels, len(self.direct), slot, self.goal, self.step, self.steps,
                                             self.issued, ctrl, self.direct_index, b['target'], b['ramp'], b['phase'],
                                             b['issued'], b['input']])
        else:
            self.command.set_param_at_index(2, slot)
        self.command.launch()


class ControlStreamRecorder:
    """Records the stack's applied commands at the start of every control tick while attached (ControlStack.record)."""

    def __init__(self, stack):
        self.stack = stack
        self._bind(stack)
        self.parts = []      # collected host parts (streams)
        self._pending = []   # (event, host arrays, ticks, generations, effort rows, speed rows) of copied chunks
        self._reset_chunk()
        self.rows = 0        # rows recorded so far (event row indices)
        self._effort = {}    # (robot index, actuator) -> limits currently applied
        self._speed = {}     # robot index -> fraction
        self._effort_names = [[] for _ in self.tracks]
        self._motor_names = [[] for _ in self.tracks]

    def _bind(self, stack):
        execution = stack.execution
        self.device = execution.control.mujoco.ctrl.device
        self.tracks = [_Track(b, s, d, self.device) for b, s, d in robots_of(stack)]
        self.motors = stack.motors()
        if self.motors is not None:
            self.motors.requests.clear()
        # Re-commands before recording started are not part of the stream (and would mark the first tick).
        for track in self.tracks:
            if track.setpoints is not None:
                track.setpoints._issued.zero_()

    def robots(self):
        return [dict(instance=t.instance, joint_target=list(t.setpoints.names) if t.setpoints else [],
                     actuator_input=list(t.direct), effort_limit=self._effort_names[k],
                     **({'motor': self._motor_names[k]} if any(self._motor_names) else {})) for k, t in enumerate(self.tracks)]

    def _reset_chunk(self):
        self.slot, self.ticks, self.generations, self.effort_rows, self.speed_rows, self.enable_rows = 0, [], [], [], [], []

    def record(self, tick, generation):
        execution = self.stack.execution
        ctrl = execution.control.mujoco.ctrl
        for track in self.tracks:
            track.launch(ctrl, self.slot, self.device)
        self._events(tick)
        self.ticks.append(int(tick))
        self.generations.append(int(generation))
        self.slot += 1
        self.rows += 1
        if self.slot == CHUNK:
            self._copy()

    def _events(self, tick):
        execution, row = self.stack.execution, self.rows
        for k, track in enumerate(self.tracks):
            applied = _effort(execution, track.instance)
            for name in set(applied) | {n for (r, n) in self._effort if r == k}:
                limits = applied.get(name)
                if self._effort.get((k, name)) != limits:
                    if name not in self._effort_names[k]:
                        self._effort_names[k].append(name)
                    self.effort_rows.append((tick, row, k, self._effort_names[k].index(name),
                                             limits if limits is not None else (np.nan, np.nan)))
                    if limits is None:
                        self._effort.pop((k, name), None)
                    else:
                        self._effort[k, name] = limits
            fraction = self.stack.fractions.get(track.instance)
            if fraction is not None and self._speed.get(k) != fraction:
                self._speed[k] = fraction
                self.speed_rows.append((tick, row, k, float(fraction)))
            if self.motors is not None:
                for name in [n for owner, names in self.motors.requests if owner == track.instance for n in names]:
                    if name not in self._motor_names[k]:
                        self._motor_names[k].append(name)
                    self.enable_rows.append((tick, row, k, self._motor_names[k].index(name)))
        if self.motors is not None:
            self.motors.requests.clear()

    def _copy(self):
        """Queue the current chunk's device rows for host memory (asynchronous on CUDA) and start a new chunk."""
        n = self.slot
        if n == 0 and not self.effort_rows and not self.speed_rows:
            return
        host = []
        pinned = self.device.is_cuda
        for track in self.tracks:
            copies = {}
            for name, buffer in track.buffers.items():
                out = wp.empty(buffer.shape, dtype=buffer.dtype, device='cpu', pinned=pinned)
                wp.copy(out, buffer)
                copies[name] = out
            host.append(copies)
        event = None
        if pinned:
            event = wp.Event(self.device)
            wp.get_stream(self.device).record_event(event)
        self._pending.append((event, host, n, self.ticks, self.generations, self.effort_rows, self.speed_rows, self.enable_rows))
        self._reset_chunk()

    def _part(self, host, n, ticks, generations, effort_rows, speed_rows, enable_rows):
        arrays = dict(tick=np.asarray(ticks, np.int64), generation=np.asarray(generations, np.int64))
        for k, (track, copies) in enumerate(zip(self.tracks, host)):
            for field, dtype, mode in ROW_FIELDS:
                width = track.channels if mode == 'joint_target' else len(track.direct)
                arrays[f'r{k}.{field}'] = copies[field].numpy()[:n, :width].astype(dtype)
        for kind, rows, fields in (('effort', effort_rows, EVENTS['effort']), ('speed', speed_rows, EVENTS['speed']),
                                   *([('enable', enable_rows, ENABLE)] if enable_rows else [])):
            for column, (field, dtype) in enumerate(fields):
                values = [row[column] for row in rows]
                shape = (len(values), 2) if field == 'limits' else (len(values),)
                arrays[f'{kind}.{field}'] = np.asarray(values, dtype).reshape(shape)
        return dict(header=dict(schema=SCHEMA, robots=self.robots()), arrays=arrays)

    def collect(self):
        """Every row recorded so far as one stream (waits for the copied chunks; owner thread)."""
        self._copy()
        for event, *rest in self._pending:
            if event is not None:
                wp.synchronize_event(event)
            self.parts.append(self._part(*rest))
        self._pending = []
        # Row indices of events are per part; concatenate shifts them by the rows before each part.
        parts = []
        start = 0
        for part in self.parts:
            for kind in events_of(part['arrays']):
                part['arrays'][f'{kind}.row'] = part['arrays'][f'{kind}.row'] - start
            start += len(part['arrays']['tick'])
            parts.append(part)
        self.parts = []
        stream = concatenate(parts) or empty(self.robots())
        stream['header']['robots'] = self.robots()
        self.parts = [stream]
        return stream

    def rebind(self, stack):
        """Continue on a rebuilt execution's stack (a topology change, ControlStack.carry_from)."""
        self.collect()
        self.stack = stack
        self._bind(stack)


class ControlStreamPlayer:
    """Re-issues a recorded stream (base.records.control_stream) tick by tick through the stack."""

    def __init__(self, stack, stream):
        arrays = stream['arrays']
        if not len(arrays['tick']):
            raise ValueError('control stream: no ticks to replay')
        self.ticks = {int(t): r for r, t in enumerate(arrays['tick'])}
        self.first, self.last = int(arrays['tick'][0]), int(arrays['tick'][-1])
        self.arrays = arrays
        self.robots = stream['header']['robots']
        self._bind(stack)
        self.events = {}
        for kind, fields in events_of(arrays).items():
            for e in range(len(arrays[f'{kind}.tick'])):
                row = int(arrays[f'{kind}.row'][e])
                self.events.setdefault(row, []).append((kind, {f: arrays[f'{kind}.{f}'][e] for f, _ in fields}))
        # The goal each stack channel holds now (host shadow): channels another group re-commands at the same tick
        # are passed at their current goal, so each set() call starts only its own group's ramps.
        self.goals = {k: setpoints.target_numpy(0).astype(np.float32).copy()
                      for k, (_, setpoints, _) in enumerate(self.tracks) if setpoints is not None}
        self.applied = 0
        self.done = False

    def rebind(self, stack):
        """Continue on a rebuilt execution's stack (ControlStack.carry_from)."""
        self._bind(stack)

    def _bind(self, stack):
        self.stack = stack
        live = {b.instance: (b, s, d) for b, s, d in robots_of(stack)}
        self.tracks = []
        for robot in self.robots:
            binding, setpoints, direct = live.get(robot['instance'], (None, None, None))
            if binding is None:
                raise ValueError(f"control stream: robot {robot['instance']!r} is not in this scene")
            if list(setpoints.names if setpoints else ()) != list(robot['joint_target']) or list(direct) != list(robot['actuator_input']):
                raise ValueError(f"control stream: robot {robot['instance']!r} drives other actuators than recorded")
            index = wp.array([binding.actuators[a] for a in direct] or [0], dtype=wp.int32, device=stack.execution.control.mujoco.ctrl.device)
            self.tracks.append((binding, setpoints, index))

    def apply(self, tick):
        row = self.ticks.get(int(tick))
        if row is None:
            self.done = tick > self.last
            return
        execution = self.stack.execution
        for kind, event in self.events.get(row, ()):
            robot = self.robots[int(event['robot'])]
            if kind == 'speed':
                self.stack.set_speed_fraction(robot['instance'], float(event['fraction']))
            elif kind == 'enable':
                self.stack.enable_motors(robot['instance'], [robot['motor'][int(event['motor'])]])
            else:
                name = robot['effort_limit'][int(event['actuator'])]
                limits = event['limits']
                if np.isnan(limits).any():
                    execution.robots.clear_actuator_effort_cap(robot['instance'], name)
                else:
                    from ars.world.physics.probes.actuator_effort import EffortCap
                    execution.robots.set_actuator_effort_cap(robot['instance'], name,
                                                             EffortCap(execution, robot['instance'], name), limits)
        a = self.arrays
        for k, (binding, setpoints, index) in enumerate(self.tracks):
            if setpoints is not None and setpoints.channels:
                issued = (a[f'r{k}.issued'][row] != 0) & (a[f'r{k}.phase'][row] <= 0)
                target = a[f'r{k}.target'][row]
                if issued.any():
                    ramp, phase, goals = a[f'r{k}.ramp'][row], a[f'r{k}.phase'][row], self.goals[k]
                    mask = None
                    if setpoints.worlds > 1:
                        flags = np.zeros(setpoints.worlds, bool)
                        flags[0] = True
                        mask = wp.array(flags, dtype=wp.bool, device=setpoints.device)
                    for length, wait in sorted({(int(r), int(-p)) for r, p in zip(ramp[issued], phase[issued])}):
                        group = issued & (ramp == length) & (-phase == wait)
                        goals[group] = target[group]
                        force = np.zeros((setpoints.worlds, setpoints.channels), bool)
                        force[0] = group
                        delay = np.full(setpoints.worlds, wait, np.int32) if wait else None
                        setpoints.set(np.broadcast_to(goals, (setpoints.worlds, setpoints.channels)), steps=length + wait,
                                      mask=mask, delay=delay, force=force)
                self.goals[k] = target.astype(np.float32).copy()
            inputs = a[f'r{k}.input'][row]
            if len(inputs):  # every tick: a base drive's own controller may have written these entries before the hook
                values = wp.array(inputs.astype(np.float32), dtype=float, device=index.device)
                wp.launch(_write_inputs, dim=len(inputs), device=index.device,
                          inputs=[index, values, execution.control.mujoco.ctrl])
        self.applied += 1
