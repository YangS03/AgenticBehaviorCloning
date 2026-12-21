"""The simulated motors of one Execution (base.contracts.robots.motor_state): current, heat, protection, faults.

Built only when a robot entry of the scene has `motor_model`; every number comes from the pack's controller.json
(base.contracts.robots.controller). Without the switch this effect does not exist and costs nothing.

Before every substep it writes the actuator force range of the motors in the live MuJoCo model: the range the scene gives
(pack, effort caps, randomisation) cut to torque_per_ampere x the current allowed now, 0 for a disabled motor. So the
solver itself applies the limit, as the drive does. After the substep it reads the actuator forces and advances, per joint,

    current   i  = joint torque / torque_per_ampere
    heat      P  = resistance x i^2
    joint     dT = own share of P + neighbour_share x P of each neighbour - (T - body) / to_body
    body      dS = sum of (T - body) / to_body - S / body_to_ambient            (one body per device)
    winding   dW = P - W / winding_to_joint                                     (rise above the joint, reported as hidden)

with T and S as rises above the steady state without load, and then the device's protection: warning, falling current
limit, fault, clearing. "own share" is 1 - neighbour_share x the mean number of neighbours: one number for the whole
device, as neighbour_share is, so an evenly loaded device keeps exactly the heat its motors made. A joint stopped by the
protection gives no torque until `enable`.

A write by someone else to the force range (an effort cap, a randomised limit, a model push) becomes the new given range.
The same kernels run on both devices; one world with MuJoCo C, any number with MuJoCo-Warp.
"""
import json
from pathlib import Path

import numpy as np
import warp as wp

from ars.base.contracts.physics.effects import MOTORS, Effect
from ars.base.contracts.robots import controller
from ars.base.contracts.robots.motor_state import (ENABLE_FAULT_ACTIVE, ENABLE_OK, FIELDS, REPORTED, UNPUBLISHED, MotorCode,
                                                   MotorSpec)
from ars.base.sim.checkpoint.composer import ArrayProvider
from ars.base.sim.solvers import mujoco_solver

NEVER = 1e30  # degC: a limit the device does not have
SIGNALS = {'current_a': 'current', 'chip_temperature_c': 'temperature', 'current_limit_active': 'current_limited',
           'enabled': 'enabled', 'error_code': 'error_code'}


@wp.struct
class Motor:
    """Constants of one joint motor. `body` is the device it heats, `first_near`.. its neighbours in the pair list."""
    actuator: wp.int32
    gear: float
    torque_per_ampere: float
    max_current: float
    resistance: float
    own_share: float
    neighbour_share: float
    first_near: wp.int32
    last_near: wp.int32
    heat_capacity: wp.float64
    to_body: wp.float64
    winding_capacity: wp.float64
    winding_to_joint: wp.float64
    idle_c: float
    warning_c: float
    warning_clear_c: float
    derating_start_c: float
    derating_end_c: float
    derated_current: float
    fault_c: float
    fault_clear_c: float
    warning_code: wp.int32
    fault_code: wp.int32
    enables_itself: wp.int32


@wp.struct
class Body:
    """One device: the joints first..last share its heat."""
    first: wp.int32
    last: wp.int32
    heat_capacity: wp.float64
    to_ambient: wp.float64


@wp.func
def _allowed_current(m: Motor, chip: float):
    if chip <= m.derating_start_c:
        return m.max_current
    if chip >= m.derating_end_c:
        return wp.min(m.derated_current, m.max_current)
    part = (chip - m.derating_start_c) / (m.derating_end_c - m.derating_start_c)
    return wp.min(m.max_current, m.max_current + part * (m.derated_current - m.max_current))


@wp.kernel
def _limit(motors: wp.array(dtype=Motor), chip: wp.array2d(dtype=float), enabled: wp.array2d(dtype=wp.int32),
           given: wp.array2d(dtype=wp.vec2), written: wp.array2d(dtype=wp.vec2), allowed: wp.array2d(dtype=float),
           torque_limit: wp.array2d(dtype=float), force_range: wp.array2d(dtype=wp.vec2)):
    w, j = wp.tid()
    m = motors[j]
    live = force_range[w, m.actuator]
    if live[0] != written[w, j][0] or live[1] != written[w, j][1]:
        given[w, j] = live
    current = 0.0
    if enabled[w, j] != 0:
        current = _allowed_current(m, chip[w, j])
    allowed[w, j] = current
    force = m.torque_per_ampere * current / wp.abs(m.gear)
    cut = wp.vec2(wp.clamp(given[w, j][0], -force, force), wp.clamp(given[w, j][1], -force, force))
    torque_limit[w, j] = wp.max(wp.abs(cut[0]), wp.abs(cut[1])) * wp.abs(m.gear)
    written[w, j] = cut
    force_range[w, m.actuator] = cut


@wp.kernel
def _advance(motors: wp.array(dtype=Motor), bodies: wp.array(dtype=Body), near: wp.array(dtype=wp.int32), dt: float,
             force: wp.array2d(dtype=float), written: wp.array2d(dtype=wp.vec2), current: wp.array2d(dtype=float),
             chip: wp.array2d(dtype=float), winding: wp.array2d(dtype=float), cut: wp.array2d(dtype=wp.int32),
             enabled: wp.array2d(dtype=wp.int32), warned: wp.array2d(dtype=wp.int32), tripped: wp.array2d(dtype=wp.int32),
             code: wp.array2d(dtype=wp.int32), last_code: wp.array2d(dtype=wp.int32), faults: wp.array2d(dtype=wp.int32),
             joint_rise: wp.array2d(dtype=wp.float64), winding_rise: wp.array2d(dtype=wp.float64),
             body_rise: wp.array2d(dtype=wp.float64)):
    w, b = wp.tid()
    body = bodies[b]
    step = wp.float64(dt)
    rise = body_rise[w, b]
    for j in range(body.first, body.last):
        m = motors[j]
        f = force[w, m.actuator]
        current[w, j] = f * m.gear / m.torque_per_ampere
        at_edge = f >= written[w, j][1] or f <= written[w, j][0]
        cut[w, j] = wp.where(at_edge and enabled[w, j] != 0, 1, 0)
    into_body = wp.float64(0.0)
    for j in range(body.first, body.last):
        m = motors[j]
        heat = m.resistance * current[w, j] * current[w, j]
        nearby = float(0.0)
        for k in range(m.first_near, m.last_near):
            nearby += current[w, near[k]] * current[w, near[k]] * motors[near[k]].resistance
        flow = (joint_rise[w, j] - rise) / m.to_body
        into_body += flow
        received = wp.float64(m.own_share * heat + m.neighbour_share * nearby)
        joint_rise[w, j] += step * (received - flow) / m.heat_capacity
        winding_rise[w, j] += step * (wp.float64(heat) - winding_rise[w, j] / m.winding_to_joint) / m.winding_capacity
        t = m.idle_c + float(joint_rise[w, j])
        chip[w, j] = t
        winding[w, j] = t + float(winding_rise[w, j])
        if t > m.warning_c:
            warned[w, j] = 1
        elif t < m.warning_clear_c:
            warned[w, j] = 0
        if t > m.fault_c and tripped[w, j] == 0:
            tripped[w, j] = 1
            enabled[w, j] = 0
            faults[w, j] += 1
            last_code[w, j] = m.fault_code
        elif t < m.fault_clear_c and tripped[w, j] != 0:
            tripped[w, j] = 0
            if m.enables_itself != 0:
                enabled[w, j] = 1
        if tripped[w, j] != 0:
            code[w, j] = m.fault_code
        elif warned[w, j] != 0:
            code[w, j] = m.warning_code
        else:
            code[w, j] = 0
    body_rise[w, b] = rise + step * (into_body - rise / body.to_ambient) / body.heat_capacity


class MotorsCheckpoint(ArrayProvider):
    """Heat, protection and enable state of every simulated motor (namespace `motors`)."""
    namespace = 'motors'
    version = 'ars.motors-checkpoint.v1'

    def __init__(self, motors):
        self.motors = motors

    def identity(self):
        return dict(joints={k: list(v.joints) for k, v in self.motors.specs.items()}, constants=self.motors.digest)

    def model_writes(self):
        return self.motors.writes

    def check_live(self):
        if not self.motors.as_built():
            raise ValueError('a torque limit of a simulated motor was changed since the scene was built')

    def arrays(self):
        return [(f'motors.{name}', array) for name, array in self.motors.state.items()]


def _records(instance, binding):
    """The controller records of a robot that carry a complete motor model."""
    folder = Path(instance.pack).parent
    data = controller.load(folder)
    joints = list(binding.dofs)
    # A record names driven joints; which of the robot's joints those are, the file itself says.
    found = [r for r in controller.records(data, joints)] if data is not None else []
    missing, usable = [], []
    for record in found:
        needs = [f'{s}.{f}' for s, names in controller.MOTOR_NEEDS.items() for f in names
                 if f not in record.data.get(s, {})]
        if needs:
            missing.append(f'{record.data["device"]["name"]} lacks {", ".join(needs)}')
        else:
            usable.append(record)
    if not usable:
        why = '; '.join(missing) if missing else f'{folder / controller.FILE} is absent or has no motor data'
        raise ValueError(f'motor_model of robot {instance.name!r}: the pack cannot simulate its motors ({why})')
    return usable


class Motors(Effect):
    """The simulated motors as a physics effect; ControlStack hands its motor methods to it."""
    info = MOTORS

    def __init__(self, execution):
        self.execution = execution
        self.solver = mujoco_solver(execution.solver)
        if self.solver is None:
            raise ValueError('motor_model needs the MuJoCo solver')
        self.cpu = bool(self.solver.use_mujoco_cpu)
        self.worlds = int(getattr(getattr(execution, 'layout', None), 'count', 1))
        self.device = wp.get_device('cpu') if self.cpu else execution.model.device
        self.actuator_of = self._actuators()
        self.specs, self.slices = {}, {}
        self.requests = []  # (instance, joints) since the last control tick, for the stream recorder
        motors, bodies, near, start = [], [], [], []
        for instance in execution.config.model_robots:
            if instance.motor_model is None:
                continue
            binding = next(b for b in execution.model_bindings if b.instance == instance.name and b.world_id == 0)
            first, specs = len(motors), []
            for record in _records(instance, binding):
                specs.append(self._device(instance, binding, record, motors, bodies, near, start))
            spec = specs[0]
            if any((s.warning_c, s.derating_c, s.fault_c, s.fault_clear_c, s.reported, s.codes)
                   != (spec.warning_c, spec.derating_c, spec.fault_c, spec.fault_clear_c, spec.reported, spec.codes) for s in specs):
                raise ValueError(f'motor_model of robot {instance.name!r}: its devices have different motors; one kind per robot')
            merge = lambda name: tuple(v for s in specs for v in getattr(s, name))
            self.specs[instance.name] = MotorSpec(**{**vars(spec), 'joints': merge('joints'), 'max_current_a': merge('max_current_a'),
                                                     'torque_per_ampere': merge('torque_per_ampere')})
            self.slices[instance.name] = slice(first, len(motors))
        self.count, self.bodies = len(motors), len(bodies)
        import hashlib
        self.digest = hashlib.sha256(json.dumps([motors, bodies, near], sort_keys=True).encode()).hexdigest()
        self._motors = self._structs(Motor, motors)
        self._bodies = self._structs(Body, bodies)
        self._near = wp.array(near or [0], dtype=wp.int32, device=self.device)
        self._allocate(start)
        self._bind_solver()

    # -- building
    def _actuators(self):
        """{Newton dof of world 0: MuJoCo actuator} of the actuators that drive one joint directly."""
        import mujoco
        mj = self.solver.mj_model
        to_newton = np.asarray(self.solver.mjc_dof_to_newton_dof.numpy()).reshape(-1)
        kinds = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
        return {int(to_newton[mj.jnt_dofadr[mj.actuator_trnid[a, 0]]]): a for a in range(mj.nu) if int(mj.actuator_trntype[a]) in kinds}

    def _device(self, instance, binding, record, motors, bodies, near, start):
        """Append one device's constants; returns its MotorSpec."""
        mj, switch = self.solver.mj_model, instance.motor_model
        # The joints of a record are those with a torque constant; undriven joints of the model are not in the file.
        table = [j for j, v in zip(record.joints, record.values('motors', 'torque_per_ampere'))
                 if v is not None and binding.dofs[j] in self.actuator_of]
        record = controller.DeviceRecord(record.data, record.prefix, tuple(table))
        if missing := record.missing_for_motors() or ([] if table else ['driven joints']):
            raise ValueError(f'motor_model of robot {instance.name!r}: {record.data["device"]["name"]} has no {", ".join(missing)}')
        loose = [j for j in table if not mj.actuator_forcelimited[self.actuator_of[binding.dofs[j]]]]
        if loose:
            raise ValueError(f'motor_model of robot {instance.name!r}: the pack gives no torque limit for {loose}')
        values = lambda section, field, default=None: record.values(section, field, default)
        first, own = len(motors), [j[len(record.prefix):] for j in table]
        neighbours = {j: [] for j in own}
        for a, b in record.data.get('neighbours', ()):
            if a in neighbours and b in neighbours:
                neighbours[a].append(first + own.index(b))
                neighbours[b].append(first + own.index(a))
        share = values('thermal', 'neighbour_share', 0.)
        mean = sum(len(v) for v in neighbours.values()) / len(own)
        ambient, idle = values('thermal', 'ambient'), values('thermal', 'idle_temperature')
        room = switch.get('ambient_c')
        idle = [t if room is None else t + room - a for t, a in zip(idle, ambient)]
        codes = [MotorCode(**{k: c[k] for k in ('code', 'name', 'severity', 'text', 'recovery')})
                 for c in record.data.get('codes', ()) if c['simulated']]
        code = lambda severity, default: next((c.code for c in codes if c.severity == severity), default)
        columns = zip(own, idle, share, *(values(s, f, d) for s, f, d in (
            ('motors', 'torque_per_ampere', None), ('motors', 'max_current', None), ('motors', 'resistance', None),
            ('thermal', 'heat_capacity', None), ('thermal', 'to_body', None), ('thermal', 'winding_heat_capacity', 1.),
            ('thermal', 'winding_to_joint', 1e-9), ('protection', 'warning', NEVER), ('protection', 'warning_clear', NEVER),
            ('protection', 'derating_start', NEVER), ('protection', 'derating_end', NEVER), ('protection', 'derated_current', 0.),
            ('protection', 'fault', None), ('protection', 'fault_clear', None), ('protection', 'enable_after_fault', False))))
        for (joint, idle_c, near_share, kt, max_current, resistance, capacity, to_body, winding_c, winding_r, warning,
             warning_clear, start_c, end_c, derated, fault, fault_clear, asks) in columns:
            a = self.actuator_of[binding.dofs[record.prefix + joint]]
            if winding_r < 1e-6:  # no winding data: the winding is as warm as the joint
                winding_c, winding_r = NEVER, 1.
            near.extend(neighbours[joint])
            motors.append(dict(
                actuator=a, gear=float(mj.actuator_gear[a, 0]), torque_per_ampere=kt, max_current=max_current, resistance=resistance,
                own_share=1. - near_share * mean, neighbour_share=near_share, first_near=len(near) - len(neighbours[joint]),
                last_near=len(near), heat_capacity=capacity, to_body=to_body, winding_capacity=winding_c, winding_to_joint=winding_r,
                idle_c=idle_c, warning_c=warning, warning_clear_c=warning if warning_clear == NEVER else warning_clear,
                derating_start_c=start_c, derating_end_c=max(end_c, start_c), derated_current=derated, fault_c=fault,
                fault_clear_c=fault_clear, warning_code=code('warning', 0), fault_code=code('stop', UNPUBLISHED),
                enables_itself=int(not asks)))
        body_capacity, to_ambient = record.value('thermal', 'body_heat_capacity'), record.value('thermal', 'body_to_ambient')
        bodies.append(dict(first=first, last=len(motors), heat_capacity=body_capacity, to_ambient=to_ambient))
        # A given start temperature: the state an even load on all joints reaches, the body warm in proportion.
        rises = [0. if switch.get('start_temperature_c') is None else switch['start_temperature_c'] - t for t in idle]
        to_body = sum(m['to_body'] for m in motors[first:]) / len(own)
        body_part = len(own) * to_ambient / (to_body + len(own) * to_ambient)
        start.append((rises, body_part * sum(rises) / len(own)))
        one = lambda section, field: record.value(section, field)
        return MotorSpec(
            joints=tuple(table), max_current_a=tuple(map(float, values('motors', 'max_current'))),
            torque_per_ampere=tuple(map(float, values('motors', 'torque_per_ampere'))), warning_c=one('protection', 'warning'),
            warning_clear_c=one('protection', 'warning_clear'),
            derating_c=(one('protection', 'derating_start'), one('protection', 'derating_end')),
            derated_current_a=one('protection', 'derated_current'), fault_c=one('protection', 'fault'),
            fault_clear_c=one('protection', 'fault_clear'),
            reported=tuple(f for f, (_, _, seen, _) in FIELDS.items() if seen == REPORTED and one('signals', SIGNALS[f])),
            report_hz=one('signals', 'rate_hz'), codes=tuple(codes),
            estimated=tuple(f'{s}.{f}' for s, names in controller.FIELDS.items() for f, (_, _, used, _) in names.items()
                            if used == controller.MOTOR and record.data.get(s, {}).get(f, {}).get('level') in controller.UNCERTAIN))

    def _structs(self, kind, rows):
        items = []
        for row in rows:
            item = kind()
            for name, value in row.items():
                setattr(item, name, value)
            items.append(item)
        return wp.array(items, dtype=kind, device=self.device)

    def _allocate(self, start):
        shape = (self.worlds, self.count)
        joint = np.concatenate([rises for rises, _ in start])
        idle = self._motors.numpy()['idle_c']
        temperature = (idle + joint).astype(np.float32)
        grid = lambda row, dtype, n=self.count: wp.array(np.broadcast_to(np.asarray(row), (self.worlds, n)).copy(), dtype=dtype, device=self.device)
        rows = dict(current=(np.zeros(self.count), float), chip=(temperature, float), winding=(temperature, float),
                    allowed=(np.zeros(self.count), float), torque_limit=(np.zeros(self.count), float))
        rows.update({name: (np.full(self.count, int(name == 'enabled')), wp.int32)
                     for name in ('cut', 'enabled', 'warned', 'tripped', 'code', 'last_code', 'faults')})
        rows.update(joint_rise=(joint, wp.float64), winding_rise=(np.zeros(self.count), wp.float64))
        self.state = {name: grid(row, dtype) for name, (row, dtype) in rows.items()}
        self.state['body_rise'] = grid([body for _, body in start], wp.float64, self.bodies)
        self._start = {name: wp.clone(array) for name, array in self.state.items()}
        self._given = wp.zeros(shape, dtype=wp.vec2, device=self.device)
        self._written = wp.zeros(shape, dtype=wp.vec2, device=self.device)

    def _bind_solver(self):
        """The live force range and forces as (worlds, actuators) arrays; on MuJoCo C copies of the host arrays."""
        nu = self.solver.mj_model.nu
        if self.cpu:
            self._range = wp.zeros((1, nu), dtype=wp.vec2, device='cpu')
            self._force = wp.zeros((1, nu), dtype=float, device='cpu')
        else:
            live = self.solver.mjw_model.actuator_forcerange
            if live.shape[0] < self.worlds:
                live = self.solver.mjw_model.actuator_forcerange = wp.array(np.repeat(live.numpy(), self.worlds, axis=0), dtype=wp.vec2,
                                                                            device=self.device)
            self._range, self._force = live, self.solver.mjw_data.actuator_force
        self._index = self._motors.numpy()['actuator'].copy()
        now = self.solver.mj_model.actuator_forcerange[self._index] if self.cpu else self._range.numpy()[:self.worlds, self._index]
        now = np.broadcast_to(np.asarray(now, np.float32), (self.worlds, self.count, 2)).copy()
        self._given.assign(now)
        self._written.assign(now)
        self._built = now
        from ars.world.physics.core.execution.model_writes import declare_rows
        self.writes = {'actuator_force_range': declare_rows(self.execution, 'actuator_force_range', self._index)}

    # -- Effect hooks
    def start(self, states):
        self.reset_worlds()

    def before_substep(self, state, dt):
        if self.cpu:
            self._range.numpy()[0] = self.solver.mj_model.actuator_forcerange
        s = self.state
        wp.launch(_limit, dim=(self.worlds, self.count), device=self.device,
                  inputs=[self._motors, s['chip'], s['enabled'], self._given, self._written, s['allowed'], s['torque_limit'], self._range])
        if self.cpu:
            self.solver.mj_model.actuator_forcerange[self._index] = self._written.numpy()[0]

    def after_substep(self, state, dt):
        if self.cpu:
            self._force.numpy()[0] = self.solver.mj_data.actuator_force
        s = self.state
        wp.launch(_advance, dim=(self.worlds, self.bodies), device=self.device,
                  inputs=[self._motors, self._bodies, self._near, float(dt), self._force, self._written, s['current'], s['chip'],
                          s['winding'], s['cut'], s['enabled'], s['warned'], s['tripped'], s['code'], s['last_code'], s['faults'],
                          s['joint_rise'], s['winding_rise'], s['body_rise']])

    def checkpoint(self, execution, providers):
        return MotorsCheckpoint(self)

    def reset_worlds(self, mask=None):
        """The masked worlds (all when None) back to the start temperatures, no fault, every motor enabled."""
        if mask is not None and isinstance(mask, wp.array):
            mask = wp.to_torch(mask)
        for name, array in self.state.items():
            if mask is None:
                wp.copy(array, self._start[name])
            else:
                live, start = wp.to_torch(array), wp.to_torch(self._start[name])
                rows = mask[:self.worlds].bool().view(-1, 1).to(live.device)
                live.copy_(start.where(rows, live))

    def as_built(self):
        """Whether the ranges given by others are still those of the built scene (what a checkpoint can continue)."""
        live = self.solver.mj_model.actuator_forcerange[None] if self.cpu else self._range.numpy()
        return (np.array_equal(self._given.numpy(), self._built)
                and np.array_equal(np.asarray(live, np.float32)[:self.worlds, self._index], self._written.numpy()))

    def carry_from(self, other):
        """Continue the heat, faults and enable states of the same motors in a rebuilt execution."""
        for name, array in self.state.items():
            wp.copy(array, other.state[name])
        self.requests = other.requests

    # -- what ControlStack hands on
    def given_range(self, actuator):
        """The force range of a MuJoCo actuator without the motor's own limit, or None when it is not simulated."""
        found = np.flatnonzero(self._index == actuator)
        if not len(found):
            return None
        live = (self.solver.mj_model.actuator_forcerange if self.cpu else self._range.numpy()[0])[actuator].astype(np.float32)
        mine = np.array_equal(live, self._written.numpy()[0, found[0]])  # else someone wrote since the last substep
        return (self._given.numpy()[0, found[0]] if mine else live).astype(np.float64)

    def spec(self, instance):
        return self.specs.get(instance)

    def arrays(self, instance):
        """{FIELDS name: device array [worlds, joints]} of one robot (views; no host copy)."""
        s, columns = self.state, self.slices[instance]
        rows = dict(current_a='current', chip_temperature_c='chip', current_limit_active='cut', enabled='enabled', error_code='code',
                    winding_temperature_c='winding', current_limit_a='allowed', torque_limit='torque_limit',
                    last_error_code='last_code', fault_count='faults')
        return {field: s[name][:, columns] for field, name in rows.items()}

    def read(self, instance, world_id=0):
        """{FIELDS name: list} of one world, plain Python values."""
        return {name: [FIELDS[name][0](v) for v in array.numpy()[world_id]] for name, array in self.arrays(instance).items()}

    def enable(self, instance, joints=None, world_id=0):
        """The device's enable request; {joint: reason}, '' = enabled now."""
        spec, columns = self.specs[instance], self.slices[instance]
        joints = list(spec.joints) if joints is None else list(joints)
        if unknown := [j for j in joints if j not in spec.joints]:
            raise ValueError(f'enable_motors: robot {instance!r} has no motors {unknown} (motors: {list(spec.joints)})')
        tripped, enabled, result = self.state['tripped'].numpy()[world_id], self.state['enabled'].numpy(), {}
        for joint in joints:
            j = columns.start + spec.joints.index(joint)
            result[joint] = ENABLE_FAULT_ACTIVE if tripped[j] else ENABLE_OK
            if not tripped[j]:
                enabled[world_id, j] = 1
        self.state['enabled'].assign(enabled)
        return result
