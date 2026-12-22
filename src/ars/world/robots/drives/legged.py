"""Body twist control of a legged robot through its pack's locomotion policy.

The pack's part.json names the policy contract (`controllers.locomotion`, schema ars.locomotion-policy.v1): the
TorchScript policy, its joint and actuator order, default pose, action scale, policy period, the integrator, the
coarsest physics step and the fewest solver iterations it balances with, the IMU site, the observation terms in order
the twist below which the robot counts as settled and the default `ars_base_move` tolerance. Optional: per-term
observation scales (`observation_scale`, default 1) and a history of the last `observation_history` policy periods
(default 1), laid out term by term, oldest first, as IsaacLab stacks it; after a reset the first frame fills the history;
a gait clock (`gait`: `frequency_hz` and one phase offset per foot in `offsets_rad`), observed as the `gait_phase` term
[cos, sin] of each foot's phase as MuJoCo Playground's joystick tasks feed it: the first two policy periods after a reset
see the offsets, each later one advances it by 2 pi f times the policy period, wrapped to [-pi, pi) (Playground observes
the phase before advancing it); `joint_pos_names`, the joints the `joint_pos` term covers (default all, e.g. legs
without the wheels); a per-joint `action_scale` list; `observation_history_layout` `frame` (frame by frame, oldest
first, as rsl_rl's encoders stack it) instead of `term`; an `encoder` (TorchScript `policy`, its own `observation`,
`observation_scale`, `observation_history` and `observation_history_layout`, `outputs` wide) whose output the policy
observes as the `encoder` term; `holonomic` false for a robot that does not track a sideways twist (base moves turn,
then drive); `park_hold` (`lin_gain_1_s`, `yaw_gain_1_s`, `max_m_s`, `max_rad_s`) for a policy that drifts at a zero
twist: while the twist is zero the observed command becomes gain x the error to the pose where it went to zero, in the
base frame (vx, vy only on a holonomic robot, yaw rate), clipped; the yaw part is IsaacLab's heading command.
A joint driven by a velocity actuator has a default of 0: its target is `scale * action`.
Gains, armature and contact geometry are the pack's MJCF.
Every policy period a Warp kernel gathers the observation terms, the policy runs in torch and a second kernel writes
`default + scale * action` to the position actuators, all on the model's device in Warp's stream: no host copy. It
runs every control step, parked or moving: a parked legged robot balances on a zero twist. The policy state (last
action, twist command, observation history, gait phase) lives in Warp arrays that checkpoints capture
(`checkpoint_arrays`).
"""
import contextlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from ars.base.contracts.physics.seam import FAULT_CONTROL
from ars.base.contracts.robots.parts import value
from ars.world.robots.drives.limiter import BaseLimits
from ars.world.robots.drives.live import GenericBase

SCHEMA = 'ars.locomotion-policy.v1'
TERMS = ('base_linvel', 'base_gyro', 'projected_gravity', 'joint_pos', 'joint_vel', 'last_action', 'command',
         'gait_phase', 'encoder')


@wp.kernel
def _observe(body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector),
             joint_q: wp.array(dtype=float), joint_qd: wp.array(dtype=float), body: int,
             coordinates: wp.array(dtype=int), dofs: wp.array(dtype=int), home: wp.array(dtype=float),
             site: wp.mat33, offset: wp.vec3, action: wp.array(dtype=float), command: wp.array(dtype=float),
             terms: wp.array(dtype=float), pose: wp.array(dtype=float)):
    """`terms` in TERMS order and the base pose (x, y, yaw). Newton body velocities are world-frame at the centre of
    mass; the IMU reads at its site."""
    i = wp.tid()
    n = coordinates.shape[0]
    terms[9 + i] = joint_q[coordinates[i]] - home[i]
    terms[9 + n + i] = joint_qd[dofs[i]]
    terms[9 + 2 * n + i] = action[i]
    if i < 3:
        terms[9 + 3 * n + i] = command[i]
    if i == 0:
        body_rotation = wp.quat_to_matrix(wp.transform_get_rotation(body_q[body]))
        inverse = wp.transpose(body_rotation * site)
        angular = wp.spatial_bottom(body_qd[body])
        linear = inverse * (wp.spatial_top(body_qd[body]) + wp.cross(angular, body_rotation * offset))
        gyro = inverse * angular
        gravity = inverse * wp.vec3(0., 0., -1.)
        position = wp.transform_get_translation(body_q[body])
        pose[0] = position[0]
        pose[1] = position[1]
        pose[2] = wp.atan2(body_rotation[1, 0], body_rotation[0, 0])
        for k in range(3):
            terms[k] = linear[k]
            terms[3 + k] = gyro[k]
            terms[6 + k] = gravity[k]


@wp.kernel
def _actuate(action: wp.array(dtype=float), home: wp.array(dtype=float), scale: wp.array(dtype=float),
             actuators: wp.array(dtype=int), ctrl: wp.array(dtype=float)):
    i = wp.tid()
    if wp.isfinite(action[i]):  # else the motor holds its previous target; LeggedDrive.check and .flag report it
        ctrl[actuators[i]] = home[i] + scale[i] * action[i]


@wp.kernel
def _flag_nonfinite(action: wp.array(dtype=float), world: int, faults: wp.array(dtype=int)):
    if not wp.isfinite(action[wp.tid()]):
        wp.atomic_or(faults, world, FAULT_CONTROL)


class _Stack:
    """The observation one network reads: terms picked from `source`, scaled, stacked over `depth` policy periods."""

    def __init__(self, spec, start, size, wp_device):
        device = wp.device_to_torch(wp_device)
        observed = spec['observation']
        scales = spec.get('observation_scale', {})
        depth = spec.get('observation_history', 1)
        self.order = torch.tensor(np.concatenate([start[t] for t in observed]), device=device)
        self.scale = torch.tensor(np.concatenate([np.full(size[t], scales.get(t, 1.)) for t in observed]),
                                  dtype=torch.float32, device=device)
        frame = sum(size[t] for t in observed)
        offsets = np.cumsum([0] + [size[t] for t in observed])
        if spec.get('observation_history_layout', 'term') == 'term':
            layout = np.concatenate([h * frame + np.arange(offsets[k], offsets[k + 1])
                                     for k in range(len(observed)) for h in range(depth)])
        else:
            layout = np.arange(depth * frame)
        self.layout = torch.tensor(layout, device=device)
        self.history = wp.zeros(depth * frame, dtype=float, device=wp_device)
        self._history = wp.to_torch(self.history).view(depth, frame)

    def push(self, source, primed):
        """Append this period's frame (the first frame after a reset fills the history); the network input."""
        frame = source[self.order] * self.scale
        rolled = torch.cat((self._history[1:], frame[None]))
        self._history.copy_(torch.where(primed > 0, rolled, frame.expand_as(self._history)))
        return self._history.view(-1)[self.layout][None]


class LeggedDrive(GenericBase):
    """The generic base interface (drives.live.GenericBase) over a gait policy: the twist is the policy's command."""
    mode = kind = 'legged'
    hold_band = .5  # a balancing robot sways: hold inside half the tolerance (see app.runtime.control.base_motion)

    def __init__(self, binding, config, device):
        path = Path(binding.support['locomotion'])
        contract = json.loads(path.read_bytes())
        if contract['schema'] != SCHEMA:
            raise ValueError(f'{path}: unsupported locomotion contract schema')
        step = 1. / (config.control_hz * config.substeps)
        if (config.mujoco_integrator != contract['integrator'] or step > contract['max_timestep_s'] + 1e-12
                or config.solver_iterations < contract['min_solver_iterations']):
            raise ValueError(f"{binding.instance}: its locomotion policy needs mujoco_integrator='{contract['integrator']}', "
                             f"a physics step of at most {contract['max_timestep_s']:g} s and solver_iterations of at least "
                             f"{contract['min_solver_iterations']}; the scene has '{config.mujoco_integrator}', {step:g} s "
                             f"and {config.solver_iterations}")
        decimation = contract['policy_dt_s'] * config.control_hz
        if decimation < 1 or abs(decimation - round(decimation)) > 1e-9:
            raise ValueError(f"{binding.instance}: the policy period {contract['policy_dt_s']:g} s is not a whole number "
                             f"of control periods at {config.control_hz:g} Hz")
        self.decimation = round(decimation)
        self.binding = binding
        self.holonomic = contract.get('holonomic', True)
        self.reverses = not self.holonomic
        self.limits = {k: value(v) for k, v in binding.support['properties'].items()}
        self.motion_limits = BaseLimits.from_properties(self.limits)
        self.motor = list(contract['actuators'])
        joints = contract['joint_names']
        n = len(joints)
        scale = contract['action_scale']
        self.scale = wp.array(np.broadcast_to(np.float32(scale), n).copy(), dtype=float, device=device)
        self.settle = (contract['settled']['lin_m_s'], np.radians(contract['settled']['ang_deg_s']))
        self.tolerance = contract['base_move_tolerance']
        self.device = d = wp.get_device(device)
        load = lambda name: torch.jit.load(str(path.parent / name), map_location=wp.device_to_torch(d)).eval()
        self.policy = load(contract['policy'])
        self.coordinates = wp.array([binding.coordinates[j] for j in joints], dtype=int, device=d)
        self.dofs = wp.array([binding.dofs[j] for j in joints], dtype=int, device=d)
        self.actuators = wp.array([binding.actuators[a] for a in self.motor], dtype=int, device=d)
        self.default = wp.array(contract['default_joint_pos'], dtype=float, device=d)
        model = mujoco.MjModel.from_xml_path(binding.kinematic_xml)
        site = model.site(contract['imu_site'])
        frame = np.empty(9)
        mujoco.mju_quat2Mat(frame, site.quat)
        self.site = wp.mat33(*frame)
        self.offset = wp.vec3(*(site.pos - np.asarray(binding.base_com)))
        self.command = wp.zeros(3, dtype=float, device=d)
        self.action = wp.zeros(n, dtype=float, device=d)
        self.terms = wp.zeros(9 + 3 * n + 3, dtype=float, device=d)
        self.pose = wp.zeros(3, dtype=float, device=d)
        gait = contract.get('gait', {'frequency_hz': 0., 'offsets_rad': []})
        feet = len(gait['offsets_rad'])
        self._offsets = np.asarray(gait['offsets_rad'], dtype=np.float32)
        self.phase = wp.array(self._offsets, dtype=float, device=d)
        self._phase_step = 2 * np.pi * gait['frequency_hz'] * contract['policy_dt_s']
        hold = contract.get('park_hold')
        self._hold = hold and torch.tensor([hold['lin_gain_1_s'], hold['lin_gain_1_s'] * self.holonomic, hold['yaw_gain_1_s'],
                                            hold['max_m_s'], hold['max_m_s'], hold['max_rad_s']], device=wp.device_to_torch(d))
        self.hold = wp.zeros(4, dtype=float, device=d)  # [holding, parked x, y, yaw]
        encoder = contract.get('encoder')
        at = dict(zip(TERMS, np.cumsum([0, 3, 3, 3, n, n, n, 3, 2 * feet])))
        size = dict(zip(TERMS, (3, 3, 3, n, n, n, 3, 2 * feet, encoder['outputs'] if encoder else 0)))
        start = {t: np.arange(at[t], at[t] + size[t]) for t in TERMS}
        if 'joint_pos_names' in contract:
            start['joint_pos'] = at['joint_pos'] + np.array([joints.index(j) for j in contract['joint_pos_names']])
            size['joint_pos'] = len(contract['joint_pos_names'])
        self._encoder = (load(encoder['policy']), _Stack(encoder, start, size, d)) if encoder else None
        self._stack = _Stack(contract, start, size, d)
        self.history = self._stack.history
        self.primed = wp.zeros(1, dtype=float, device=d)
        self._primed = wp.to_torch(self.primed)
        self._terms, self._action, self._phase = wp.to_torch(self.terms), wp.to_torch(self.action), wp.to_torch(self.phase)
        self._pose, self._held = wp.to_torch(self.pose), wp.to_torch(self.hold)
        self._command = slice(9 + 3 * n, 9 + 3 * n + 3)
        self._stream = torch.cuda.ExternalStream(d.stream.cuda_stream, device=wp.device_to_torch(d)) if d.is_cuda else None

    @contextlib.contextmanager
    def _context(self):
        """CUDA: Warp's stream. CPU: one torch thread; the default pool is ~1000x slower on this net when cores are busy."""
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                yield
            return
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)

    def _park(self):
        """At a zero twist, observe the twist that brings the base back to the pose where the twist went to zero."""
        command = self._terms[self._command]
        still = (command == 0).all()
        self._held[1:] = torch.where(still & (self._held[0] == 0), self._pose, self._held[1:])
        self._held[0] = still.float()
        dx, dy = self._held[1] - self._pose[0], self._held[2] - self._pose[1]
        c, s = torch.cos(self._pose[2]), torch.sin(self._pose[2])
        error = torch.stack((c * dx + s * dy, c * dy - s * dx, torch.remainder(self._held[3] - self._pose[2] + np.pi, 2 * np.pi) - np.pi))
        held = torch.clamp(self._hold[:3] * error, -self._hold[3:], self._hold[3:])
        command.copy_(torch.where(still, held, command))

    def step(self, body_q, body_qd, joint_q, joint_qd, ctrl, step_count):
        """One control step: a new policy action every `decimation` steps, the held targets in between."""
        if step_count % self.decimation:
            return
        n = self.action.shape[0]
        wp.launch(_observe, n, (body_q, body_qd, joint_q, joint_qd, self.binding.base_body,
                                self.coordinates, self.dofs, self.default, self.site, self.offset, self.action,
                                self.command, self.terms, self.pose), device=self.device)
        with torch.no_grad(), self._context():
            if self._hold is not None:
                self._park()
            source = torch.cat((self._terms, torch.cos(self._phase), torch.sin(self._phase)))
            if self._encoder:
                network, stack = self._encoder
                source = torch.cat((source, network(stack.push(source, self._primed))[0]))
            observation = self._stack.push(source, self._primed)
            advanced = torch.fmod(self._phase + self._phase_step + np.pi, 2 * np.pi) - np.pi
            self._phase.copy_(torch.where(self._primed > 0, advanced, self._phase))
            self._primed.fill_(1.)
            self._action.copy_(self.policy(observation)[0])
        wp.launch(_actuate, n, (self.action, self.default, self.scale, self.actuators, ctrl), device=self.device)

    def apply(self, twist, q, qd, gyro, dt):
        """Set the policy's twist command; the policy writes the joint inputs itself, so there is nothing to write."""
        self.drive(twist)
        return {}

    def check(self):
        """Raise when the policy gave a non-finite action (the motors held their previous targets since)."""
        if not np.isfinite(self.action.numpy()).all():
            raise FloatingPointError(f'{self.binding.instance}: the gait policy gave a non-finite action (or observed a state that was already invalid); reset the scene')

    def flag(self, faults, world):
        """The same check of one world of a batch, on the device: sets the fault bit FAULT_CONTROL."""
        wp.launch(_flag_nonfinite, len(self.action), (self.action, world, faults), device=self.device)

    def restart_feedback(self):
        pass

    def reset_to_state(self):
        """Forget the policy state (last action, history, gait phase, park hold) after a debug state write."""
        self.reset()

    def stance(self):
        return dict(zip(self.coordinates.numpy().tolist(), self.default.numpy().tolist()))

    def drive(self, twist):
        """Set the body twist command (vx, vy, wz); None parks (zero twist)."""
        if twist is None:
            self.command.zero_()
        else:
            self.command.assign(np.asarray(twist, dtype=np.float32))

    def reset(self):
        self.command.zero_()
        self.action.zero_()
        self.history.zero_()
        self.primed.zero_()
        self.hold.zero_()
        self.phase.assign(self._offsets)
        if self._encoder:
            self._encoder[1].history.zero_()

    def checkpoint_arrays(self):
        """(name, array) of the policy state, the names checkpoints store them under."""
        arrays = [('policy_action', self.action), ('policy_command', self.command), ('policy_history', self.history),
                  ('policy_primed', self.primed)]
        if self.phase.shape[0]:
            arrays.append(('policy_phase', self.phase))
        if self._encoder:
            arrays.append(('policy_encoder_history', self._encoder[1].history))
        if self._hold is not None:
            arrays.append(('policy_park_hold', self.hold))
        return tuple(arrays)
