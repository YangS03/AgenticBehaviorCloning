"""Body twist control using a pack's base actuator channel and compiled wheel geometry.

Upward every drive (this one and drives.legged.LeggedDrive) offers the same interface, so callers never read a drive
kind or base mode: `kinematics` ('unicycle' (v, w) or 'holonomic' (vx, vy, w)), one `motion_limits` block
(drives.limiter.BaseLimits), `route` / `reverses` / `aligns_modules` / `settle` / `tolerance` / `hold_band` for pose
tracking, `apply(twist, q, qd, gyro, dt)` (the actuator inputs to write; empty when the drive writes its own), `odometry`,
`chassis_body`, `stance`, `restart_feedback` and `reset_to_state`. Below it, `controls` maps the twist per drive kind to
wheel, steering or planar-force inputs."""
import math

import mujoco
import numpy as np

from ars.base.contracts.robots.parts import value
from ars.world.robots.drives import ackermann, differential, dynamic_planar, mecanum, routes, skid, swerve
from ars.world.robots.drives.limiter import BaseLimits
from ars.world.robots.drives.routes import rotation


def base_drives(bindings, config, device):
    """{(world, instance): drive} of every mobile base (wheels or planar joints) and every legged robot whose pack
    names a locomotion policy."""
    drives = {(b.world_id, b.instance): Drive(b) for b in bindings
              if (b.support.get('class') or '').startswith('support.mobile_base')
              and b.semantics['base']['kind'] in ('physics', 'dynamic_planar')}
    legged = [b for b in bindings if 'locomotion' in b.support and b.semantics['base']['kind'] == 'physics']
    if legged:
        from ars.world.robots.drives.legged import LeggedDrive  # torch loads only for legged scenes
        drives.update({(b.world_id, b.instance): LeggedDrive(b, config, device) for b in legged})
    return drives


def chassis_body(mj):
    """The chassis body of a robot's own MuJoCo model: the free root, else the child of the virtual yaw link."""
    free = np.flatnonzero(mj.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if free.size:
        return int(mj.jnt_bodyid[free[0]])
    return int(np.flatnonzero(mj.body_parentid == mj.body('ars_base_yaw_link').id)[0])


class GenericBase:
    """The interface shared by every drive; subclasses set `holonomic`, `motion_limits` and the tracking constants."""
    settle = (.001, np.deg2rad(.1))  # (m/s, rad/s) below which the base counts as at rest
    tolerance = dict(pos_m=.01, yaw_deg=1.)  # default base move arrival tolerance
    hold_band = 1.  # fraction of the tolerance inside which a base move holds still
    reverses = False  # a unicycle that backs up to a point behind it instead of turning round
    aligns_modules = False  # steering modules translate the chassis while they swivel: align before correcting
    substep_limit_s = math.inf  # coarsest physics substep the drive model was verified at

    @property
    def kinematics(self):
        return 'holonomic' if self.holonomic else 'unicycle'

    def route(self, start, goals):
        return routes.route(start, goals, holonomic=self.holonomic, reverses=self.reverses,
                            min_turning_radius_m=self.motion_limits.min_turning_radius_m)

    def response_s(self, dt):
        """Time constant of the pose tracker at this control period."""
        return max(dt, 1.) if self.aligns_modules else 3*dt

    def stance(self):
        """Joint values {coordinate: q} the collision sweep holds the robot at, or None for its current joints."""
        return None

    def chassis_body(self, model):
        return chassis_body(model)


class Drive(GenericBase):
    def __init__(self, binding, *, model=None):
        self.binding = binding
        base = binding.semantics['base']
        self.mode = base['kind']
        self.limits = {k:value(v) for k,v in {**binding.support['properties'],
                                               **base.get('actuator_limits', {})}.items()}
        name = self.limits['drive']
        self.kind = {'differential':'diff','skid_steer':'skid','skid-steer':'skid'}.get(name, name)
        self.holonomic = self.kind in ('swerve', 'omni', 'mecanum')
        self.motion_limits = BaseLimits.from_properties(
            self.limits, min_turning_radius_m=self.limits['min_turning_radius_m'] if self.kind == 'ackermann' else 0.)
        m = model if model is not None else mujoco.MjModel.from_xml_path(binding.kinematic_xml)
        # The coarsest step the robot was verified at (`support_timestep`), not its MJCF option.
        self.physics_dt = float(binding.support['timestep_s'])
        if self.mode == 'physics':
            self.substep_limit_s = self.physics_dt
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key(binding.semantics['home']).id)
        mujoco.mj_forward(m, d)
        self.correction = 0.
        if self.mode == 'dynamic_planar':
            self.motor = ['ars_base_x', 'ars_base_y', 'ars_base_yaw']
            dofs = [m.joint(name).dofadr[0] for name in self.motor]
            matrix = np.empty((m.nv, m.nv))
            mujoco.mj_fullM(m, d, matrix)
            inv = np.linalg.inv(matrix)
            self.mass, self.inertia = float(matrix[dofs[0], dofs[0]]), float(matrix[dofs[2], dofs[2]])
            self.eff_mass = float(1.0 / max(inv[dofs[0], dofs[0]], inv[dofs[1], dofs[1]]))
            self.eff_inertia = float(1.0 / inv[dofs[2], dofs[2]])
            return
        actuators = [m.actuator(n).id for n in binding.semantics['channels']['base']['actuators']]
        drives = [a for a in actuators if m.actuator_biasprm[a, 1] == 0]
        steering = [a for a in actuators if m.actuator_biasprm[a, 1] != 0]
        self.motor = [m.actuator(a).name for a in drives]
        self.steer = [m.actuator(a).name for a in steering]
        self.spin = [m.joint(m.actuator_trnid[a, 0]).name for a in drives]
        self.steer_joint = [m.joint(m.actuator_trnid[a, 0]).name for a in steering]
        joints = [m.joint(name).id for name in self.spin]
        self.centres = np.array([d.xanchor[j, :2] for j in joints])
        self.radii = np.broadcast_to(self.limits.get('rolling_radius_m', self.limits['wheel_radius_m']), (len(joints),))
        axles = d.xaxis[joints]
        if not np.allclose(axles[:, [0, 2]], 0., atol=1e-6):
            raise ValueError('drive wheel axles must align with chassis y at home')
        steering_axes = [d.xaxis[m.joint(n).id] for n in self.steer_joint]
        if steering_axes and not np.allclose(steering_axes, [0., 0., 1.], atol=1e-6):
            raise ValueError('steering axes must align with positive chassis z')
        self.sign = np.sign(axles[:, 1])
        self.gear = m.actuator_gear[drives,0].copy()
        self.torque = m.actuator_biasprm[drives,2] == 0
        self.inertia = m.body_subtreemass[1]*self.radii**2 / len(joints)
        if self.torque.any():
            # A tyre can unload during an impact. Bound the sampled brake gain by
            # the free wheel inertia so one update cannot reverse its spin.
            matrix = np.empty((m.nv, m.nv))
            mujoco.mj_fullM(m, d, matrix)
            dofs = m.jnt_dofadr[joints]
            self.brake_inertia = 1. / np.diag(np.linalg.inv(matrix))[dofs]
        self.gain = m.actuator_gainprm[drives,0].copy()
        self.force_range = m.actuator_forcerange[drives].copy()
        self.force_limited = m.actuator_forcelimited[drives].astype(bool)
        self.low = np.where(m.actuator_ctrllimited[drives],m.actuator_ctrlrange[drives,0],-np.inf)
        self.high = np.where(m.actuator_ctrllimited[drives],m.actuator_ctrlrange[drives,1],np.inf)
        self.steer_centres = np.array([d.xanchor[m.joint(n).id, :2] for n in self.steer_joint])
        if self.steer_joint:
            pivots = {int(m.jnt_bodyid[m.joint(name).id]): i for i, name in enumerate(self.steer_joint)}
            modules = []
            for joint in joints:
                body = int(m.jnt_bodyid[joint])
                while body and body not in pivots:
                    body = int(m.body_parentid[body])
                modules.append(pivots.get(body, -1))
            self.wheel_module = np.asarray(modules)
            if self.kind == 'ackermann':
                self.rear = self.wheel_module < 0
                if not self.rear.any():
                    raise ValueError('Ackermann odometry requires driven wheels on the unsteered axle')
            if self.kind == 'swerve':
                if np.any(self.wheel_module < 0):
                    raise ValueError('swerve wheel has no steering ancestor')
                self.lateral_offset = self.centres[:, 1] - self.steer_centres[self.wheel_module, 1]
                self.aligns_modules = not np.allclose(self.lateral_offset, 0.)
        self.rollers = []
        if self.kind in ('omni', 'mecanum'):
            for j in joints:
                child, = [int(k) for k,b in enumerate(m.jnt_bodyid) if m.body_parentid[b] == m.jnt_bodyid[j]
                          and m.jnt_type[k] == mujoco.mjtJoint.mjJNT_HINGE]
                self.rollers.append(m.joint(child).name)
            axes = np.array([d.xaxis[m.joint(name).id] for name in self.rollers])
            if not np.allclose(axes[:, 2], 0., atol=1e-6):
                raise ValueError('equivalent roller axes must be horizontal at home')
            self.matrix = mecanum.jacobian(self.centres, np.zeros(len(joints)),
                                           np.arctan2(axes[:,1], axes[:,0]), self.radii)

    def apply(self, twist, q, qd, gyro, dt):
        """Actuator inputs {name: value} that track the body twist (None parks); the caller writes them."""
        return self.controls(twist, q, qd, gyro, dt)

    def restart_feedback(self):
        """Clear feedback state at the start of a new command (skid/tracked yaw correction)."""
        self.correction = 0.

    def reset_to_state(self):
        """Forget every internal controller state after a debug state write (no physics), so nothing fights back."""
        self.correction = 0.

    def _angles(self, q):
        return np.array([q[self.binding.coordinates[name]] for name in self.steer_joint])

    def controls(self, twist, q, qd, gyro, dt):
        """A missing twist parks the chassis and holds the steering targets."""
        parked = twist is None
        if parked:
            twist = (0., 0., 0.)
        if self.mode == 'dynamic_planar':
            velocity = np.array([qd[self.binding.dofs[n]] for n in self.motor])
            yaw = q[self.binding.coordinates[self.motor[2]]]
            forces = dynamic_planar.effort(twist, velocity, yaw, dt, self.mass, self.inertia, self.limits,
                                           holonomic=self.holonomic, eff_mass=self.eff_mass,
                                           eff_inertia_z=self.eff_inertia)
            return dict(zip(self.motor, forces.tolist()))
        steer_controls = {}
        if parked and not self.torque.any():
            return dict.fromkeys(self.motor, 0.)
        if parked:
            rates = np.zeros_like(self.radii)
        elif self.kind == 'diff':
            rates = differential.commands(twist, self.centres[:,1], self.radii)
        elif self.kind in ('skid', 'skid_steer', 'tracked'):
            rates, correction = skid.feedback_commands(twist, gyro, self.correction, dt,
                self.limits.get('velocity_time_constant_s', dt), self.centres[:,1], self.radii,
                self.limits['max_speed_m_s'], self.centres[:,0])
        elif self.kind in ('omni', 'mecanum'):
            rates = mecanum.commands(twist, self.matrix)
        else:
            angles = self._angles(q)
            if self.kind == 'ackermann':
                bounds = self.limits['min_turning_radius_m']
                steer, _ = ackermann.commands(twist, self.steer_centres, np.ones(len(angles)), bounds)
                _, rates = ackermann.commands(twist, self.centres, self.radii, bounds)
            elif self.kind == 'swerve':
                steer, speeds = swerve.commands(twist, self.steer_centres, 1., angles)
                speeds = swerve.rolling_rates(speeds, steer, angles)
                module = self.wheel_module
                steer_rate = np.array([qd[self.binding.dofs[n]] for n in self.steer_joint])
                rates = (speeds[module] - (twist[2] + steer_rate[module]) * self.lateral_offset) / self.radii
            else:
                raise ValueError(f'unsupported wheel drive {self.kind}')
            steer_controls = dict(zip(self.steer, steer.tolist()))
        target = rates * self.sign
        measured = np.array([qd[self.binding.dofs[n]] for n in self.spin])
        inertia = self.brake_inertia if self.torque.any() and (parked or not np.any(twist)) else self.inertia
        command = np.where(self.torque, inertia*(target-measured)/(dt*self.gear*self.gain), target*self.gear)
        if not parked and self.kind in ('skid', 'skid_steer', 'tracked'):
            effort = np.where(self.torque, command*self.gain, self.gain*(command-self.gear*measured))
            increment = -(correction-self.correction)*self.centres[:,1]*self.sign*self.gear
            blocked = ((command > self.high) | (self.force_limited & (effort > self.force_range[:,1]))) & (increment > 0)
            blocked |= ((command < self.low) | (self.force_limited & (effort < self.force_range[:,0]))) & (increment < 0)
            if not np.any(blocked):
                self.correction = correction
        return {**steer_controls, **dict(zip(self.motor, np.clip(command,self.low,self.high).tolist()))}

    def odometry(self, q, qd, gyro):
        """Body twist (vx, vy, wz) from the encoders: wheel and steering rates, the virtual planar joints of a
        dynamic_planar base; `gyro` is the chassis yaw rate (IMU)."""
        if self.mode == 'dynamic_planar':
            velocity = np.array([qd[self.binding.dofs[n]] for n in self.motor])
            yaw = q[self.binding.coordinates[self.motor[2]]]
            return np.r_[rotation(-yaw) @ velocity[:2], velocity[2]]
        rates = np.array([qd[self.binding.dofs[n]] for n in self.spin]) * self.sign
        if self.kind in ('diff', 'differential'):
            return differential.odometry(rates, self.centres[:,1], self.radii)
        if self.kind in ('skid', 'skid_steer', 'tracked'):
            return skid.odometry(rates, self.centres[:,1], self.radii, gyro_yaw=gyro)
        if self.kind in ('omni', 'mecanum'):
            return mecanum.odometry(rates, self.matrix)
        if self.kind == 'ackermann':
            return np.array([np.mean((rates*self.radii)[self.rear]), 0., gyro])
        module = self.wheel_module
        angles = self._angles(q)[module]
        steer_rate = np.array([qd[self.binding.dofs[n]] for n in self.steer_joint])[module]
        normal = np.column_stack((-np.sin(angles), np.cos(angles)))
        centres = self.steer_centres[module] + self.lateral_offset[:, None] * normal
        speeds = rates * self.radii + steer_rate * self.lateral_offset
        return swerve.odometry(speeds, angles, centres, 1.)
