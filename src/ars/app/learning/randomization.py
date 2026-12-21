# SPDX-License-Identifier: Apache-2.0
"""Draws and applies ``task.randomization`` of an rl-task (fields: base.contracts.learning.randomization) for one RLEnv."""
import re

import torch


class Randomization:
    """Draws and applies ``task.randomization`` for one RLEnv; ``values`` keeps what each world got."""

    def __init__(self, spec, env, *, seed):
        self.spec, self.env = spec, env
        e, dev, W = env.execution, env.device, env.num_envs
        self.generator = torch.Generator(device=dev)
        self.generator.manual_seed(int(seed) + 0xd12)
        self.values = {}
        self.gravity = None
        robot, binding, prefix = spec.get('robot', {}), env.binding, env.robot + '/'
        labels = e.world_param_labels()
        params, changed = e.world_params(), {}
        bodies = [i for i, name in enumerate(labels['bodies']) if name.startswith(prefix)]
        body_name = lambda i: labels['bodies'][i].rsplit('/', 1)[-1]   # MJCF body name

        def scale(key, names, index):
            """(W, len(names)) factors of robot.<key>: one range for all names, or ranges by name (others 1)."""
            given = robot[key]
            ranges = [given.get(n) for n in names] if isinstance(given, dict) else [given] * len(names)
            if isinstance(given, dict) and (unknown := sorted(set(given) - set(names))):
                raise ValueError(f'task.randomization.robot.{key}: unknown names {unknown} (known: {sorted(names)})')
            low = torch.tensor([1. if r is None else r[0] for r in ranges], device=dev)
            high = torch.tensor([1. if r is None else r[1] for r in ranges], device=dev)
            factors = low + (high - low) * torch.rand((W, len(names)), generator=self.generator, device=dev)
            self.values[key] = factors
            return factors, torch.tensor([index[n] for n in names], dtype=torch.long, device=dev)

        for key, field in (('joint_friction_scale', 'joint_friction'), ('joint_damping_scale', 'joint_damping'),
                           ('joint_armature_scale', 'joint_armature')):
            if key in robot:
                factors, columns = scale(key, list(binding.dofs), binding.dofs)
                changed.setdefault(field, params[field])[:, columns] *= factors
        actuators = list(binding.actuators)
        if 'kp_scale' in robot:
            factors, columns = scale('kp_scale', actuators, binding.actuators)
            changed.setdefault('actuator_gainprm', params['actuator_gainprm'])[:, columns, 0] *= factors
            changed.setdefault('actuator_biasprm', params['actuator_biasprm'])[:, columns, 1] *= factors
        if 'kd_scale' in robot:
            factors, columns = scale('kd_scale', actuators, binding.actuators)
            changed.setdefault('actuator_biasprm', params['actuator_biasprm'])[:, columns, 2] *= factors
        if 'force_limit_scale' in robot:
            factors, columns = scale('force_limit_scale', actuators, binding.actuators)
            changed.setdefault('actuator_forcerange', params['actuator_forcerange'])[:, columns] *= factors[:, :, None]
        if 'link_mass_scale' in robot:
            factors, columns = scale('link_mass_scale', [body_name(i) for i in bodies], {body_name(i): i for i in bodies})
            self._mass(changed, params, columns, factors)
        if robot.get('link_com_m'):
            columns = torch.tensor(bodies, dtype=torch.long, device=dev)
            direction = torch.nn.functional.normalize(torch.randn((W, len(bodies), 3), generator=self.generator, device=dev), dim=-1)
            radius = robot['link_com_m'] * torch.rand((W, len(bodies), 1), generator=self.generator, device=dev) ** (1 / 3)
            self.values['link_com_m'] = direction * radius
            changed.setdefault('body_com', params['body_com'])[:, columns] += direction * radius
        if 'payload' in robot:
            names = {body_name(i): i for i in bodies}
            if robot['payload']['body'] not in names:
                raise ValueError(f"task.randomization.robot.payload.body: {robot['payload']['body']!r} is not a body of the robot ({sorted(names)})")
            body, (low, high) = names[robot['payload']['body']], robot['payload']['mass_kg']
            extra = low + (high - low) * torch.rand(W, generator=self.generator, device=dev)
            self.values['payload_kg'] = extra
            mass = changed.setdefault('body_mass', params['body_mass'])
            compensated = changed.setdefault('body_gravcomp', params['body_gravcomp'])
            compensated[:, body] *= mass[:, body] / (mass[:, body] + extra)
            mass[:, body] += extra
        objects = spec.get('objects', {})
        if 'mass_scale' in objects:
            free = [b for b in env.free_bodies if not labels['bodies'][b].startswith(prefix)]
            low, high = objects['mass_scale']
            factors = low + (high - low) * torch.rand((W, len(free)), generator=self.generator, device=dev)
            self.values['object_mass_scale'] = factors
            self._mass(changed, params, torch.tensor(free, dtype=torch.long, device=dev), factors)
        if 'friction_scale' in objects:
            low, high = objects['friction_scale']
            factors = low + (high - low) * torch.rand((W, 1), generator=self.generator, device=dev)
            self.values['friction_scale'] = factors
            changed['shape_mu'] = params['shape_mu'] * factors
        if 'shape_friction' in objects:
            mu = changed.setdefault('shape_mu', params['shape_mu'])
            drawn = torch.empty((W, len(objects['shape_friction'])), device=dev)
            for k, group in enumerate(objects['shape_friction']):
                pattern = re.compile(group['shapes'])
                columns = [i for i, name in enumerate(labels['shapes']) if pattern.search(name)]
                if not columns:
                    raise ValueError(f"task.randomization.objects.shape_friction[{k}].shapes: {group['shapes']!r} finds no shape (labels: {labels['shapes'][:12]})")
                low, high = group['mu']
                drawn[:, k] = low + (high - low) * torch.rand(W, generator=self.generator, device=dev)
                mu[:, torch.tensor(columns, dtype=torch.long, device=dev)] = drawn[:, k:k + 1]
            self.values['shape_friction'] = drawn
        if changed:
            e.set_world_params(**changed)
        # -- gravity feedforward error: (scale - 1) * g(q) on the named joints, refreshed every policy step
        if 'gravity_comp_scale' in robot:
            names = list(robot['gravity_comp_scale'])
            if unknown := sorted(set(names) - set(binding.dofs)):
                raise ValueError(f'task.randomization.robot.gravity_comp_scale: unknown joints {unknown}')
            factors, self.gravity_dofs = scale('gravity_comp_scale', names, binding.dofs)
            self.gravity = factors - 1.
            self.joint_force = torch.zeros((W, e.layout.dofs), dtype=torch.float32, device=dev)
        # -- observation
        observation = spec.get('observation', {})
        self.lsb = observation.get('joint_position_lsb_rad')
        self.noise = observation.get('noise', {})
        self.q_offset = self.arm_offset = None
        if offset := observation.get('joint_position_offset_rad'):
            if unknown := sorted(set(offset) - set(binding.coordinates)):
                raise ValueError(f'task.randomization.observation.joint_position_offset_rad: unknown joints {unknown}')
            column = {int(c): k for k, c in enumerate(env.coords.tolist())}   # joints.q column of a coordinate
            largest = torch.zeros(len(column), device=dev)
            for name, value in offset.items():
                largest[column[binding.coordinates[name]]] = value
            self.q_offset = largest * (2 * torch.rand((W, len(column)), generator=self.generator, device=dev) - 1)
            self.values['joint_position_offset_rad'] = self.q_offset
            if getattr(env, 'ee_delta', None) is not None:   # the read TCP pose follows the read angles
                self.arm_offset = self.q_offset[:, [column[int(c)] for c in env.ee_delta.coords.tolist()]]
        if unknown := sorted(set(self.noise) - set(env.actor_fields)):
            raise ValueError(f'task.randomization.observation.noise: fields not in the actor observation: {unknown}')
        # -- action delay
        action = spec.get('action')
        self.delay = None
        if action and action['delay_control_steps'][1] > 0:
            self.delay_low, self.delay_high = action['delay_control_steps']
            if self.delay_high >= env.decimation:
                raise ValueError('task.randomization.action.delay_control_steps: below task.decimation')
            self.redraw_each_step = action['redraw'] == 'step'
            self.delay = self._delays()

    @staticmethod
    def _mass(changed, params, columns, factors):
        changed.setdefault('body_mass', params['body_mass'])[:, columns] *= factors
        changed.setdefault('body_inertia', params['body_inertia'])[:, columns] *= factors[:, :, None, None]

    def _delays(self):
        return torch.randint(self.delay_low, self.delay_high + 1, (self.env.num_envs,), generator=self.generator, device=self.env.device)

    # ------------------------------------------------------------------ env hooks
    def reset_where(self, mask):
        if self.delay is not None:
            if not self.redraw_each_step:
                self.delay.copy_(torch.where(mask, self._delays(), self.delay))

    def before_step(self):
        """Before one policy step: the gravity feedforward error as joint forces, and the action delay in physics
        substeps (None without one) for the control stack's ramp (the new waypoint starts that much later)."""
        e = self.env.execution
        if self.gravity is not None:
            self.joint_force[:, self.gravity_dofs] = self.gravity * e.gravity_compensation()[:, self.gravity_dofs]
            e.set_joint_forces(self.joint_force)
        if self.delay is None:
            return None
        if self.redraw_each_step:
            self.delay.copy_(self._delays())
        return self.delay * self.env.substeps

    def corrupt(self, obs):
        """Sensor errors on the actor observation (a clone; the critic keeps the true values)."""
        slices = self.env.actor_slices
        if self.q_offset is not None:
            if 'joints.q' in slices:
                obs[:, slices['joints.q']] += self.q_offset
            if self.arm_offset is not None and 'tcp.pose' in slices:
                pose = obs[:, slices['tcp.pose']]
                moved = (self.env.ee_delta.jacobian(self.env.execution.observe_tensors()) @ self.arm_offset[:, :, None]).squeeze(-1)
                pose[:, :3] += moved[:, :3]
                half = .5 * moved[:, 3:]   # small world-frame rotation, quaternion xyzw
                xyz, w = pose[:, 3:6].clone(), pose[:, 6:7].clone()
                pose[:, 3:6] = xyz + w * half + torch.linalg.cross(half, xyz)
                pose[:, 6:7] = w - (half * xyz).sum(1, keepdim=True)
                pose[:, 3:7] = torch.nn.functional.normalize(pose[:, 3:7], dim=1)
        if self.lsb and 'joints.q' in slices:
            part = obs[:, slices['joints.q']]
            part.copy_(torch.round(part / self.lsb) * self.lsb)
        for field, std in self.noise.items():
            if std:
                part = obs[:, slices[field]]
                part.add_(std * torch.randn(part.shape, generator=self.generator, device=obs.device))
        return obs

    def ranges(self):
        return self.spec
