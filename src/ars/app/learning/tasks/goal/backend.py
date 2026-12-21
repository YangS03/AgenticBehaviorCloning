# SPDX-License-Identifier: Apache-2.0
"""FleetBackend: the default Backend (base.contracts.learning.backend) of RLEnv. FleetEnv worlds of a task's compiled
scene; the goal is Task.goal through GoalProgram."""
import torch

from ars.app.learning.tasks.goal.rewards import GoalProgram
from ars.base.contracts.learning.backend import Actuation
from ars.base.contracts.learning.reset_set import StateLayout
from ars.world.physics.probes.inspection import free_bodies, joint_rows, joint_velocity_limits, state_names


class FleetBackend:
    columns = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'ctrl')

    def __init__(self, task, *, worlds, device, cache, use_cuda_graph=True):
        from ars.app.evaluation.fleet import FleetEnv
        self.worlds, self.device = int(worlds), torch.device(device)
        self.fleet = FleetEnv(task, num_worlds=self.worlds, device=device, cache=cache, use_cuda_graph=use_cuda_graph)
        from ars.app.learning.speed import learning_speed
        e = self.execution = learning_speed(self.fleet.execution)
        self.control_hz = float(e.config.control_hz)
        snapshot = e.snapshots()[0]
        if any(leaf.kind in ('object_joint', 'object_joint_velocity') for _, _, _, _, leaf in task.goal.references()):
            by_object = {o.name: [] for o in e.config.objects}
            for row in joint_rows(e)[e.layout.span(0, 'joints')]:
                owner = row['label'].split('/', 1)[0]
                if owner in by_object:
                    by_object[owner].append(row)
            snapshot['articulations'] = dict(entities=[dict(joints=rows) for rows in by_object.values()])
        self.program = GoalProgram(task.goal, snapshot, self.worlds, self.device)

    def actuation(self, robot, tcp, speed_fraction):
        from ars.world.physics.control.stack import ControlStack
        from ars.world.robots.tcp import descriptors
        e = self.execution
        frames = [d for d in descriptors(e, worlds=True) if d['instance'] == robot and d['world_id'] == 0]
        frame = next((d for d in frames if d['tcp'] == tcp), frames[0] if frames and tcp == 'default' else None)
        binding = next((b for b in e.model_bindings if b.instance == robot and b.world_id == 0), None)
        if frame is None or binding is None:
            raise ValueError(f'action.robot {robot!r}: no fixed-base imported robot with a TCP frame of that name')
        stack = ControlStack.of(e)
        if speed_fraction is not None:
            stack.set_speed_fraction(robot, speed_fraction)
        names = e.snapshots()[0]['body_names']
        return Actuation(
            setpoints=stack.joints(robot), arm=tuple(frame['actuators']), joints=tuple(frame['joints']),
            gripper=tuple(frame['channels'].get('gripper', {}).get('actuators', [])), actuators=binding.actuators,
            ranges=binding.ranges, coordinates=binding.coordinates, dofs=binding.dofs, tcp_body=int(frame['body_index']),
            tcp_local=tuple(frame['local_pose']), substeps=int(e.config.substeps), free_bodies=free_bodies(e),
            robot_bodies=frozenset(i for i, name in enumerate(names) if name.startswith(robot + '/')),
            velocity_limits=tuple(joint_velocity_limits(e)), binding=binding, tcp=frame)

    def layout(self):
        L = self.execution.layout
        return StateLayout(L.bodies, L.coords, L.dofs, self.execution.actuators, names=state_names(self.execution))

    def step(self, control_steps):
        self.execution.step(control_steps)

    def write_rows(self, rows, *, worlds=None, mask=None):
        if mask is None:
            self.execution.reset(worlds.tolist(), initial=rows)
        else:
            self.execution.reset_where(mask, initial=rows)

    def view(self):
        return self.execution.observe_tensors()

    def health(self):
        return self.execution.health_tensors()

    def goal(self, view, time_s):
        return self.program(view['body_q'], view['joint_q'], time_s, view['joint_qd'])

    def potential(self, view):
        return self.program.interval_error(view['body_q'], view['joint_q'], view['joint_qd'])

    def reset_goal(self, worlds):
        self.program.reset(worlds)

    def capacity(self):
        return self.execution.mujoco_capacity() if hasattr(self.execution, 'mujoco_capacity') else None

    def close(self):
        self.fleet.close()
