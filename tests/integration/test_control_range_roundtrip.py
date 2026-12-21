"""Control inputs on a declared range bound survive undo/redo and re-sending bit-exactly.

A declared bound (Franka ctrlrange 2.8973, effector limit 0.4) the control buffer's dtype cannot represent exactly
reads back just outside itself. Bounded IK saturates joints exactly on such bounds; range checks compare in the
dtype of the destination buffer (read from the buffer, never assumed), so the system never rejects a value it
produced itself, while values beyond the stored bound stay rejected with the declared bounds in the message.

The Franka's actuators are driven by the control stack: an actuator command is a joint_target waypoint (the ramp
moves the inputs while stepping), and a checkpoint (undo/redo) restores the interpolation with the inputs."""
from pathlib import Path
import itertools
import unittest
import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.world.physics.core.execution.execution import stored_rounding
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene
from ars.world.physics.control.stack import control_stack_of

ROOT = Path(__file__).resolve().parents[2]
HEAD = '0' * 40


class ControlRangeRoundTrip(unittest.TestCase):
    def build(self, fixture):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='control-range', candidate_commit=HEAD, repository=ROOT)
        e = compile_scene(load_project(ROOT / 'tests/fixtures' / fixture)[0], device='cpu', use_cuda_graph=False, cache=ctx.cache)
        self.addCleanup(e.close)
        return e, CommandService(e, RunContext.create(task_id='control-range-service', candidate_commit=HEAD, repository=ROOT))

    def send(self, s, name, payload):
        self.n = getattr(self, 'n', 0) + 1
        return s.execute(dict(schema='ars.command.v1', request_id='r' + str(self.n), generation=s.execution.generation,
                              name=name, payload=payload))

    def applied(self, s, name, payload):
        result = self.send(s, name, payload)
        self.assertEqual(result['status'], 'APPLIED', result)
        return result

    def history(self, s, name):
        return self.applied(s, name, dict(expected_version=self.send(s, 'history', {})['data']['version']))

    def test_actuator_on_bound_undo_redo_and_resend(self):
        e, s = self.build('franka-panda.json')
        b = e.model_bindings[0]
        stored = stored_rounding(e.control.mujoco.ctrl)
        name = next((n for n, r in b.ranges.items() if r is not None and stored(r[1]) > r[1]), None)
        if name is None:
            self.skipTest('the ctrl buffer dtype stores every upper bound at or inside itself')
        low, high = b.ranges[name]
        stack = control_stack_of(e)
        self.assertIn(name, stack.owned(b.instance))
        stack.set_speed_fraction(b.instance, 1.)
        joints = stack.joints(b.instance)
        k = joints.names.index(name)
        ctrl = lambda: e.control.mujoco.ctrl.numpy().copy()
        target = lambda: joints.target_numpy().copy()
        self.applied(s, 'actuators', dict(instance=b.instance, values={name: high}))
        self.assertEqual(float(target()[k]), stored(high))
        self.assertGreater(float(target()[k]), high)  # the stored waypoint sits just outside the declared bound
        for _ in range(400):  # the ramp ends on the bound (the setpoint is clamped to the stored range)
            if float(ctrl()[b.actuators[name]]) == stored(high):
                break
            self.applied(s, 'step', dict(count=10))
        saved, waypoints, inputs = ctrl(), target(), e.snapshot()['model_robots'][0]['inputs']
        self.assertEqual(inputs[name], stored(high))
        self.assertGreater(inputs[name], high)  # the read-back sits just outside the declared bound
        self.applied(s, 'actuators', dict(instance=b.instance, values={name: 0.}))
        self.assertEqual(float(target()[k]), 0.)
        self.history(s, 'undo')
        np.testing.assert_array_equal(ctrl(), saved)
        np.testing.assert_array_equal(target(), waypoints)
        self.history(s, 'redo')
        self.assertEqual(float(target()[k]), 0.)
        # The inspector re-sends snapshot inputs as they are: waypoints where the inputs are.
        self.applied(s, 'actuators', dict(instance=b.instance, values=inputs))
        np.testing.assert_array_equal(target(), waypoints)
        self.applied(s, 'actuators', dict(instance=b.instance, values={name: low}))
        for value in (high + 1e-4, low - 1e-4, 1e39, -1e39):
            result = self.send(s, 'actuators', dict(instance=b.instance, values={name: value}))
            self.assertEqual(result['status'], 'REJECTED', result)
            self.assertIn(f'actuator input outside declared range: {name}={stored.text(value)} '
                          f'not in [{stored.text(low)}, {stored.text(high)}]', result['error'])

    def test_tcp_saturated_by_ik_undoes_exactly(self):
        from ars.world.robots.tcp import descriptors, pose
        e, s = self.build('franka-panda.json')
        b = e.model_bindings[0]
        joints = control_stack_of(e).joints(b.instance)
        target = lambda: dict(zip(joints.names, joints.target_numpy().tolist()))
        start = pose(e, descriptors(e)[0])
        outside = {}
        # Unreachable goals: bounded IK clips joints onto their ctrlrange bounds; the waypoints keep the stored bound.
        for dx, dy, dz in itertools.product((-1.2, 0, 1.2), (-1.2, 0, 1.2), (-.8, 0, 1.2)):
            self.applied(s, 'tcp_target', dict(instance=b.instance, position=[start[0]+dx, start[1]+dy, start[2]+dz], quaternion=start[3:]))
            outside = {k: v for k, v in target().items() if b.ranges[k] is not None and not b.ranges[k][0] <= v <= b.ranges[k][1]}
            if outside: break
        self.assertTrue(outside, 'no goal saturated a joint on a bound the ctrl dtype stores outward')
        saved, waypoints, goal = e.control.mujoco.ctrl.numpy().copy(), joints.target_numpy().copy(), s._tcp_goals[b.instance]['pose']
        self.applied(s, 'tcp_target', dict(instance=b.instance, position=start[:3], quaternion=start[3:]))
        self.history(s, 'undo')
        np.testing.assert_array_equal(e.control.mujoco.ctrl.numpy(), saved)
        np.testing.assert_array_equal(joints.target_numpy(), waypoints)
        self.assertEqual(s._tcp_goals[b.instance]['pose'], goal)

    def test_effector_target_on_limit_undo_and_resend(self):
        e, s = self.build('joints.json')
        b = e.bindings[0]
        high = b.upper[0]
        stored = stored_rounding(e.control.joint_target_q)
        if not stored(high) > high:
            self.skipTest('the joint target buffer dtype stores the limit at or inside itself')
        targets = lambda: e.control.joint_target_q.numpy().copy()
        self.applied(s, 'targets', dict(effector_id=b.effector_id, values=[high]))
        saved = targets()
        read = next(r for r in e.snapshot()['effectors'] if r['id'] == b.effector_id)['targets']
        self.assertGreater(read[0], high)
        self.applied(s, 'targets', dict(effector_id=b.effector_id, values=[0.]))
        self.history(s, 'undo')
        np.testing.assert_array_equal(targets(), saved)
        self.applied(s, 'targets', dict(effector_id=b.effector_id, values=read))
        np.testing.assert_array_equal(targets(), saved)
        result = self.send(s, 'targets', dict(effector_id=b.effector_id, values=[high + 1e-4]))
        self.assertEqual(result['status'], 'REJECTED', result)
        self.assertIn(f'joint target exceeds declared limits: target 0={stored.text(high + 1e-4)} '
                      f'not in [{stored.text(b.lower[0])}, {stored.text(high)}]', result['error'])


if __name__ == '__main__':
    unittest.main()
