"""Generic joint position state write on an imported robot: limits, zero velocity, history boundary and checkpoints."""
from pathlib import Path
import unittest
import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene
from ars.world.robots.tcp import descriptors
from ars.world.physics.control.stack import control_stack_of

ROOT = Path(__file__).resolve().parents[2]
HEAD = '0' * 40
HOLD_M = 1e-4  # a joint_positions hold: the re-aimed finger servo sits at its equilibrium (measured drift < 1e-6 m over 200 steps)


class JointPositions(unittest.TestCase):
    def build(self, *, checkpoints=False):
        wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='joint-positions', candidate_commit=HEAD, repository=ROOT)
        e = compile_scene(load_project(ROOT / 'tests/fixtures/franka-panda.json')[0], device='cpu', use_cuda_graph=False,
                          cache=ctx.cache, checkpoints=checkpoints)
        self.addCleanup(e.close)
        return e, CommandService(e, RunContext.create(task_id='joint-positions-service', candidate_commit=HEAD, repository=ROOT))

    def send(self, s, name, payload, schema='ars.command.v1'):
        self.n = getattr(self, 'n', 0) + 1
        return s.execute(dict(schema=schema, request_id='r' + str(self.n), generation=s.execution.generation, name=name, payload=payload))

    def fingers(self, e):
        d = descriptors(e)[0]
        return d, {f['joint']: f for f in d['gripper']['fingers']}

    def test_descriptor_names_finger_joints_and_write_sets_state(self):
        e, s = self.build()
        d, by_joint = self.fingers(e)
        coordinates = e.snapshot()['model_robots'][0]['coordinates']
        self.assertEqual(sorted(by_joint), ['finger_joint1', 'finger_joint2'])
        self.assertTrue(set(by_joint) <= set(coordinates))
        e.step(50)
        controls = e.control.mujoco.ctrl.numpy().copy()
        with e.read_state() as state: body_before = state.body_q.numpy().copy()
        result = self.send(s, 'joint_positions', dict(instance=d['instance'], values={'finger_joint1': .01, 'finger_joint2': .01}))
        self.assertEqual(result['status'], 'APPLIED', result)
        with e.read_state() as state:
            q, qd, body_q = state.joint_q.numpy(), state.joint_qd.numpy(), state.body_q.numpy().copy()
        for name in by_joint:
            self.assertAlmostEqual(float(q[coordinates[name]]), .01, places=6)
            self.assertEqual(float(qd[coordinates[name]]), 0.)
        # The control stack restarts from the written state (DESIGN 2.6, D10): each actuator of the instance now holds its
        # joints where they are. The finger servo is re-aimed at the new opening; the arm, already holding its pose,
        # keeps its inputs; nothing is left to ramp (waypoint = setpoint = ctrl).
        setpoints = control_stack_of(e).joints(d['instance'])
        after = e.control.mujoco.ctrl.numpy()
        binding = e.model_bindings[0]
        index = [binding.actuators[name] for name in setpoints.names]
        np.testing.assert_array_equal(setpoints.target_numpy(), after[index])
        np.testing.assert_array_equal(setpoints.setpoint_numpy(), after[index])
        fingers = {f['actuator'] for f in by_joint.values()}
        for f in by_joint.values():
            self.assertAlmostEqual(float(after[binding.actuators[f['actuator']]]), (.01 - f['q_at_zero']) / f['dq_dctrl'], places=3)
        arm = [binding.actuators[name] for name in setpoints.names if name not in fingers]
        np.testing.assert_allclose(after[arm], controls[arm], atol=1e-6)
        # Forward kinematics moved each finger body by its joint change (open 0.04 -> 0.01 m) at once.
        for f in by_joint.values():
            moved = float(np.linalg.norm(body_q[f['body_index']][:3] - body_before[f['body_index']][:3]))
            self.assertAlmostEqual(moved, .03, delta=2e-3)
        e.step(200)  # no pull-back: the re-aimed servo holds the written opening
        with e.read_state() as state:
            q = state.joint_q.numpy()
        for name in by_joint:
            self.assertAlmostEqual(float(q[coordinates[name]]), .01, delta=HOLD_M)

    def test_rejections_leave_state_unchanged(self):
        e, s = self.build()
        d, _ = self.fingers(e)
        with e.read_state() as state: before = state.joint_q.numpy().copy()
        for values in ({'finger_joint1': .5}, {'no_such_joint': 0.}, {'finger_joint1': .01, 'finger_joint2': -1.}):
            result = self.send(s, 'joint_positions', dict(instance=d['instance'], values=values))
            self.assertEqual(result['status'], 'REJECTED', result)
        self.assertEqual(self.send(s, 'joint_positions', dict(instance='nobody', values={'finger_joint1': 0.}))['status'], 'REJECTED')
        with e.read_state() as state: np.testing.assert_array_equal(before, state.joint_q.numpy())

    def test_checkpoints_require_a_transaction_and_restore_undoes_it(self):
        e, s = self.build(checkpoints=True)
        d, _ = self.fingers(e)
        e.step(5)
        before = e.capture_checkpoint()
        with self.assertRaisesRegex(ValueError, 'ready'):
            e.robots.set_joint_positions(d['instance'], {'finger_joint1': .01})
        bare = self.send(s, 'joint_positions', dict(instance=d['instance'], values={'finger_joint1': .01}), 'ars.command.v2')
        self.assertEqual(bare['status'], 'REJECTED')
        self.assertEqual(e.capture_checkpoint(), before)
        action = dict(name='joint_positions', payload=dict(instance=d['instance'], values={'finger_joint1': .01, 'finger_joint2': .01}))
        ready = self.send(s, 'interaction_begin', dict(transaction_id='jp', action=action), 'ars.command.v2')
        self.assertEqual(ready['status'], 'APPLIED', ready)
        for name, payload in (('interaction_update', dict(transaction_id='jp', sequence=0, action=action)),
                              ('interaction_end', dict(transaction_id='jp'))):
            self.assertEqual(self.send(s, name, payload, 'ars.command.v2')['status'], 'APPLIED')
        with e.read_state() as state:
            self.assertAlmostEqual(float(state.joint_q.numpy()[7]), .01, places=6)
        restored = self.send(s, 'checkpoint_restore', dict(path=ready['data']['path']), 'ars.command.v2')
        self.assertEqual(restored['status'], 'APPLIED', restored)
        self.assertEqual(e.capture_checkpoint(), before)


if __name__ == '__main__':
    unittest.main()
