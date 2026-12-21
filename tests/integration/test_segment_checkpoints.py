"""Boundary (segment-trial) checkpoints: v1 trial commands incl. guarded robot_motion run unchanged; a save at a
paused command boundary restores into a fresh instance and continues identically (deterministic CPU MuJoCo), as a
segment trial resumed at a mark does instead of replaying the prefix from reset."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.base.records.checkpoint.store import read_checkpoint
from ars.base.project.loading import load_project
from ars.app.runtime.session.commands import CommandService
from ars.world.robots.tcp import descriptors
from ars.world.physics.control.stack import control_stack_of
from ars.world.scene.compiler import compile_scene

ROOT = Path(__file__).resolve().parents[2]
HEAD = 'a' * 40


def runner(service):
    def run(count, *, before_step=None, after_step=None):
        for index in range(count):
            if before_step and (reason := before_step(index)):
                return reason
            service.advance_steps(1)
            if after_step and (reason := after_step(index)):
                return reason
        return None
    return run


class SegmentCheckpoints(unittest.TestCase):
    def setUp(self):
        wp.config.enable_cuda = False
        # Native rigid physics only: substep motion guards refuse Host/FBA coupling, so the sponge is removed.
        self.config = replace(load_project(ROOT / 'examples/soft-goods/panda-sponge/scene.json')[0], softs=(), host=None)
        self.sequence = 0

    def build(self, checkpoints='boundaries'):
        context = RunContext.create(task_id='segment-checkpoints', candidate_commit=HEAD, repository=ROOT)
        e = compile_scene(self.config, device='cpu', use_cuda_graph=False, cache=context.cache, checkpoints=checkpoints)
        self.addCleanup(e.close)
        s = CommandService(e, context)
        s.motion_runner = s.step_runner = runner(s)
        return e, s

    def call(self, s, name, payload, schema='ars.command.v1', status='APPLIED'):
        self.sequence += 1
        result = s.execute(dict(schema=schema, request_id=f'request{self.sequence}', generation=s.execution.generation,
                                name=name, payload=payload))
        self.assertEqual(result['status'], status, result)
        return result.get('data')

    def motion(self, e, delta, **extra):
        d = descriptors(e)[0]
        binding = next(b for b in e.model_bindings if b.instance == d['instance'])
        q = e.state_0.joint_q.numpy()
        targets = {}
        for joint, actuator in zip(d['joints'], d['actuators']):
            lo, hi = d['ranges'][actuator]
            targets[joint] = min(max(float(q[binding.coordinates[joint]]) + delta, lo + .05), hi - .05)
        return dict(instance=d['instance'], tcp=d['tcp'], targets=targets, steps=60,
                    max_step_delta=dict.fromkeys(targets, .02), **extra)

    def state(self, e):
        state = e.state_0
        return state.body_q.numpy().copy(), state.joint_q.numpy().copy(), state.joint_qd.numpy().copy(), e.sim_time

    def test_guarded_motion_save_and_fresh_instance_restore_continue_identically(self):
        e, s = self.build()
        hand = next(n for n in e.model.body_label if n.endswith('/hand'))
        # A substep displacement guard stops inside a control step: the substep clock must cross the restore.
        stopped = self.call(s, 'robot_motion', self.motion(e, .15, settle=True, stop_if=[dict(entity=hand, displacement_m=.004)]),
                            status='STOPPED')
        self.assertEqual(stopped['stop']['condition']['displacement_m'], .004)
        self.assertGreater(e._skipped_substeps, 0)
        self.call(s, 'step', dict(count=40))
        # An unsettled move leaves a joint braking profile that the next steps keep executing.
        self.call(s, 'robot_motion', self.motion(e, -.1, settle=False))
        self.assertIn('joint_motion', s._tcp_goals[descriptors(e)[0]['instance']])
        label = 'goal:' + ','.join(f'goal.1.0.{i}' for i in range(60))
        saved = self.call(s, 'checkpoint_save', dict(label=label), schema='ars.command.v2')
        self.assertEqual((saved['step'], saved['generation'], saved['label'], saved['receipt_count']),
                         (e.step_count, e.generation, label[:200], s._sequence))
        self.assertEqual(saved['description'], label)
        self.assertLess(saved['capture_s'], 5.)
        checkpoint, manifest = read_checkpoint(saved['path'])
        self.assertEqual((manifest['label'], manifest['description']), (label[:200], label))
        self.assertIn('runtime.substep_clock', [f.name for f in checkpoint.fields])
        commands = [('step', dict(count=25)), ('actuators', dict(instance=descriptors(e)[0]['instance'], values=dict(actuator8=120.))),
                    ('robot_motion', self.motion(e, .05, settle=True)), ('step', dict(count=10))]
        expected = []
        for name, payload in commands:
            self.call(s, name, payload)
            expected.append(self.state(e))
        fresh, fs = self.build()
        restored = self.call(fs, 'checkpoint_restore', dict(path=saved['path']), schema='ars.command.v2')
        self.assertEqual((restored['step'], fresh.generation), (saved['step'], 1))
        self.assertEqual(fresh.sim_time, saved['time_s'])
        # Restored intents continue under the new generation (no stale-generation failure on the braking profile).
        self.assertEqual(fs._tcp_goals[descriptors(fresh)[0]['instance']]['joint_motion']['generation'], fresh.generation)
        for (name, payload), want in zip(commands, expected):
            self.call(fs, name, payload)
            got = self.state(fresh)
            for a, b in zip(got[:3], want[:3]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(got[3], want[3])

    def run_commands(self, e, s, commands):
        out = []
        for name, payload in commands:
            self.call(s, name, payload)
            out.append(self.state(e))
        return out

    def assert_same(self, got, want):
        for g, w in zip(got, want):
            for a, b in zip(g[:3], w[:3]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(g[3], w[3])

    def test_resume_equals_the_replayed_prefix_chained_and_refuses_another_identity_or_a_corrupt_save(self):
        # Segment trials (agent_workflows_verified/driver/segment.py): trial 1 marks after a mid-ramp move (a), trial 2
        # resumes there and marks again (b), trial 3 resumes from trial 2's mark (c). Each resume must continue as a
        # replay of the whole prefix from reset does: same poses and velocities, step for step.
        e, s = self.build()
        instance = descriptors(e)[0]['instance']
        a = [('robot_motion', self.motion(e, .1, settle=False)), ('step', dict(count=5))]   # the braking ramp is still running
        self.run_commands(e, s, a)
        self.assertIn('joint_motion', s._tcp_goals[instance])
        first = self.call(s, 'checkpoint_save', dict(label='mark:a'), schema='ars.command.v2')
        self.assertLess(first['bytes'], 256 * 1024)                      # mutable state only (sofa scene: 30 KB)
        self.assertLess(Path(first['path']).stat().st_size, 256 * 1024)
        b = [('step', dict(count=20)), ('actuators', dict(instance=instance, values=dict(actuator8=120.)))]
        c = [('robot_motion', self.motion(e, -.05, settle=False)), ('step', dict(count=15))]
        replayed = self.run_commands(e, s, b + c)

        resumed, rs = self.build()
        self.assertEqual(self.call(rs, 'checkpoint_restore', dict(path=first['path']), schema='ars.command.v2')['step'], first['step'])
        got = self.run_commands(resumed, rs, b)
        second = self.call(rs, 'checkpoint_save', dict(label='mark:b'), schema='ars.command.v2')
        got += self.run_commands(resumed, rs, c)
        self.assert_same(got, replayed)
        chained, cs = self.build()
        self.call(cs, 'checkpoint_restore', dict(path=second['path']), schema='ars.command.v2')
        self.assert_same(self.run_commands(chained, cs, c), replayed[len(b):])

        # Another physics identity, then a corrupt save: refused before anything changed, so the driver replays.
        changed = replace(self.config, gravity=-9.7)
        self.config, config = changed, self.config
        other, os_ = self.build()
        self.config = config
        before = self.state(other)
        refused = os_.execute(dict(schema='ars.command.v2', request_id='other', generation=other.generation,
                                   name='checkpoint_restore', payload=dict(path=first['path'])))
        self.assertEqual(refused['status'], 'REJECTED')
        self.assertRegex(refused['error'], 'identity mismatch|differs from the live scene')
        self.assert_same([self.state(other)], [before])
        blob = Path(second['path'])
        blob.write_bytes(blob.read_bytes()[:-8] + bytes(8))
        fresh, fs = self.build()
        refused = fs.execute(dict(schema='ars.command.v2', request_id='corrupt', generation=fresh.generation,
                                  name='checkpoint_restore', payload=dict(path=second['path'])))
        self.assertEqual(refused['status'], 'REJECTED')
        self.assertIn('digest', refused['error'])
        self.assertEqual(fresh.step_count, 0)

    def test_robot_motion_with_a_joint_lagging_its_command_starts_near_the_joint(self):
        e, s = self.build()
        d = descriptors(e)[0]
        binding = next(b for b in e.model_bindings if b.instance == d['instance'])
        q = e.state_0.joint_q.numpy()
        joint, actuator = d['joints'][1], d['actuators'][1]
        measured = float(q[binding.coordinates[joint]])
        self.call(s, 'actuators', dict(instance=d['instance'], values={actuator: measured + .09}))
        # The command is the control stack's joint_target waypoint; the ctrl setpoint only ramps toward it while stepping.
        setpoints = control_stack_of(e).joints(d['instance'])
        command = float(setpoints.target_numpy()[setpoints.names.index(actuator)])
        self.assertGreater(abs(command - measured), .08)
        motion = self.motion(e, 0., settle=True)
        written, write = [], e.robots.set_actuator_controls
        def record(instance, values, **kw):
            written.append(values[actuator])
            return write(instance, values, **kw)
        with patch.object(e.robots, 'set_actuator_controls', record):
            data = self.call(s, 'robot_motion', motion)
        self.assertTrue(data['completed'], data)
        self.assertEqual(len(written), motion['steps'])
        self.assertAlmostEqual(data['initial_q'][joint], measured, places=6)
        self.assertLessEqual(abs(written[0] - measured), 2 * .02 + 1e-9)
        for before, after in zip([measured + .02] + written, written):
            self.assertLessEqual(abs(after - before), .02 + 1e-9)
        self.assertAlmostEqual(written[-1], motion['targets'][joint], places=9)
        self.assertEqual(data['final_target'][joint], motion['targets'][joint])

    def test_operation_protocol_still_refuses_trial_commands(self):
        e, s = self.build(checkpoints=True)
        self.assertEqual(e.checkpoint_protocol, 'operations')
        self.call(s, 'robot_motion', self.motion(e, .05, settle=True), status='REJECTED')
        self.call(s, 'checkpoint_save', dict(label='x'), schema='ars.command.v2', status='REJECTED')


if __name__ == '__main__':
    unittest.main()
