"""Exploration snapshots and debug set_state on the Franka tabletop (app/runtime/control/explore.py, set_state.py), through
the worker's dispatch.

ARS_TEST_DEVICE selects the lane (cpu = MuJoCo C, default; cuda = MuJoCo-Warp). A restore is bitwise on both; the run
after it repeats the original bitwise on CPU only (MuJoCo-Warp float atomics: deterministic mode off)."""
import os
from pathlib import Path
import sys
import threading
import unittest

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_physics_tabletop_acceptance import SETTLE, write_scene  # noqa: E402

DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
# Servo hold after a set_state: largest joint error after 1 s under gravity (Franka position servos, no gravity
# compensation); a plain joint write that leaves the servo inputs drifts back by the whole move.
HOLD_RAD = .03


def floats(values):
    return [float(v) for v in values]


class FakeTrial:
    slice_steps = 10
    path = None  # an unrecorded trial (Trial.path)

    def start(self, sample):
        pass

    def end(self):
        return {}


class ExploreStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ars.base.records.artifacts import RunContext
        from ars.app.runtime.session.bus import SimBus
        from ars.base.project.loading import load_project
        from ars.world.robots.tcp import descriptors
        from ars.app.runtime.session.commands import CommandService
        from ars.app.runtime.session.worker import _Connection, _Controller, _OwnerLoop
        from ars.world.scene.compiler import compile_scene
        if DEVICE == 'cpu':
            wp.config.enable_cuda = False
        ctx = RunContext.create(task_id='explore-state', candidate_commit='0' * 40)
        config = load_project(write_scene(ctx.temporary))[0]
        cls.e = compile_scene(config, device=DEVICE, use_cuda_graph=DEVICE != 'cpu', cache=ctx.cache)
        cls.service = CommandService(cls.e, ctx, realtime=True, recording_policy='operations')
        cls.bus = SimBus()
        cls.controller = _Controller(cls.service, cls.bus, 'explore')
        cls.connection = _Connection()
        cls.controller.dispatch(cls.connection, {'kind': 'acquire'})

        class Stream:
            def mark_dirty(self):
                pass

            def service(self):
                pass
        _OwnerLoop(cls.bus, cls.controller, cls.service, Stream(), threading.Event(), pacing=False)
        cls.desc = descriptors(cls.e)[0]
        cls.binding = next(b for b in cls.e.model_bindings if b.instance == cls.desc['instance'])
        cls.seq = 0
        cls.cmd('step', dict(count=SETTLE))

    @classmethod
    def tearDownClass(cls):
        cls.service.close(); cls.bus.close(); cls.e.close()

    @classmethod
    def cmd(cls, name, payload, status='APPLIED'):
        cls.seq += 1
        command = dict(schema='ars.command.v1', request_id=f'x{cls.seq}', generation=cls.e.generation, name=name, payload=payload)
        result = cls.controller.dispatch(cls.connection, dict(kind='command', command=command))
        if status is not None and result['status'] != status:
            raise AssertionError(f'{name}: {result}')
        return result

    def state(self):
        with self.e.read_state() as state:
            wp.synchronize_device(self.e.model.device)
            return state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()

    def arm_q(self):
        q, _ = self.state()
        return np.array([q[self.binding.coordinates[j]] for j in self.desc['joints']])

    def free_pose(self, name):
        body = [i for i, label in enumerate(self.e.model.body_label) if label.endswith('/' + name)][0]
        with self.e.read_state() as state:
            return state.body_q.numpy()[body].astype(float)

    def reset(self):
        self.cmd('reset', {})
        self.cmd('step', dict(count=SETTLE))

    def start_trial(self):
        self.controller.trial_factory = lambda trial, hz: FakeTrial()
        return self.controller.trial_request(self.connection, {'action': 'start', 'trial': {}})

    def test_restore_is_exact_and_the_rerun_repeats(self):
        self.reset()
        self.cmd('explore_state', dict(action='save', label='a'))
        saved = self.state()
        self.cmd('step', dict(count=60))
        first = self.state()
        # The yellow cube sits on the red one: lift it clear.
        pose = self.free_pose('yellow_cube')
        self.cmd('set_state', dict(bodies={'yellow_cube': dict(position=floats(pose[:3] + [0, 0, .05]), quaternion=floats(pose[3:]))}))
        self.cmd('step', dict(count=40))
        out = self.cmd('explore_state', dict(action='restore', label='a'))
        self.assertTrue(out['data']['exact'])
        for a, b in zip(saved, self.state()):
            self.assertEqual(a.tobytes(), b.tobytes())
        self.cmd('step', dict(count=60))
        again = self.state()
        for a, b in zip(first, again):
            if DEVICE == 'cpu':
                self.assertEqual(a.tobytes(), b.tobytes())
            else:
                self.assertLess(float(np.max(np.abs(a - b))), 1e-3)
        listing = self.cmd('explore_state', dict(action='list'))['data']
        self.assertEqual([s['label'] for s in listing['snapshots']], ['a'])
        self.assertEqual(listing['dirty']['by'], 'restore a')
        self.cmd('explore_state', dict(action='drop', label='a'))

    def test_set_state_holds_and_trials_need_a_reset(self):
        self.reset()
        self.cmd('explore_state', dict(action='save', label='home'))
        q0 = self.arm_q()
        target = q0 + np.array([.25, -.2, .15, .2, -.1, .15, 0.])[:len(q0)]
        joints = dict(zip(self.desc['joints'], map(float, target)))
        data = self.cmd('set_state', dict(instance=self.desc['instance'], joints=joints))['data']
        self.assertEqual(set(data['held']), set(self.desc['actuators']))
        self.assertNotIn('not_held', data)
        self.assertLess(float(np.max(np.abs(self.arm_q() - target))), 1e-6)  # float32 joint_q
        # Marked: dirty by set_state, and the published state (what recordings keep) carries the mark until a reset.
        self.assertEqual(self.service.explore.dirty['by'], 'set_state')
        self.assertEqual([m['instance'] for m in self.service.publish_state()['set_state']], [self.desc['instance']])
        self.cmd('step', dict(count=100))
        held = float(np.max(np.abs(self.arm_q() - target)))
        # joint_positions is a state write too: the control stack re-aims the servos the same way (DESIGN 2.6, D10).
        self.cmd('explore_state', dict(action='restore', label='home'))
        self.cmd('joint_positions', dict(instance=self.desc['instance'], values=joints))
        self.cmd('step', dict(count=100))
        drift = float(np.max(np.abs(self.arm_q() - target)))
        self.assertLess(held, HOLD_RAD, (held, drift))
        self.assertLess(drift, HOLD_RAD, (held, drift))
        # Dirty until a reset: no trial starts, and the tools are refused while a trial runs.
        with self.assertRaisesRegex(ValueError, 'reset before a trial'):
            self.start_trial()
        self.reset()
        self.assertNotIn('set_state', self.service.publish_state())
        self.start_trial()
        try:
            for name, payload in (('explore_state', dict(action='list')),
                                  ('set_state', dict(instance=self.desc['instance'], joints=joints))):
                result = self.cmd(name, payload, status='REJECTED')
                self.assertIn('refused during a trial', result['error'])
        finally:
            self.controller.end_trial()
        self.cmd('explore_state', dict(action='drop', label='home'))

    def test_set_state_refuses_overlap_and_writes_nothing(self):
        self.reset()
        before = self.state()
        pose = self.free_pose('red_cube')
        result = self.cmd('set_state', dict(bodies={'red_cube': dict(position=floats(pose[:3] - [0, 0, .02]),
                                                                            quaternion=floats(pose[3:]))}), status='REJECTED')
        self.assertIn('red_cube', result['error'])
        for a, b in zip(before, self.state()):
            self.assertEqual(a.tobytes(), b.tobytes())
        # The arm swung down into the table: refused with the robot's pairs.
        joint = self.desc['joints'][1]
        q0 = self.arm_q()[1]
        refusal = None
        for delta in np.arange(.2, 1.6, .2):
            result = self.cmd('set_state', dict(instance=self.desc['instance'], joints={joint: float(q0 + delta)}), status=None)
            if result['status'] == 'REJECTED':
                refusal = result['error']
                break
        self.assertIsNotNone(refusal)
        self.assertIn('set_state refused', refusal)
        self.assertIn('arm/', refusal)
        self.assertIsNone(self.e.fault)


if __name__ == '__main__':
    unittest.main()
