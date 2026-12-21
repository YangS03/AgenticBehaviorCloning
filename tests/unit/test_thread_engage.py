"""Fast unit tests for loose-body threaded engagement (gap G27):
contract validation, 2.2.5 parameter reuse, look/goal readouts, pure 3D frame math & engagement state machine,
and plain-MuJoCo MjSpec compilation. Full Newton CPU/CUDA/robot runtime lives in tests/integration/test_thread_engage.py."""
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from ars.base.contracts.physics.mechanisms import add_behavior_constraints
from ars.base.contracts.physics.threads import (
    PHASE_KE,
    ThreadEngageRules,
    first_thread_stop,
    is_thread_part,
    quat_rot,
    thread_frame_quat,
)
from ars.base.contracts.scene.behavior import HOLD_SOLIMP, ObjectBehavior, SCREW_HOLD_FORCE
from ars.base.contracts.scene.config import SceneConfig
from ars.base.contracts.scene.threads import ThreadedEngagement
from ars.base.tasks.definition import Goal, object_state_names
from ars.base.tasks.goals import GoalEvaluator


BASE_THREAD = dict(
    id='cap_thread',
    part=dict(body='cap', anchor=[0, 0, -0.02], axis=[0, 0, -1]),
    counterpart=dict(body='socket', anchor=[0, 0, 0.02], axis=[0, 0, -1]),
    lead=0.004,
    turns=3.0,
)


def _quat_axis_angle(axis, angle):
    norm = math.sqrt(sum(a * a for a in axis))
    ax, ay, az = (a / norm for a in axis)
    s, c = math.sin(0.5 * angle), math.cos(0.5 * angle)
    return (ax * s, ay * s, az * s, c)


def _scene_dict(behavior, **extra):
    return dict(
        schema_version=1,
        solver='mujoco',
        control_hz=50,
        substeps=4,
        bodies=[dict(name='cap', position=[0.0, 0.0, 0.255], half_extents=[0.015, 0.015, 0.015], density=1851.85)],
        behavior=behavior,
        **extra,
    )


class ThreadContractTest(unittest.TestCase):
    def test_roundtrip_and_225_defaults(self):
        b = ObjectBehavior.from_dict(dict(threads=[BASE_THREAD]))
        t = b.threads[0]
        self.assertEqual(t.handedness, 'right')
        self.assertEqual(t.lead, 0.004)
        self.assertEqual(t.signed_lead, 0.004)
        self.assertAlmostEqual(t.length, 0.012)
        self.assertTrue(t.self_locking)
        self.assertEqual(t.hold_force, SCREW_HOLD_FORCE)
        self.assertAlmostEqual(t.screw_polycoef()[1], 2 * math.pi / 0.004)
        self.assertEqual(b, ObjectBehavior.from_dict(json.loads(json.dumps(b.to_dict()))))
        self.assertEqual(b.names(), {'cap', 'socket'})

    def test_capture_angle_defaults_to_the_cross_threading_tilt(self):
        """Half a lead over the thread diameter, from the resolved lead; without a radius the general default."""
        for lead, radius, degrees in ((0.0036, 0.0124, 4.15), (-0.0036, 0.0124, 4.15), (0.004, 0.0102, 5.60)):
            t = ThreadedEngagement.from_dict({**BASE_THREAD, 'lead': lead, 'radius': radius})
            self.assertAlmostEqual(math.degrees(t.capture_angle), degrees, places=2)
            self.assertEqual(t, ThreadedEngagement.from_dict(json.loads(json.dumps(t.to_dict()))))
        self.assertEqual(ThreadedEngagement.from_dict(BASE_THREAD).capture_angle, 0.26)
        self.assertEqual(ThreadedEngagement.from_dict({**BASE_THREAD, 'radius': 0.0124, 'capture_angle': 0.1}).capture_angle, 0.1)

    def test_per_end_declarations_and_left_hand(self):
        td = dict(
            id='lh_nut',
            part=dict(body='nut', anchor=[0, 0, 0], axis=[0, 0, 1], handedness='left', lead=0.002, turns=4.0),
            counterpart=dict(body='bolt', anchor=[0, 0, 0.05], axis=[0, 0, 1], handedness='left', lead=0.002, turns=3.0),
            self_locking=False,
            turn_torque=0.04,
            seat_torque=0.2,
        )
        t = ObjectBehavior.from_dict(dict(threads=[td])).threads[0]
        self.assertEqual(t.handedness, 'left')
        self.assertEqual(t.sign, -1.0)
        self.assertEqual(t.signed_lead, -0.002)
        self.assertEqual(t.turns, 3.0)
        self.assertAlmostEqual(t.length, 0.006)
        self.assertIsNone(t.hold_force)
        self.assertAlmostEqual(t.spin_friction, 0.04)
        self.assertEqual(t.state_names(), ('lh_nut.engaged', 'lh_nut.turns', 'lh_nut.seated', 'lh_nut.unscrewed', 'lh_nut.torque'))

    def test_validation_rejects_bad_threads(self):
        bad = [
            {**BASE_THREAD, 'lead': 0.0},
            {**BASE_THREAD, 'lead': -0.004, 'handedness': 'right'},
            {**BASE_THREAD, 'part': dict(body='world', anchor=[0, 0, 0], axis=[0, 0, -1])},
            {**BASE_THREAD, 'counterpart': dict(body='cap', anchor=[0, 0, 0], axis=[0, 0, -1])},
            {**BASE_THREAD, 'part': dict(body='cap', anchor=[0, 0, 0], axis=[0, 0, 0])},
            {**BASE_THREAD, 'length': 0.05},
            {**BASE_THREAD, 'capture_angle': 2.0},
            {**BASE_THREAD, 'initial_turns': 4.0},
            {**BASE_THREAD, 'part': dict(body='cap', anchor=[0, 0, 0], axis=[0, 0, -1], lead=0.002)},
            {**BASE_THREAD, 'part': dict(body='cap', anchor=[0, 0, 0], axis=[0, 0, -1], handedness='left'),
             'counterpart': dict(body='socket', anchor=[0, 0, 0], axis=[0, 0, -1], handedness='right')},
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                ObjectBehavior.from_dict(dict(threads=[item]))
        with self.assertRaises(ValueError):
            ObjectBehavior.from_dict(dict(state=[dict(name='cap_thread.engaged')], threads=[BASE_THREAD]))

    def test_look_and_goals_use_thread_readouts(self):
        look = [dict(state='cap_thread.seated', levels=[0.5],
                     light=dict(type='point', position=[0, 0, 0.3], range=1.0, color=[1, 0.9, 0.7], intensity_cd=5.0),
                     intensity=[0.0, 1.0])]
        cfg = SceneConfig.from_dict(_scene_dict(dict(threads=[BASE_THREAD], look=look)))
        self.assertEqual(cfg.behavior.bands({}), (0,))
        self.assertEqual(cfg.behavior.bands({'cap_thread.seated': 1.0}), (1,))
        names = object_state_names(cfg)
        for suffix in ('engaged', 'turns', 'seated', 'unscrewed'):
            self.assertIn(f'cap_thread.{suffix}', names)
        goal = Goal.parse(dict(kind='object_state', subject='cap_thread.seated', lower=0.5, upper=1.5))
        self.assertEqual(goal.check(cfg, joint_types={}), [])
        ev = GoalEvaluator(goal)
        self.assertFalse(ev(dict(time_s=0.0, object_states={'cap_thread.seated': 0.0})).success)
        self.assertTrue(ev(dict(time_s=1.0, object_states={'cap_thread.seated': 1.0})).success)

    def test_robot_body_rejected_in_thread(self):
        tmp = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        arm = [dict(name='panda', pack=str(tmp / 'arm.json'), pack_sha256='0' * 64, source_root=str(tmp))]
        td = {**BASE_THREAD, 'part': dict(body='panda/hand', anchor=[0, 0, 0], axis=[0, 0, -1])}
        with self.assertRaisesRegex(ValueError, 'robot parts'):
            SceneConfig.from_dict(_scene_dict(dict(threads=[td]), model_robots=arm))


class ThreadLawTest(unittest.TestCase):
    def test_frame_quat_all_axes(self):
        for axis in ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
                     (0.57735027, 0.57735027, 0.57735027), (-0.6, 0.8, 0.0)):
            q = thread_frame_quat(axis)
            z = quat_rot(q, (0.0, 0.0, 1.0))
            for a, b in zip(z, axis):
                self.assertAlmostEqual(a, b, places=6)

    def test_rules_lifecycle_and_handedness(self):
        for hand, sign in (('right', 1.0), ('left', -1.0)):
            spec = ThreadedEngagement.from_dict({**BASE_THREAD, 'handedness': hand, 'seat_torque': 0.2})
            rules = ThreadEngageRules([spec], array=lambda shape: np.zeros(shape, dtype=np.float64))
            cp = [0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0]
            far = [0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0]
            self.assertEqual(rules.update([far], [cp], [0.0])['eq_active'], {})
            mouth = [0.0, 0.0, 0.24, *_quat_axis_angle((0, 0, -1), 1.2)]
            for _ in range(5):
                self.assertEqual(rules.update([mouth], [cp], [0.0])['eq_active'], {})
            for k in range(1, 5):
                p = [0.0, 0.0, 0.24, *_quat_axis_angle((0, 0, -1), 1.2 - sign * 0.05 * k)]
                self.assertEqual(rules.update([p], [cp], [0.0])['eq_active'], {})
            p_eng = [0.0, 0.0, 0.24, *_quat_axis_angle((0, 0, -1), 1.2 - sign * 0.20 + sign * 0.08)]
            self.assertEqual(rules.update([p_eng], [cp], [0.0])['eq_active'], {0: True})
            self.assertEqual(rules.states()['cap_thread.engaged'], 1.0)
            rules.update([p_eng], [cp], [sign * 3.0 * 2 * math.pi], [rules.state[0, 10]])
            self.assertEqual(rules.states()['cap_thread.seated'], 0.0)
            ph_tight = rules.state[0, 10] + sign * (0.2 / PHASE_KE)
            rules.update([p_eng], [cp], [sign * 3.0 * 2 * math.pi], [ph_tight])
            self.assertAlmostEqual(rules.states()['cap_thread.torque'], 0.2, places=5)
            self.assertEqual(rules.states()['cap_thread.seated'], 1.0)
            rules.update([p_eng], [cp], [sign * (3.0 * 2 * math.pi - 0.005)], [rules.state[0, 10]])
            self.assertEqual(rules.states()['cap_thread.seated'], 1.0)
            self.assertEqual(rules.update([p_eng], [cp], [-sign * 0.1 * 2 * math.pi])['eq_active'], {0: False})
            self.assertEqual(rules.states()['cap_thread.engaged'], 0.0)
            self.assertEqual(rules.states()['cap_thread.unscrewed'], 1.0)


    def test_part_spinning_out_never_engages(self):
        """A spin past half a turn per step looks reversed in the poses; the measured spin rate decides."""
        cp = [0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0]
        for rate, engages in ((-200.0, False), (200.0, True)):
            rules = ThreadEngageRules([ThreadedEngagement.from_dict(BASE_THREAD)],
                                      array=lambda shape: np.zeros(shape, dtype=np.float64))
            for k in range(6):
                p = [0.0, 0.0, 0.24, *_quat_axis_angle((0, 0, -1), 0.5 * k)]
                rules.update([p], [cp], [0.0], spin_rate=lambda i: rate)
            self.assertEqual(rules.states()['cap_thread.engaged'] > 0.5, engages)

    def test_first_thread_leaves_the_capture_region_reachable(self):
        """A part tilted by capture_angle touches the mouth while its anchor is still within capture_axial."""
        for extra in ({}, dict(capture_axial=0.001, radius=0.02), dict(capture_radial=0.0008, capture_axial=0.0005)):
            spec = ThreadedEngagement.from_dict({**BASE_THREAD, **extra})
            radius, half, centre, _, centres = first_thread_stop(spec)
            self.assertEqual(radius, extra.get('radius', 2 * spec.capture_radial))
            self.assertLess(centre - half, spec.capture_axial)
            self.assertLess(centres[0][0] * math.sin(spec.capture_angle), spec.capture_axial)


class NativeThreadTest(unittest.TestCase):
    def test_native_mj_spec_compile(self):
        xml = """<mujoco><worldbody>
            <body name="socket" pos="0 0 0.2"><geom type="box" size="0.03 0.03 0.02"/></body>
            <body name="cap" pos="0 0 0.26"><freejoint/><geom type="cylinder" size="0.015 0.015" mass="0.05"/></body>
        </worldbody></mujoco>"""
        spec = mujoco.MjSpec.from_string(xml)
        beh = ObjectBehavior.from_dict(dict(threads=[BASE_THREAD]))
        add_behavior_constraints(spec, beh)
        m = spec.compile()
        sl = m.joint('__thread/cap_thread/slide')
        sp = m.joint('__thread/cap_thread/spin')
        self.assertEqual(float(m.dof_frictionloss[sl.dofadr[0]]), SCREW_HOLD_FORCE)
        self.assertAlmostEqual(float(m.dof_solimp[sl.dofadr[0], 0]), HOLD_SOLIMP[0], places=6)
        self.assertGreaterEqual(float(m.dof_armature[sl.dofadr[0]]), 1.0)
        self.assertAlmostEqual(float(m.dof_solref[sl.dofadr[0], 0]), 0.002, places=6)
        eq_names = [m.equality(i).name for i in range(m.neq)]
        self.assertIn('__thread/cap_thread/screw', eq_names)
        self.assertIn('__thread/cap_thread/engage', eq_names)
        self.assertEqual(int(m.eq_active0[eq_names.index('__thread/cap_thread/engage')]), 0)
        self.assertGreater(sp.id, -1)
        # The first thread: locked carrier, four contact pairs, nothing else to collide with or to weigh.
        self.assertEqual(int(m.eq_active0[eq_names.index('__thread/cap_thread/lock')]), 1)
        self.assertEqual(m.npair, 4)
        self.assertAlmostEqual(float(m.body('cap').mass[0]), 0.05)
        for geom in {int(g) for pair in zip(m.pair_geom1, m.pair_geom2) for g in pair}:
            self.assertTrue(is_thread_part(m.geom(geom).name))
            self.assertEqual((int(m.geom_contype[geom]), int(m.geom_conaffinity[geom])), (0, 0))


if __name__ == '__main__':
    unittest.main()
