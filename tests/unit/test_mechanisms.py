"""Behaviour-sidecar gears and mechanisms (detent, ratchet, lock, friction_hold): contract, the shared run-time law,
the native MuJoCo compile and the ART-16 behaviour checks, each passing as declared and failing when mis-modelled."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from ars.agent_workflows_verified.checks.mechanisms import mechanism_checks
from ars.base.contracts.scene.behavior import ObjectBehavior
from ars.base.contracts.physics.mechanisms import MechanismRules, detent_gains

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = json.loads((ROOT / 'src/ars/agent_workflows_verified/rubric/thresholds.json').read_text(encoding='utf-8'))

# One object with a part per mechanism; parts are separate bodies on the world, so tests do not disturb each other.
TOY = """<mujoco model="toy">
  <compiler angle="radian"/>
  <worldbody>
    <body name="small"><joint name="small" type="hinge" axis="0 0 1" damping="0.01"/>
      <geom type="cylinder" size="0.02 0.005" mass="0.05"/></body>
    <body name="big" pos="0.1 0 0"><joint name="big" type="hinge" axis="0 0 1" damping="0.01"/>
      <geom type="cylinder" size="0.08 0.005" mass="0.3"/></body>
    <body name="worm" pos="0.3 0 0"><joint name="worm" type="hinge" axis="1 0 0" damping="0.005"/>
      <geom type="cylinder" size="0.01 0.03" mass="0.05"/></body>
    <body name="wheel" pos="0.3 0.1 0"><joint name="wheel" type="hinge" axis="0 0 1" damping="0.01"/>
      <geom type="cylinder" size="0.05 0.005" mass="0.2"/></body>
    <body name="knob" pos="0 0.3 0"><joint name="knob" type="hinge" axis="0 0 1" range="-3 3" damping="0.0005" frictionloss="0.001"/>
      <geom type="cylinder" size="0.015 0.01" mass="0.03"/></body>
    <body name="drawer" pos="0.2 0.3 0"><joint name="drawer" type="slide" axis="1 0 0" range="0 0.3" damping="1" frictionloss="0.5"/>
      <geom type="box" size="0.1 0.1 0.03" mass="1"/></body>
    <body name="winch" pos="0 0.6 0"><joint name="winch" type="hinge" axis="0 0 1" damping="0.01"/>
      <geom type="cylinder" size="0.03 0.02" mass="0.2"/></body>
    <body name="pawl" pos="0 0.7 0"><joint name="pawl" type="hinge" axis="0 0 1" range="-0.5 0.5" damping="0.01"/>
      <geom type="box" size="0.02 0.005 0.005" mass="0.01"/></body>
    <body name="post" pos="0.3 0.6 0"><joint name="post" type="slide" axis="0 0 1" range="-0.2 0.2" damping="2" frictionloss="1"/>
      <geom type="cylinder" size="0.02 0.1" mass="0.5"/></body>
    <body name="lever" pos="0.4 0.6 0"><joint name="lever" type="hinge" axis="0 1 0" range="0 1.2" damping="0.01"/>
      <geom type="box" size="0.04 0.005 0.005" pos="0.04 0 0" mass="0.02"/></body>
    <body name="lid" pos="0 0.9 0"><joint name="lid" type="hinge" axis="0 1 0" range="-1.5 1.5" damping="0.05"/>
      <geom type="box" size="0.1 0.08 0.005" pos="0.1 0 0" mass="0.5"/></body>
  </worldbody>
</mujoco>
"""
GEAR = dict(id='pair', type='gear', driver='toy/small', driven='toy/big', ratio=-0.25)
WORM = dict(id='worm', type='gear', driver='toy/worm', driven='toy/wheel', ratio=1 / 30, self_locking=True, hold_force=1.0)
KNOB = dict(id='knob', type='detent', joint='toy/knob', pitch=2 * math.pi / 8, hold_force=0.02)
DRAWER = dict(id='drawer', type='detent', joint='toy/drawer', positions=[0, 0.1, 0.25], hold_force=5)
RATCHET = dict(id='winch', type='ratchet', joint='toy/winch', direction=1, pitch=2 * math.pi / 12, when=dict(joint='toy/pawl', below=0.2))
LOCK = dict(id='post', type='lock', joint='toy/post', hold_force=30, when=dict(joint='toy/lever', above=0.6))
HOLD = dict(id='lid', type='friction_hold', joint='toy/lid', hold_force=1.5)


class ContractTest(unittest.TestCase):
    def test_round_trip_and_friction(self):
        b = ObjectBehavior.from_dict(dict(constraints=[GEAR, WORM], mechanisms=[KNOB, DRAWER, RATCHET, LOCK, HOLD]))
        self.assertEqual(b, ObjectBehavior.from_dict(json.loads(json.dumps(b.to_dict()))))
        self.assertEqual(b.joint_friction(), {'toy/wheel': 1.0, 'toy/post': 0.0, 'toy/lid': 1.5})
        self.assertIn('toy/pawl', b.names())

    def test_gear_written_with_the_large_coefficient(self):
        b = ObjectBehavior.from_dict(dict(constraints=[GEAR, {**GEAR, 'id': 'up', 'ratio': -4.0}]))
        self.assertEqual(b.constraints[0].coupling(), ('toy/small', 'toy/big', (0., -4.0, 0., 0., 0.)))
        self.assertEqual(b.constraints[1].coupling(), ('toy/big', 'toy/small', (0., -4.0, 0., 0., 0.)))

    def test_rejected(self):
        for bad in (dict(constraints=[{**GEAR, 'ratio': 0}]), dict(constraints=[{**GEAR, 'lead': 0.01}]),
                    dict(constraints=[{k: v for k, v in WORM.items() if k != 'hold_force'}]),
                    dict(mechanisms=[{**KNOB, 'positions': [0, 1]}]), dict(mechanisms=[{k: v for k, v in KNOB.items() if k != 'pitch'}]),
                    dict(mechanisms=[{**RATCHET, 'direction': 2}]), dict(mechanisms=[{**LOCK, 'when': dict(joint='toy/lever')}]),
                    dict(mechanisms=[{k: v for k, v in LOCK.items() if k != 'when'}]), dict(mechanisms=[{**HOLD, 'pitch': 1}]),
                    dict(mechanisms=[{**LOCK, 'when': dict(state='missing', above=0.5)}]),
                    dict(mechanisms=[KNOB], drives=[dict(joint='toy/knob', ke=1)]),
                    dict(mechanisms=[{**HOLD, 'joint': 'toy/wheel'}], constraints=[WORM])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ObjectBehavior.from_dict(bad)


class RulesTest(unittest.TestCase):
    def rules(self, row, joints, **extra):
        return MechanismRules(ObjectBehavior.from_dict(dict(mechanisms=[row], **extra)).mechanisms, joints)

    def test_detent_target_is_capped(self):
        rules = self.rules(KNOB, {'toy/knob': (0., -3., 3., 0.)})
        m = rules.rows[0]
        ke, _ = detent_gains(m)
        self.assertAlmostEqual(ke * (rules.update({'toy/knob': 0.01}, {})['targets']['toy/knob'] - 0.01), -0.01 * ke)
        far = 0.3  # past the capture zone, before the midpoint: full hold force back toward 0
        self.assertAlmostEqual(ke * (rules.update({'toy/knob': far}, {})['targets']['toy/knob'] - far), -m.hold_force)
        self.assertAlmostEqual(rules.update({'toy/knob': 0.5}, {})['targets']['toy/knob'] - 0.5, m.hold_force / ke)

    def test_ratchet_limit_follows_teeth_and_lifts(self):
        rules = self.rules(RATCHET, {'toy/winch': (0., -1e4, 1e4, 0.), 'toy/pawl': (0., -.5, .5, 0.)})
        pitch = 2 * math.pi / 12
        self.assertEqual(rules.update({'toy/winch': 0.1, 'toy/pawl': 0.}, {})['limits'], {'toy/winch': (0., 1e4)})
        self.assertAlmostEqual(rules.update({'toy/winch': 1.2 * pitch, 'toy/pawl': 0.}, {})['limits']['toy/winch'][0], pitch)
        self.assertEqual(rules.update({'toy/winch': 0.9 * pitch, 'toy/pawl': 0.}, {})['limits'], {})  # unchanged: holds
        self.assertEqual(rules.update({'toy/winch': 0.9 * pitch, 'toy/pawl': 0.3}, {})['limits'], {'toy/winch': (-1e4, 1e4)})

    def test_lock_switches_friction(self):
        rules = self.rules({**LOCK, 'when': dict(state='clamped', above=0.5)}, {'toy/post': (0., -.2, .2, 1.)},
                           state=[dict(name='clamped', initial=0)])
        self.assertEqual(rules.update({}, {'clamped': 0.})['friction'], {'toy/post': 1.})
        self.assertEqual(rules.update({}, {'clamped': 1.})['friction'], {'toy/post': 30.})
        self.assertEqual(rules.update({}, {'clamped': 1.})['friction'], {})


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.xml = self.tmp / 'toy.xml'

    def check(self, behavior, xml=TOY):
        self.xml.write_text(xml, encoding='utf-8')
        obj = SimpleNamespace(name='toy', entry=self.xml, position=[0, 0, 0], quaternion=[0, 0, 0, 1], semantics={})
        ctx = SimpleNamespace(ws=SimpleNamespace(scene_json=self.tmp / 'scene.json'), objects=[obj],
                              scene=dict(control_hz=50, substeps=4, behavior=behavior), th=lambda item, key: THRESHOLDS[item][key])
        return {row['measure']['id'] if row['measure'] and 'id' in row['measure'] else row['target']: row for row in mechanism_checks(ctx)}

    def test_declared_mechanisms_pass(self):
        rows = self.check(dict(constraints=[GEAR, WORM], mechanisms=[KNOB, DRAWER, RATCHET, LOCK, HOLD]))
        for name in ('pair', 'worm', 'knob', 'drawer', 'winch', 'post', 'lid'):
            with self.subTest(name=name):
                self.assertEqual(rows[name]['verdict'], 'pass', rows[name])
        self.assertAlmostEqual(rows['pair']['measure']['measured_ratio'], -0.25, delta=0.0125)

    def test_mis_modelled_mechanisms_fail(self):
        sprung = TOY.replace('damping="0.0005" frictionloss="0.001"', 'damping="0.0005" frictionloss="0.001" stiffness="0.2"')
        rows = self.check(dict(mechanisms=[KNOB, {**HOLD, 'hold_force': 0.2}]), sprung)
        self.assertEqual(rows['knob']['verdict'], 'fail', rows['knob'])  # a leftover 0.2 N m/rad spring outpulls the 0.02 N m click
        self.assertIn('sags', rows['lid']['reason'])  # 0.2 N m does not hold a ~0.5 N m lid
        sticky = TOY.replace('damping="2" frictionloss="1"', 'damping="2" frictionloss="40"')
        rows = self.check(dict(mechanisms=[LOCK]), sticky)
        self.assertIn('does not release', rows['post']['reason'])

    def test_plain_linear_coupling_is_flagged(self):
        plain = dict(id='pair', type='joint', joint1='toy/big', joint2='toy/small', polycoef=[0, -0.25, 0, 0, 0])
        [row] = [r for r in self.check(dict(constraints=[plain])).values() if r['verdict'] != 'n/a']
        self.assertEqual(row['verdict'], 'fail')  # written on the small side: nearly slack
        self.assertIn('declare type gear', row['reason'])
        stiff = dict(plain, joint1='toy/small', joint2='toy/big', polycoef=[0, -4, 0, 0, 0])
        [row] = [r for r in self.check(dict(constraints=[stiff])).values() if r['verdict'] != 'n/a']
        self.assertEqual(row['verdict'], 'pass')
        self.assertIn('in all but name', row['reason'])


if __name__ == '__main__':
    unittest.main()
