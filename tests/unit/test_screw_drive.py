import json
import math
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import mujoco

from ars.agent_workflows_verified.checks.mj import backdrive_checks
from ars.base.contracts.scene.behavior import HOLD_SOLIMP, SCREW_HOLD_FORCE, ObjectBehavior
from ars.world.scene.native_scene import add_behavior_constraints

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = json.loads((ROOT / 'src/ars/agent_workflows_verified/rubric/thresholds.json').read_text(encoding='utf-8'))

# The agent's lathe, reduced: saddle on a bed slide, the carriage handwheel (crank) a child of the saddle.
LATHE = """<mujoco model="lathe">
  <worldbody>
    <body name="bed"><geom type="box" size="0.4 0.1 0.02"/></body>
    <body name="saddle" pos="0 0 0.05">
      <joint name="saddle_slide" type="slide" axis="1 0 0" range="-0.3 0.3" damping="5" frictionloss="1"/>
      <geom type="box" size="0.08 0.08 0.02" mass="2"/>
      <body name="handwheel" pos="0 -0.1 0">
        <joint name="crank" type="hinge" axis="0 1 0" damping="0.05" frictionloss="0.05"/>
        <geom type="cylinder" fromto="0 0.005 0 0 -0.005 0" size="0.05" mass="0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
RACK = dict(id='carriage_feed', type='joint', joint1='lathe/saddle_slide', joint2='lathe/crank', polycoef=[0, 0.006, 0, 0, 0])
SCREW = dict(id='carriage_feed', type='screw', driver='lathe/crank', driven='lathe/saddle_slide', lead=2 * math.pi * 0.006)


class ScrewContractTest(unittest.TestCase):
    def test_fields(self):
        b = ObjectBehavior.from_dict(dict(constraints=[SCREW]))
        c = b.constraints[0]
        self.assertEqual((c.self_locking, c.hold_force), (True, SCREW_HOLD_FORCE))
        self.assertEqual(b, ObjectBehavior.from_dict(json.loads(json.dumps(b.to_dict()))))
        self.assertEqual(b.joint_friction(), {'lathe/saddle_slide': SCREW_HOLD_FORCE})
        free = ObjectBehavior.from_dict(dict(constraints=[{**SCREW, 'self_locking': False}]))
        self.assertIsNone(free.constraints[0].hold_force)
        self.assertEqual(free.joint_friction(), {})
        for bad in ({**SCREW, 'lead': 0}, {**SCREW, 'driven': 'lathe/crank'}, {**SCREW, 'joint1': 'lathe/crank'},
                    {k: v for k, v in SCREW.items() if k != 'lead'}, {**RACK, 'lead': 0.01}, {**RACK, 'self_locking': True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ObjectBehavior.from_dict(dict(constraints=[bad]))

    def test_coupling_is_written_on_the_driver(self):
        # driver = (2 pi / lead) driven: MuJoCo sizes the row's softness without the ratio, so the ratio stays > 1.
        driver, driven, poly = ObjectBehavior.from_dict(dict(constraints=[SCREW])).constraints[0].coupling()
        self.assertEqual((driver, driven), ('lathe/crank', 'lathe/saddle_slide'))
        self.assertAlmostEqual(poly[1], 1 / 0.006)

    def test_native_compile(self):
        spec = mujoco.MjSpec()
        spec.attach(mujoco.MjSpec.from_string(LATHE), frame=spec.worldbody.add_frame(), prefix='lathe/')
        add_behavior_constraints(spec, ObjectBehavior.from_dict(dict(constraints=[SCREW])))
        m = spec.compile()
        slide = m.joint('lathe/saddle_slide')
        self.assertEqual(float(m.dof_frictionloss[slide.dofadr[0]]), SCREW_HOLD_FORCE)
        self.assertAlmostEqual(float(m.dof_solimp[slide.dofadr[0], 0]), HOLD_SOLIMP[0], places=6)
        self.assertEqual((m.eq_obj1id[0], m.eq_obj2id[0]), (m.joint('lathe/crank').id, slide.id))


class BackdriveCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / 'lathe.xml').write_text(LATHE, encoding='utf-8')

    def check(self, constraint, item='ART-15'):
        obj = SimpleNamespace(name='lathe', entry=self.tmp / 'lathe.xml', position=[0, 0, 0], quaternion=[0, 0, 0, 1], semantics={})
        ctx = SimpleNamespace(ws=SimpleNamespace(scene_json=self.tmp / 'scene.json'), objects=[obj],
                              scene=dict(control_hz=50, substeps=4, behavior=dict(constraints=[constraint])),
                              th=lambda item, key: THRESHOLDS[item][key])
        rows = {r['id']: r for r in backdrive_checks(ctx)}
        self.assertEqual(set(rows), {'ART-15', 'ART-15b'})  # ART-15b: the drive torque part, information only
        self.assertEqual({r['target'] for r in rows.values()}, {'lathe/saddle_slide'})
        return rows[item]

    def test_handwheel_on_the_saddle_back_drives(self):
        row = self.check(RACK)
        self.assertEqual(row['verdict'], 'fail', row)
        self.assertIn('back-drivable', row['reason'])
        self.assertGreater(max(row['measure']['push_travel_mm'].values()), 10)

    def test_self_locking_screw_holds(self):
        row = self.check(SCREW)
        self.assertEqual(row['verdict'], 'pass', row)
        self.assertLess(max(row['measure']['push_travel_mm'].values()), 1)
        self.assertGreater(row['measure']['drive_travel_mm'], 2)

    def test_declared_back_drivable_rack(self):
        row = self.check({**SCREW, 'self_locking': False})
        self.assertEqual(row['verdict'], 'pass', row)
        self.assertTrue(row['measure']['declared_back_drivable'])

    def test_too_stiff_to_turn(self):
        self.assertEqual(self.check({**SCREW, 'hold_force': 1000})['verdict'], 'pass')  # pushes still hold
        row = self.check({**SCREW, 'hold_force': 1000}, 'ART-15b')
        self.assertEqual(row['verdict'], 'fail', row)
        self.assertIn('too stiff to turn', row['reason'])


if __name__ == '__main__':
    unittest.main()
