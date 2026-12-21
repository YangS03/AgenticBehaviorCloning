"""MuJoCo 4 DC motors in robot packs: import, datasheet rating, refusals and the gravity torque check's limit."""
from pathlib import Path
from types import SimpleNamespace
import os, tempfile, unittest

import mujoco

from ars.world.robots.adapters.newton import add_model
from ars.world.robots.actuators.dc_motor import rating
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.model import PreparedRobot
from ars.world.robots.parts.checks import _joint_torque_limits
from ars.world.robots.parts.facets import actuation
from ars.base.contracts.physics.seam import UnsupportedPhysics
from ars.world.robots.validation import require_dynamics

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/mechanics/mujoco4-dc-motor/rig/model.xml'
BODY = '<worldbody><body name="wheel"><joint name="axle"/><geom type="cylinder" size=".05 .01" mass=".5"/></body></worldbody>'
# maxon RE 40 148877, 24 V winding: Kt 30.2 mNm/A, speed constant 317 rpm/V, 0.317 ohm, stall torque 2280 mNm,
# no-load speed 7580 rpm (catalogue; the no-load speed includes bearing and brush friction).
RE40 = 'motorconst="0.0302 0.030124" resistance="0.317"'


class DCMotorImport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(self.tmp.cleanup)

    def prepare(self, actuator, overlays=()):
        xml = f'<mujoco>{BODY}<actuator>{actuator}</actuator></mujoco>'
        path = Path(self.tmp.name) / 'input.xml'
        path.write_text(xml)
        ir = parse(path, dict(entry='fixture/input.xml', authored_xml={'fixture/input.xml': xml}), dict(home='default'), overlays)
        return mujoco.MjModel.from_xml_path(str(path)), PreparedRobot(ir, Path(self.tmp.name), path)

    def test_datasheet_voltage_motor(self):
        model, robot = self.prepare(f'<dcmotor name="m" joint="axle" {RE40} ctrlrange="-24 24"/>')
        require_dynamics(robot.ir, 'mujoco')
        row = robot.ir.actuators[0]['dc_motor']
        self.assertEqual(row, rating(model, 0))
        self.assertEqual(row['input'], 'voltage')
        self.assertAlmostEqual(row['stall_torque_Nm'], 2.28, delta=.01)                      # datasheet 2280 mNm
        self.assertAlmostEqual(row['joint_no_load_speed'] * 30 / 3.141592653589793, 7580, delta=.01 * 7580)
        self.assertIsNone(row['saturation_torque_Nm'])
        self.assertEqual(actuation(robot.ir), ['dc_motor'])

    def test_example_geared_motor(self):
        model = mujoco.MjModel.from_xml_path(str(EXAMPLE))
        dc = rating(model, model.actuator('dc').id)
        k = (.0302 * .030124) ** .5
        self.assertEqual((dc['input'], dc['gear'], dc['supply_voltage_V']), ('pos', 43., 24.))
        self.assertAlmostEqual(dc['saturation_torque_Nm'], 10 * k, places=6)                # 10 A current limit
        self.assertAlmostEqual(dc['joint_torque_limit'], 43 * 10 * k, places=5)
        # The torque check rates the DC motor by its joint stall torque; the unlimited servo has no rating.
        self.assertEqual([(model.actuator(a).name, round(limit, 5)) for a, limit in _joint_torque_limits(model)],
                         [('dc', round(43 * 10 * k, 5))])

    def test_other_actuators_unchanged(self):
        model, robot = self.prepare('<motor name="m" joint="axle" forcerange="-2 2"/><position name="p" joint="axle" kp="10"/>')
        self.assertTrue(all('dc_motor' not in a for a in robot.ir.actuators))
        self.assertEqual(list(_joint_torque_limits(model)), [(0, 2.)])

    def refused(self, actuator, feature):
        model, robot = self.prepare(actuator)
        with self.assertRaises(UnsupportedPhysics) as caught:
            require_dynamics(robot.ir, 'mujoco')
        self.assertEqual(caught.exception.features, (feature,))
        with self.assertRaisesRegex(ValueError, feature):  # before any builder access
            add_model(object(), SimpleNamespace(), robot, 'mujoco')

    def test_refusals(self):
        for inputs in ('ff', 'none', 'pos vel', 'vel voltage'):
            with self.subTest(inputs=inputs), self.assertRaises(UnsupportedPhysics) as caught:
                self.prepare(f'<dcmotor name="m" joint="axle" {RE40} input="{inputs}"/>')
            self.assertEqual(caught.exception.features, ('dc_motor_input',))
        for state in ('inductance="0.0000823"', 'thermal="1.95 0 41.6 .0039 25 25"', 'lugre="1 .01 .002 .003 .1"',
                      'input="pos" controller="1 .1 0 0 1 24"'):
            with self.subTest(state=state):
                self.refused(f'<dcmotor name="m" joint="axle" {RE40} {state}/>', 'stateful_dc_motor')

    def test_overrides(self):
        motor = f'<dcmotor name="m" joint="axle" {RE40}/>'
        with self.assertRaisesRegex(ValueError, 'electrical constants'):
            self.prepare(motor, [dict(kind='actuator', name='m', field='gainprm', value=[1, 0, 0], reason='test')])
        _, robot = self.prepare(motor, [dict(kind='actuator', name='m', field='ctrlrange', value=[-12, 12], reason='test')])
        self.assertEqual(robot.ir.actuators[0]['dc_motor']['supply_voltage_V'], 12.)


if __name__ == '__main__':
    unittest.main()
