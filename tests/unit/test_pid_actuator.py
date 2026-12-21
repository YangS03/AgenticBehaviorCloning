"""MuJoCo 4 PID actuators in robot packs: import, gains, refusals, the Newton source and the activation slots."""
from pathlib import Path
from types import SimpleNamespace
import os, tempfile, unittest

import mujoco

from ars.world.physics.core.execution.execution import activation_slots
from ars.world.robots.actuators.pid import newton_source, parameters
from ars.world.robots.description import _actuator_line, model_summary
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.parts.facets import actuation
from ars.base.contracts.physics.seam import UnsupportedPhysics
from ars.world.robots.validation import require_dynamics

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / 'examples/mechanics/mujoco4-pid/rig/model.xml'
BODY = '<worldbody><body name="arm"><joint name="hinge"/><geom type="capsule" size=".02 .1" mass="1"/></body></worldbody>'


class PIDImport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.addCleanup(self.tmp.cleanup)

    def prepare(self, actuator):
        xml = f'<mujoco>{BODY}<actuator>{actuator}</actuator></mujoco>'
        path = Path(self.tmp.name) / 'input.xml'
        path.write_text(xml)
        ir = parse(path, dict(entry='fixture/input.xml', authored_xml={'fixture/input.xml': xml}), dict(home='default'), ())
        return mujoco.MjModel.from_xml_path(str(path)), ir

    def test_gains_and_states(self):
        model, ir = self.prepare('<pid name="p" joint="hinge" kp="50" kv="2" ki="20" imax="1" slewmax="3" input="pos"/>')
        require_dynamics(ir, 'mujoco')
        row = ir.actuators[0]['pid']
        self.assertEqual(row, parameters(model, 0))
        self.assertEqual(row, dict(input='pos', kp=50., kv=2., ki=20., imax=1., slewmax=3., states=['slew', 'integral']))
        self.assertEqual(actuation(ir), ['pid'])
        summary = model_summary(ir, SimpleNamespace(attachments=()))['actuators'][0]
        self.assertEqual((summary['kind'], summary['pid']), ('pid', row))
        self.assertEqual(_actuator_line(summary), 'p pid hinge pos kp50 kv2 ki20 imax1 slewmax3')

    def test_stateless_pid(self):
        model, ir = self.prepare('<pid name="p" joint="hinge" kp="50" kv="2" input="vel"/>')
        self.assertEqual(ir.actuators[0]['pid']['states'], [])
        self.assertEqual((ir.actuators[0]['pid']['input'], model.na), ('vel', 0))

    def test_combined_input_refused(self):
        for inputs in ('', 'input="pos vel"', 'input="pos ff"'):
            with self.subTest(inputs=inputs), self.assertRaises(UnsupportedPhysics) as caught:
                self.prepare(f'<pid name="p" joint="hinge" kp="50" ki="1" {inputs}/>')
            self.assertEqual(caught.exception.features, ('pid_input',))

    def test_newton_source(self):
        xml = ('<actuator><general name="p" joint="j" dyntype="pid" gaintype="pid" biastype="affine" input="pos"/>'
               '<general name="f" joint="j" dyntype="filter"/></actuator>')
        self.assertEqual(newton_source(xml), '<actuator><general name="p" joint="j" biastype="affine"/>'
                                             '<general name="f" joint="j" dyntype="filter"/></actuator>')

    def test_activation_slots(self):
        model = mujoco.MjModel.from_xml_path(str(EXAMPLE))
        setpoint, zero = activation_slots(model)
        p = model.actuator('pid').id
        self.assertEqual((setpoint[p], zero[p]), (model.actuator_actadr[p], model.actuator_actadr[p] + 1))
        self.assertEqual((setpoint[model.actuator('servo').id], zero[model.actuator('servo').id]), (-1, -1))
        spec = f'<mujoco>{BODY}<actuator><position joint="hinge" kp="5" timeconst=".1"/><pid joint="hinge" kp="5" ki="2" input="pos"/></actuator></mujoco>'
        setpoint, zero = activation_slots(mujoco.MjModel.from_xml_string(spec))
        self.assertEqual((list(setpoint), list(zero)), ([0, -1], [-1, 1]))   # filter: its input; PID without slew: integral only


if __name__ == '__main__':
    unittest.main()
