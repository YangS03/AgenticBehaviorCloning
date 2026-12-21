"""Reject actual MuJoCo history that the Newton adapter cannot preserve."""
from pathlib import Path
from types import SimpleNamespace
import os, tempfile, unittest
import mujoco
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.model import PreparedRobot
from ars.world.robots.validation import require_dynamics
from ars.world.robots.adapters.newton import add_model

BODY='<worldbody><body name="body"><joint name="hinge"/><geom type="sphere" size="0.1"/><site name="site"/></body></worldbody>'

class HistoryGuard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'))
        self.root=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def prepare(self, prefix='', actuator='', sensor='', include=''):
        xml='<mujoco>'+prefix+BODY+actuator+sensor+include+'</mujoco>'
        p=self.root/'input.xml';p.write_text(xml)
        compiled=mujoco.MjModel.from_xml_path(str(p))
        ir=parse(p,dict(entry='fixture/input.xml',authored_xml={'fixture/input.xml':xml}),dict(home='default'))
        return compiled,PreparedRobot(ir,self.root,p)

    def reject_history(self, prepared):
        compiled,robot=prepared
        self.assertGreater(compiled.nhistory,0)
        self.assertIn('history_state',[r['feature'] for r in robot.ir.capabilities if r['newton']=='UNSUPPORTED'])
        with self.assertRaisesRegex(ValueError,'history_state'):
            require_dynamics(robot.ir,'mujoco')
        # An inert sentinel proves rejection happens before any builder access.
        with self.assertRaisesRegex(ValueError,'history_state'):
            add_model(object(),SimpleNamespace(),robot,'mujoco')

    def test_direct_actuator_delay(self):
        self.reject_history(self.prepare(actuator='<actuator><position name="drive" joint="hinge" delay="0.01" nsample="4"/></actuator>'))

    def test_history_with_zero_delay(self):
        self.reject_history(self.prepare(actuator='<actuator><position name="drive" joint="hinge" nsample="4"/></actuator>'))

    def test_default_inheritance(self):
        self.reject_history(self.prepare(prefix='<default><position delay="0.01" nsample="4"/></default>',
            actuator='<actuator><position name="drive" joint="hinge"/></actuator>'))

    def test_included_actuator(self):
        (self.root/'drive.xml').write_text('<mujoco><actuator><position name="drive" joint="hinge" delay="0.01" nsample="4"/></actuator></mujoco>')
        self.reject_history(self.prepare(include='<include file="drive.xml"/>'))

    def test_sensor_history(self):
        self.reject_history(self.prepare(sensor='<sensor><accelerometer name="accel" site="site" delay="0.01" nsample="3"/></sensor>'))

    def test_ordinary_stateless_model_is_retained(self):
        compiled,robot=self.prepare(actuator='<actuator><position name="drive" joint="hinge"/></actuator>')
        self.assertEqual(compiled.nhistory,0)
        self.assertEqual(compiled.na,0)
        require_dynamics(robot.ir,'mujoco')

    def test_activation_remains_blocked(self):
        compiled,robot=self.prepare(actuator='<actuator><general name="drive" joint="hinge" dyntype="filter" dynprm="0.01"/></actuator>')
        self.assertGreater(compiled.na,0)
        with self.assertRaisesRegex(ValueError,'stateful_actuator'):
            require_dynamics(robot.ir,'mujoco')

if __name__=='__main__':unittest.main(verbosity=2)
