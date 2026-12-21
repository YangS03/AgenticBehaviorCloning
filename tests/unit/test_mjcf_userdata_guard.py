"""Nonempty user state must survive import or be rejected before model assembly."""
from pathlib import Path
from types import SimpleNamespace
import os,tempfile,unittest
import mujoco
from ars.world.robots.importers.mjcf import parse
from ars.world.robots.model import PreparedRobot
from ars.world.robots.validation import require_dynamics
from ars.world.robots.adapters.newton import add_model

BODY='<worldbody><body name="body"><joint name="hinge"/><geom type="sphere" size="0.1"/></body></worldbody>'

class UserdataGuard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=os.environ.get('ARS_TEST_TMP'));self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def prepare(self,size='',include=False):
        if include:
            (self.root/'size.xml').write_text('<mujoco>'+size+'</mujoco>')
            size='<include file="size.xml"/>'
        xml='<mujoco>'+size+BODY+'</mujoco>';p=self.root/'input.xml';p.write_text(xml)
        model=mujoco.MjModel.from_xml_path(str(p))
        ir=parse(p,dict(entry='fixture/input.xml',authored_xml={'fixture/input.xml':xml}),dict(home='default'))
        return model,PreparedRobot(ir,self.root,p)

    def reject(self,include=False):
        model,robot=self.prepare('<size nuserdata="4"/>',include)
        self.assertEqual(model.nuserdata,4)
        with self.assertRaisesRegex(ValueError,'userdata_state'):require_dynamics(robot.ir,'mujoco')
        with self.assertRaisesRegex(ValueError,'userdata_state'):add_model(object(),SimpleNamespace(),robot,'mujoco')

    def test_direct_userdata(self):self.reject()
    def test_included_userdata(self):self.reject(True)
    def test_explicit_zero(self):
        model,robot=self.prepare('<size nuserdata="0"/>');self.assertEqual(model.nuserdata,0);require_dynamics(robot.ir,'mujoco')
    def test_default_zero(self):
        model,robot=self.prepare();self.assertEqual(model.nuserdata,0);require_dynamics(robot.ir,'mujoco')

if __name__=='__main__':unittest.main(verbosity=2)
