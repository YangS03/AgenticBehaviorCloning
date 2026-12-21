"""Importer refusals name their fix (capability tree 1.1.5 error test points): a body with a hinge followed by
a non-parallel slide (the h2s rubik run's spring-after-hinge cube pieces) is refused with the one-joint-per-body fix,
and the same mechanism on nested carrier bodies imports."""
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

PIECE = '<geom type="box" size=".01 .01 .01" mass=".01"/>'
TOGETHER = f"""<mujoco model="piece"><worldbody><body name="core" pos="0 0 1">
  <body name="piece"><joint name="turn" type="hinge" axis="0 0 1"/><joint name="spring" type="slide" axis="1 0 0" range="-.001 .001" stiffness="500"/>{PIECE}</body>
</body></worldbody></mujoco>"""
CARRIERS = f"""<mujoco model="piece"><worldbody><body name="core" pos="0 0 1">
  <body name="carrier"><joint name="turn" type="hinge" axis="0 0 1"/><geom type="sphere" size=".001" mass=".001" contype="0" conaffinity="0"/>
    <body name="piece"><joint name="spring" type="slide" axis="1 0 0" range="-.001 .001" stiffness="500"/>{PIECE}</body></body>
</body></worldbody></mujoco>"""


class ImportRefusalFixes(unittest.TestCase):
    def add(self, xml):
        import newton
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.model import PreparedRobot
        from ars.world.robots.adapters.newton import add_model
        folder = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / 'piece.xml').write_text(xml, encoding='utf8')
        ir = parse(folder / 'piece.xml', dict(entry='piece.xml'), {})
        resolved = folder / 'resolved.xml'
        resolved.write_text(ir.native['xml'], encoding='utf8')
        builder = newton.ModelBuilder()
        instance = SimpleNamespace(name='piece', pack=str(folder / 'manifest.json'), position=(0., 0., 0.), quaternion=(0., 0., 0., 1.))
        add_model(builder, instance, PreparedRobot(ir, folder, resolved), 'mujoco')
        return builder

    def test_hinge_then_slide_on_one_body_names_the_fix(self):
        with self.assertRaises(ValueError) as caught:
            self.add(TOGETHER)
        message = str(caught.exception)
        self.assertIn('is listed after hinge joint', message)
        self.assertIn('fix: give each joint its own child body', message)

    def test_one_joint_per_carrier_body_imports(self):
        builder = self.add(CARRIERS)
        self.assertTrue(any(str(label).endswith('/spring') for label in builder.joint_label))


if __name__ == '__main__':
    unittest.main()
