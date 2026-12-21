"""Primitives fitted to a mesh (``<geom type="capsule" mesh=...>``) reach Newton as MuJoCo compiled them."""
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

XML = """<mujoco model="fit">
  <asset><mesh name="bar" file="bar.obj"/></asset>
  <worldbody>
    <body name="link" pos="0 0 1">
      <freejoint name="free"/>
      <geom name="shown" type="mesh" mesh="bar" contype="0" conaffinity="0" group="2"/>
      <geom name="capsule" type="capsule" mesh="bar" group="3"/>
      <geom name="cylinder" type="cylinder" mesh="bar" group="3"/>
      <geom name="box" type="box" mesh="bar" group="3"/>
    </body>
  </worldbody>
</mujoco>
"""


def bar_obj():
    """A 0.2 x 0.04 x 0.03 m bar tilted off every axis and off the body origin."""
    corners = np.array([[x, y, z] for x in (-.1, .1) for y in (-.02, .02) for z in (-.015, .015)])
    corners = Rotation.from_euler('zxy', (35, 50, -20), degrees=True).apply(corners) + (.03, -.01, .02)
    faces = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    lines = [f'v {x:.9f} {y:.9f} {z:.9f}' for x, y, z in corners]
    lines += [f'f {a} {b} {c}\nf {a} {c} {d}' for a, b, c, d in faces]
    return '\n'.join(lines) + '\n'


class FittedPrimitives(unittest.TestCase):
    def test_newton_gets_the_compiled_fit(self):
        import mujoco
        import newton
        from ars.world.robots.importers.mjcf import parse
        from ars.world.robots.model import PreparedRobot
        from ars.world.robots.adapters.newton import add_model
        folder = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP')))
        self.addCleanup(shutil.rmtree, folder, True)
        (folder / 'fit.xml').write_text(XML, encoding='utf8')
        (folder / 'bar.obj').write_text(bar_obj(), encoding='utf8')
        compiled = mujoco.MjModel.from_xml_path(str(folder / 'fit.xml'))
        ir = parse(folder / 'fit.xml', dict(entry='fit.xml'), dict(home='default'))
        resolved = folder / 'resolved.xml'
        resolved.write_text(ir.native['xml'], encoding='utf8')
        # the resolved model compiles to the same geoms, with no mesh left on the primitives
        again = mujoco.MjModel.from_xml_path(str(resolved))
        for field in ('geom_type', 'geom_size', 'geom_pos', 'geom_quat'):
            np.testing.assert_allclose(getattr(again, field), getattr(compiled, field), atol=1e-9, err_msg=field)
        self.assertEqual(ir.native['xml'].count('mesh="bar"'), 1)
        builder = newton.ModelBuilder()
        instance = SimpleNamespace(name='fit', pack=str(folder / 'manifest.json'), position=(0., 0., 0.), quaternion=(0., 0., 0., 1.))
        add_model(builder, instance, PreparedRobot(ir, folder, resolved), 'mujoco')
        kinds = {'capsule': newton.GeoType.CAPSULE, 'cylinder': newton.GeoType.CYLINDER, 'box': newton.GeoType.BOX}
        for name, kind in kinds.items():
            g = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_GEOM, name)
            (shape,) = [s for s in range(builder.shape_count) if builder.shape_label[s].endswith('/' + name)]
            self.assertEqual(int(builder.shape_type[shape]), int(kind), name)
            transform = np.asarray(builder.shape_transform[shape], dtype=float)
            w, x, y, z = compiled.geom_quat[g]
            # same frame: position, rotation (for every axis, which the box needs) and size
            np.testing.assert_allclose(transform[:3], compiled.geom_pos[g], atol=1e-6, err_msg=name)
            delta = Rotation.from_quat(transform[3:7]).inv() * Rotation.from_quat((x, y, z, w))
            self.assertLess(np.degrees(delta.magnitude()), .01, name)
            width = {'capsule': 2, 'cylinder': 2, 'box': 3}[name]
            np.testing.assert_allclose(np.asarray(builder.shape_scale[shape], dtype=float)[:width],
                                       compiled.geom_size[g][:width], atol=1e-7, err_msg=name)


if __name__ == '__main__':
    unittest.main()
