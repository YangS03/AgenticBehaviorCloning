"""A three-way blend on a branching object with a rotated rest frame."""
from types import SimpleNamespace
import unittest
from xml.etree import ElementTree as ET

import numpy as np


class ArticulatedSkin(unittest.TestCase):
    def test_rotated_branch_and_relative_weights(self):
        import mujoco
        import warp as wp
        from ars.world.assets.mjcf.skin import add_skin, bind_skins
        from ars.world.render.deformables.strip import SkinWriter

        root = ET.fromstring("""<mujoco><worldbody><body name="hub"><freejoint/>
          <geom size=".1" group="3"/>
          <body name="left" pos="-1 0 0"><joint axis="0 0 1"/><geom size=".1" group="3"/></body>
          <body name="right" pos="1 0 0" quat="0 0 0 1"><joint axis="0 0 1"/>
          <geom size=".1" group="3"/></body></body></worldbody></mujoco>""")
        vertices = [(0, 0, 0), (-1, 0, 0), (1, 0, 0), (0, 1, 0)]
        bind = {'hub': ((0, 0, 0), (1, 0, 0, 0)), 'left': ((-1, 0, 0), (1, 0, 0, 0)),
                'right': ((1, 0, 0), (0, 0, 0, 1))}
        add_skin(root, vertices, [(0, 3, 1), (0, 2, 3)],
                 [{'hub': 1, 'left': 2, 'right': 5}, {'left': 1}, {'right': 1}, {'hub': 1}], bind, rgb=(1, .5, 0))
        xml = ET.tostring(root, encoding='unicode')
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        obj = SimpleNamespace(name='band')
        asset = SimpleNamespace(ir=SimpleNamespace(native={'xml': xml}))
        labels = ['band/right', 'band/hub', 'band/left']
        skin, = bind_skins([(obj, asset)], labels)
        writer = SkinWriter(*skin[3:], 'cpu')
        output = wp.empty(4, dtype=wp.vec3, device='cpu')
        for angle in (0., np.pi/2):
            d.qpos[7:] = angle
            mujoco.mj_forward(m, d)
            poses = np.c_[d.xpos, d.xquat[:, 1:], d.xquat[:, 0]][[3, 1, 2]]
            writer.write(wp.array(poses, dtype=wp.transform, device='cpu'), output)
            expected = np.array(vertices, float)
            if angle:
                expected[0] = (.375, -.375, 0)
            np.testing.assert_allclose(output.numpy(), expected, atol=1e-6)
