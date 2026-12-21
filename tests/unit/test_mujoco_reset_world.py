"""MuJoCo free-joint, quaternion and contact-geometry conventions for generated reset rows."""
import unittest
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ars.app.learning.init_state import grasps
from ars.app.learning.init_state.mujoco_reset_world import MujocoResetGeometry


class MujocoGeometry(unittest.TestCase):
    def test_collision_and_placement(self):
        model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><freejoint/>
          <geom type="box" size=".01 .02 .03" pos="0 0 .04"/>
          <geom type="sphere" size=".3" contype="0" conaffinity="0"/>
        </body></worldbody></mujoco>""")
        world = MujocoResetGeometry(model)
        shapes = world.body_geometry(0)
        self.assertEqual(len(shapes), 1)
        hull, = grasps.hulls(shapes)
        np.testing.assert_allclose(hull.points.min(axis=0), [-.01, -.02, .01])
        d = mujoco.MjData(model)
        rot = Rotation.from_euler('xyz', [.31, -.42, .83])
        world.place(d.qpos, 0, [.51, -.23, .17], rot)
        mujoco.mj_forward(model, d)
        poses = world.family_poses(np.column_stack([d.xpos[1:], d.xquat[1:]]))
        np.testing.assert_allclose(poses[0], [.51, -.23, .17, *rot.as_quat()])

    def test_free_tie_moves_every_vertex_without_straining_the_strap(self):
        if __package__:
            from .tie_support import DATASET, tie_module
        else:
            from tie_support import DATASET, tie_module
        if not (DATASET / 'derived/robot').exists():
            self.skipTest('requires the bimanual robot model')
        from types import SimpleNamespace
        mod = tie_module('backend')
        m, d, info, _ = mod.build_model()
        geom = mod.FlexTieBackend.reset_geometry(SimpleNamespace(m=m, info=info))
        head = int(info['tie_body'])
        pos, points = d.xpos[head].copy(), d.flexvert_xpos.copy()
        original = Rotation.from_quat(d.xquat[head][[1, 2, 3, 0]])
        shift = np.array([.021, -.012, .035])
        turn = Rotation.from_euler('xyz', [.36, -.47, .11])
        geom.place(d.qpos, head - 1, pos + shift, turn * original)
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.flexvert_xpos, pos + shift + turn.apply(points - pos), atol=1e-10)
