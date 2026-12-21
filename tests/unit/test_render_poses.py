"""The shared per-shape world pose kernel (world.render.poses) that Nyx and OVRTX write their device buffers with.

Runs on the Warp CPU device: both output layouts against a float64 reference, against each other, and the
quaternion order against base.contracts.world_frame."""
import importlib.util
import math
import unittest

import numpy as np

from ars.world.render.poses import quat_wxyz

HAS_WARP = importlib.util.find_spec('warp') is not None


def quat(axis, angle):
    axis = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    return np.append(axis * math.sin(angle / 2), math.cos(angle / 2))


def matrix(pose):
    from ars.world.render.cameras import pose_matrix
    return pose_matrix(pose[:3], pose[3:])


@unittest.skipUnless(HAS_WARP, 'warp not installed')
class ShapeWorldPoses(unittest.TestCase):
    def setUp(self):
        import warp as wp
        wp.init()
        self.wp = wp
        self.bodies = np.array([np.append([1., 2., 3.], quat((0., 0., 1.), math.pi / 2)),
                                np.append([-.4, .1, .9], quat((1., 2., -.5), .7))], dtype=np.float32)
        self.local = np.array([np.append([.5, 0., 0.], quat((1., 0., 0.), math.pi / 2)),
                               np.append([0., 0., 1.], (0., 0., 0., 1.)),
                               np.append([.1, -.2, .05], quat((.3, -1., .2), -1.1)),
                               np.append([2., 1., 0.], quat((0., 1., 0.), .4))], dtype=np.float32)
        self.body_ids = np.array([0, -1, 1, 1], dtype=np.int32)
        self.ids = np.array([2, 0, 1], dtype=np.int32)  # a subset, out of shape order

    def arrays(self):
        wp = self.wp
        return (wp.array(self.ids, dtype=wp.int32, device='cpu'), wp.array(self.body_ids, dtype=wp.int32, device='cpu'),
                wp.array(self.local, dtype=wp.transform, device='cpu'), wp.array(self.bodies, dtype=wp.transform, device='cpu'))

    def expected(self):
        out = []
        for shape in self.ids:
            world = matrix(self.local[shape].astype(np.float64))
            body = self.body_ids[shape]
            if body >= 0:
                world = matrix(self.bodies[body].astype(np.float64)) @ world
            out.append(world)
        return np.array(out)

    def test_pos_wxyz(self):
        from ars.world.render.poses import shape_world_poses
        wp = self.wp
        n = len(self.ids)
        pos, rot = wp.zeros(n, dtype=wp.vec3, device='cpu'), wp.zeros(n, dtype=wp.vec4, device='cpu')
        shape_world_poses(*self.arrays(), (pos, rot), 'pos_wxyz')
        pos, rot = pos.numpy(), rot.numpy()
        expected = self.expected()
        np.testing.assert_allclose(pos, expected[:, :3, 3], atol=1e-5)
        got = np.array([matrix(np.append(p, r[[1, 2, 3, 0]]).astype(np.float64)) for p, r in zip(pos, rot)])  # back to xyzw
        np.testing.assert_allclose(got[:, :3, :3], expected[:, :3, :3], atol=1e-5)
        # A world-fixed shape keeps its local pose: the quaternion is only reordered, scalar first.
        fixed = list(self.ids).index(1)
        np.testing.assert_array_equal(rot[fixed], quat_wxyz(self.local[1, 3:]))
        np.testing.assert_array_equal(pos[fixed], self.local[1, :3])

    def test_usd_mat44d_matches_pos_wxyz(self):
        from ars.world.render.poses import shape_world_poses
        wp = self.wp
        n = len(self.ids)
        mats = wp.zeros(n, dtype=wp.mat44d, device='cpu')
        pos, rot = wp.zeros(n, dtype=wp.vec3, device='cpu'), wp.zeros(n, dtype=wp.vec4, device='cpu')
        shape_world_poses(*self.arrays(), mats, 'usd_mat44d')
        shape_world_poses(*self.arrays(), (pos, rot), 'pos_wxyz')
        usd = mats.numpy()
        np.testing.assert_allclose(np.transpose(usd, (0, 2, 1)), self.expected(), atol=1e-5)  # row-vector layout
        np.testing.assert_array_equal(usd[:, 3, :3], pos.numpy().astype(np.float64))
        np.testing.assert_array_equal(usd[:, :3, 3], 0.)
        np.testing.assert_array_equal(usd[:, 3, 3], 1.)

    def test_unknown_format(self):
        from ars.world.render.poses import shape_world_poses
        with self.assertRaises(ValueError):
            shape_world_poses(*self.arrays(), None, 'pos_xyzw')


if __name__ == '__main__':
    unittest.main()
