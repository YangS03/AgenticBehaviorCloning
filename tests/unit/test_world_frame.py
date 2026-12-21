"""ARS world frame and environment-map convention (base.contracts.world_frame), and the OVRTX dome that must draw it.

The convention numbers are what Nyx (gs-nyx 0.1.9) draws, measured with a synthetic lat-long map; the render-level
check for every backend is tests/integration/test_env_map_convention.py."""
import importlib.util
import math
import unittest

import numpy as np

from ars.base.contracts import world_frame as wf
from ars.world.render import poses
from ars.world.render.ovrtx import stage as _stage  # noqa: F401  (joins the OVRTX sidecar, home of usd-core)

HAS_PXR = importlib.util.find_spec('pxr') is not None


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Convention(unittest.TestCase):
    def test_world_axes(self):
        self.assertEqual(wf.UP_AXIS, 'Z')
        self.assertEqual(wf.UP, (0., 0., 1.))
        self.assertEqual(wf.METRES_PER_UNIT, 1.)

    def test_basis_directions(self):
        # Blender world convention: map centre faces +X, u decreases counter-clockwise, row 0 is the zenith.
        for direction, u in (((1, 0, 0), .5), ((0, 1, 0), .25), ((-1, 0, 0), 0.), ((0, -1, 0), .75)):
            got_u, got_v = wf.env_uv(direction)
            self.assertAlmostEqual(got_u % 1., u, places=12, msg=direction)
            self.assertAlmostEqual(got_v, .5, places=12)
        self.assertAlmostEqual(wf.env_uv((0, 0, 1))[1], 0., places=12)
        self.assertAlmostEqual(wf.env_uv((0, 0, -1))[1], 1., places=12)
        self.assertAlmostEqual(wf.env_uv((1, 0, 1))[1], .25, places=12)

    def test_handedness_not_mirrored(self):
        # Turning counter-clockwise (right-hand rule about +Z) moves the lookup towards smaller u.
        for azimuth in range(0, 360, 15):
            a, b = math.radians(azimuth), math.radians(azimuth + 5)
            du = (wf.env_uv((math.cos(b), math.sin(b), 0.))[0] - wf.env_uv((math.cos(a), math.sin(a), 0.))[0]) % 1.
            self.assertAlmostEqual(du, 1. - 5. / 360., places=9)

    def test_rotation_turns_map_clockwise(self):
        # rotation_deg = 90 brings the map centre (u = 0.5) from +X to -Y; degrees, not radians.
        np.testing.assert_allclose(wf.env_direction(.5, .5, 90.), (0., -1., 0.), atol=1e-12)
        np.testing.assert_allclose(wf.env_direction(.5, .5, 0.), (1., 0., 0.), atol=1e-12)
        self.assertAlmostEqual(wf.env_uv((0, -1, 0), 90.)[0], .5, places=12)
        self.assertAlmostEqual(wf.env_uv((1, 0, 0), 135.)[0], .125, places=12)  # the demo profile's rotation

    def test_round_trip(self):
        rng = np.random.default_rng(3)
        for d in rng.normal(size=(64, 3)):
            rot = float(rng.uniform(-400., 400.))
            u, v = wf.env_uv(d, rot)
            np.testing.assert_allclose(wf.env_direction(u, v, rot), unit(d), atol=1e-9)

    def test_latlong_yaw_for_native_frames(self):
        # A renderer whose own lat-long is Z-pole, counter-clockwise, with local +X at u0, placed at Rz(yaw).
        rng = np.random.default_rng(7)
        for u0 in (0., .25, .5, .8):
            for rot in (0., 90., 135., -30., 400.):
                frame = np.array(wf.rotation_z(wf.latlong_yaw_deg(rot, u0)))
                for d in rng.normal(size=(16, 3)):
                    local = frame.T @ d
                    native_u = (u0 - math.degrees(math.atan2(local[1], local[0])) / 360.) % 1.
                    want_u, want_v = wf.env_uv(d, rot)
                    self.assertAlmostEqual((native_u - want_u + .5) % 1. - .5, 0., places=9)
                    self.assertAlmostEqual(.5 - math.degrees(math.asin(local[2] / np.linalg.norm(local))) / 180., want_v, places=9)



class CameraAndQuaternion(unittest.TestCase):
    """Camera bases and quaternion order every renderer converts with (no backend defines its own): the
    world_frame constants as applied by world.render.poses."""

    @staticmethod
    def optical(eye=(1., -2., 1.5), target=(.1, .2, .3)):
        from ars.world.render.cameras import look_at_matrix
        return look_at_matrix(eye, target)

    def test_quaternion_order(self):
        self.assertEqual(wf.QUAT_ORDER, 'xyzw')
        np.testing.assert_array_equal(poses.quat_wxyz((1., 2., 3., 4.)), (4., 1., 2., 3.))
        rows = np.arange(14, dtype=np.float32).reshape(2, 7)
        np.testing.assert_array_equal(poses.quat_wxyz(rows[:, 3:]), [[6., 3., 4., 5.], [13., 10., 11., 12.]])
        self.assertEqual(poses.quat_wxyz(rows[:, 3:]).dtype, np.float32)

    def test_back_basis(self):
        optical = self.optical()
        back = poses.optical_to_back(optical)
        np.testing.assert_array_equal(back[:3, 0], optical[:3, 0])    # right stays right
        np.testing.assert_array_equal(back[:3, 1], -optical[:3, 1])   # up = -down
        np.testing.assert_array_equal(back[:3, 2], -optical[:3, 2])   # back = -forward
        np.testing.assert_array_equal(back[:, 3], optical[:, 3])
        self.assertEqual(wf.OPTICAL_TO_BACK, (1., -1., -1.))

    def test_usd_matrix_is_the_back_basis_in_rows(self):
        for eye, target in (((1., -2., 1.5), (.1, .2, .3)), ((0., 0., 3.), (0., 0., 0.)), ((-2., 1., .2), (1., 1., .2))):
            optical = self.optical(eye, target)
            usd = poses.usd_camera_matrix(optical)
            np.testing.assert_array_equal(usd, poses.optical_to_back(optical).T)
            point = np.array([.3, -.2, -1., 1.])  # one metre in front of a USD camera (local -Z)
            np.testing.assert_allclose((point @ usd)[:3], optical[:3, :3] @ [.3, .2, 1.] + optical[:3, 3], atol=1e-12)

@unittest.skipUnless(HAS_PXR, 'usd-core (pxr) not installed')
class OvrtxDome(unittest.TestCase):
    """The authored DomeLight, read with RTX's measured lat-long (Z pole, counter-clockwise, +X at u = 0)."""

    def dome_frame(self, rotation_deg):
        from pxr import UsdGeom, UsdLux
        from ars.world.render.ovrtx import looks
        from ars.world.render.ovrtx.stage import CameraPrim, MeshPrim, author
        square = MeshPrim('shape_0', np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 1, 2]]), 0)
        camera = CameraPrim(64, 64, dict(fx=50., fy=50., cx=31.5, cy=31.5), np.eye(4))
        stage, _ = author([square], [dict(looks.DEFAULTS, base_color=(1., 1., 1.))], [], dict(hdr='/env/sky.hdr', rotation_deg=rotation_deg), [camera])
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.)
        dome = UsdLux.DomeLight(stage.GetPrimAtPath('/World/Lights/environment'))
        self.assertEqual(dome.GetTextureFormatAttr().Get(), UsdLux.Tokens.latlong)
        # USD row-vector matrix: world = local @ M, so the column-vector world_from_local is M^T.
        return np.array(UsdGeom.Xformable(dome.GetPrim()).ComputeLocalToWorldTransform(0)).T[:3, :3]

    def test_dome_draws_the_contract(self):
        from ars.world.render.ovrtx.stage import RTX_LATLONG_U_OF_PLUS_X
        rng = np.random.default_rng(11)
        for rot in (0., 90., 135., -45.):
            frame = self.dome_frame(rot)
            for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)] + list(rng.normal(size=(16, 3))):
                local = frame.T @ np.asarray(d, float)
                u = (RTX_LATLONG_U_OF_PLUS_X - math.degrees(math.atan2(local[1], local[0])) / 360.) % 1.
                v = .5 - math.degrees(math.asin(local[2] / np.linalg.norm(local))) / 180.
                want_u, want_v = wf.env_uv(d, rot)
                self.assertAlmostEqual(v, want_v, places=6, msg=(rot, d))
                if abs(want_v - .5) < .49:  # azimuth is undefined at the poles
                    self.assertAlmostEqual((u - want_u + .5) % 1. - .5, 0., places=6, msg=(rot, d))

    def test_dome_up_is_world_up(self):
        # The regression: a +90 deg X turn put RTX's (Z) pole on world -Y, i.e. the floor on a wall.
        np.testing.assert_allclose(self.dome_frame(0.) @ [0., 0., 1.], [0., 0., 1.], atol=1e-9)


if __name__ == '__main__':
    unittest.main()
