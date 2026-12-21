"""Fisheye cameras without a scene: the lens model, the declarations that carry it, and the resampling of pinhole views."""
import copy
import json
import math
from pathlib import Path
import unittest

import numpy as np

from ars.base.contracts.render.camera import Camera, CameraRig
from ars.base.contracts.render.lens import fisheye, pixel, radius
from ars.base.contracts.robots.sensor import mode_intrinsics, rig_rows, validate_streams
from ars.world.render.fisheye import resample as resampling
from ars.world.render.fisheye.projection import project, unproject

ROOT = Path(__file__).resolve().parents[2]
LENS = dict(k=[.05, -.01, .002, -.0003], fov_deg=200.)


def row(**changes):
    return {**dict(id='eye', model='fisheye', width=320, height=240, intrinsics=dict(fx=90., fy=92., cx=150., cy=118.),
                   lens=copy.deepcopy(LENS), mount=dict(kind='world', position=[0., 0., 1.], quaternion=[0., 0., 0., 1.])), **changes}


def rays_of(view):
    """Unit rays (H, W, 3) of a pinhole view in the frame its pose maps to."""
    k = view['intrinsics']
    v, u = np.indices((view['height'], view['width']))
    rays = np.stack([(u - k['cx']) / k['fx'], (v - k['cy']) / k['fy'], np.ones(u.shape)], axis=-1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays @ np.asarray(view['world_from_optical'])[:3, :3].T


def smooth(rays):
    """A picture that depends on the direction alone and changes over ~10 degrees."""
    phase = rays @ np.array([[9., 2., 4.], [-3., 11., 5.], [6., -7., 8.]]).T
    return 128. + 100. * np.sin(phase)


class Lens(unittest.TestCase):
    def test_projection_follows_the_formula_and_inverts(self):
        view = Camera.from_dict(row()).view()
        theta, phi = np.meshgrid(np.radians([0., 5., 40., 80., 95., 99.9]), np.linspace(0., 2 * math.pi, 9))
        points = 2.5 * np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1).reshape(-1, 3)
        pixels, seen = project(view, points)
        self.assertTrue(seen.all())
        r = radius(theta, LENS['k'])
        np.testing.assert_allclose(pixels[:, 0], (90. * r * np.cos(phi) + 150.).ravel(), atol=1e-9)
        np.testing.assert_allclose(pixels[:, 1], (92. * r * np.sin(phi) + 118.).ravel(), atol=1e-9)
        np.testing.assert_allclose([pixel(view, p) for p in points], pixels, atol=1e-9)
        self.assertIsNone(pixel(view, (0., 0., -1.)))
        rays, inside = unproject(view, pixels)
        self.assertTrue(inside.all())
        np.testing.assert_allclose(rays, points / 2.5, atol=1e-9)
        self.assertFalse(project(view, [[0., 0., -1.]])[1].any())      # behind a 200 degree lens
        self.assertFalse(unproject(view, [[150. + 90. * radius(math.radians(100.5), LENS['k']), 118.]])[1].any())

    def test_newton_casts_the_same_rays(self):
        import warp as wp
        from newton.sensors import SensorCamera
        from ars.world.render.newton_warp.fisheye import fisheye_rays
        camera = Camera.from_dict(row())
        with wp.ScopedDevice('cpu'):
            rays = fisheye_rays(SensorCamera, camera.width, camera.height, camera.calibration(), LENS, 'cpu').numpy()[:, :, 0, 1]
        v, u = np.indices((camera.height, camera.width))
        ours, inside = unproject(camera.view(), np.stack([u.ravel(), v.ravel()], axis=-1))
        drawn = np.linalg.norm(rays, axis=-1).ravel() > 0
        self.assertLess(np.count_nonzero(drawn != inside), 4)  # float32 at the very edge
        both = drawn & inside
        np.testing.assert_allclose(rays.reshape(-1, 3)[both] * [1, -1, -1], ours[both], atol=2e-5)  # right/up/back

    def test_declarations(self):
        camera = Camera.from_dict(row())
        self.assertEqual(camera.to_dict(), row())
        self.assertEqual(camera, Camera.from_dict(camera.to_dict()))
        half = camera.view(160, 120)
        self.assertEqual(half['lens'], LENS)
        self.assertEqual(half['intrinsics'], dict(fx=45., fy=46., cx=74.75, cy=58.75))
        plain = {**row(model='pinhole')}
        del plain['lens']
        self.assertNotIn('lens', Camera.from_dict(plain).view())
        for bad in (dict(lens=dict(LENS, fov_deg=300.)), dict(lens=dict(LENS, k=[0., 0., 0.])), dict(model='pinhole'),
                    dict(lens=dict(k=[-.3, 0., 0., 0.], fov_deg=180.)), dict(model='panorama'),
                    dict(depth_model='sensor')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=[row(**bad)]))
        missing = row()
        del missing['lens']
        with self.assertRaisesRegex(ValueError, 'missing fields'):
            Camera.from_dict(missing)

    def test_sensor_stream_carries_the_lens(self):
        quantity = lambda value: dict(value=value, level='datasheet', source='test')
        stream = dict(kind='rgb', projection='fisheye', site='optical_color', lens=quantity(dict(k=[0.] * 4, fov_deg=190.)),
                      frame=quantity(dict(position=[0., 0., 0.], quaternion=[0., 0., 0., 1.])), fov_deg=quantity([180., 180.]),
                      modes=[dict(width=400, height=400, level='datasheet', source='test')])
        validate_streams(dict(color=stream))
        k = mode_intrinsics(stream['modes'][0], stream)
        self.assertAlmostEqual(k['fx'] * math.pi / 2, 200.)  # the picture's half width is 90 degrees
        spec = dict(schema='ars.sensor-spec.v1', id='eye', pack='content/robots/sensors/eye', kind='sensor.camera.rgb.fisheye',
                    body=dict(mass_kg=quantity(.05)), mount=dict(site='mount'), default_stream='color', streams=dict(color=stream))
        camera = Camera.from_dict(rig_rows(spec, robot='arm', binding='wrist', render=[200, 200])[0])
        self.assertEqual(camera.view()['lens'], dict(k=[0.] * 4, fov_deg=190.))
        with self.assertRaisesRegex(ValueError, 'colour only'):
            validate_streams(dict(depth=dict(stream, kind='depth', site='optical_depth')))


    def test_library_camera_declares_its_calibration(self):
        spec = json.loads((ROOT / 'content/robots/sensors/gopro-hero9-max-lens-mod/sensor.json').read_text(encoding='utf-8'))
        camera = Camera.from_dict(rig_rows(spec, robot='arm', binding='wrist')[0])
        full = spec['streams']['color']['modes'][1]
        half, whole = (project(view, np.array([[.8, -.3, .5]]))[0][0] for view in (
            camera.view(), dict(width=full['width'], height=full['height'], intrinsics=full['intrinsics'], lens=camera.view()['lens'])))
        np.testing.assert_allclose((whole + .5) / 2 - .5, half, atol=1e-9)
        self.assertTrue(project(camera.view(), np.array([[math.tan(math.radians(77.)), 0., 1.]]))[1].all())


class Resampling(unittest.TestCase):
    def draw(self, view):
        pose = np.eye(4)
        pose[:3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
        view = dict(view, world_from_optical=pose, near_m=.01, options={})
        shapes = []

        def draw(views):
            shapes.extend((v['width'], v['height']) for v in views)
            self.assertFalse(any('lens' in v for v in views))
            return [dict(color=np.round(smooth(rays_of(v))).astype(np.uint8)) for v in views]
        image = resampling.Lenses(lambda: 'cpu').render(draw, [view], {'color'})[0]['color']
        v, u = np.indices((view['height'], view['width']))
        rays, inside = unproject(view, np.stack([u.ravel(), v.ravel()], axis=-1))
        return image.reshape(-1, 3).astype(float), smooth(rays @ pose[:3, :3].T), inside, shapes

    def test_directions_and_seams(self):
        """A picture of directions alone comes out as the lens sees it, across every border between the views."""
        for fov, views in ((70., 1), (130., 5), (200., 5), (240., 5)):
            with self.subTest(fov=fov):
                size, k = 500, [.02, -.004, 0., 0.]
                f = 240. / radius(math.radians(fov) / 2, k)
                view = dict(width=size, height=size, intrinsics=dict(fx=f, fy=f, cx=255., cy=248.), lens=fisheye(dict(k=k, fov_deg=fov)))
                got, want, inside, shapes = self.draw(view)
                self.assertEqual(len(shapes), views)
                v, u = np.indices((size, size))
                from_axis = np.hypot(u - 255., v - 248.).ravel()
                core = from_axis < 238.
                self.assertLess(np.abs(got - want)[core].max(), 2.5)
                self.assertTrue((got[from_axis > 242.] == 0).all())
                self.assertLess(sum(w * h for w, h in shapes), 6 * size * size)

    def test_other_outputs_are_refused_and_pinholes_pass_through(self):
        lenses = resampling.Lenses(lambda: 'cpu')
        plain, frames = dict(width=4, height=4), [dict(color=np.zeros((4, 4, 3)))]
        self.assertIs(lenses.render(lambda views: frames, [plain], {'color', 'depth_z'}), frames)
        with self.assertRaisesRegex(ValueError, 'FISHEYE_COLOR_ONLY.*depth_z'):
            lenses.render(None, [dict(plain, lens=LENS)], {'color', 'depth_z'})


if __name__ == '__main__':
    unittest.main()
