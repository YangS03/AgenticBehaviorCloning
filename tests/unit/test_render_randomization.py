"""Render randomisation of RL camera images: the task.randomization.render contract, the image operations, pose
helpers, the look-at sampler, the .hdr reader and the image delay ring (CPU torch; no renderer)."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ars.base.contracts.learning.render_randomization import validate
from ars.app.learning.render_randomization import image as ops
from ars.app.learning.render_randomization.scene import (_hsv_jitter, directory_textures, kelvin_rgb,
                                                           procedural_textures)
from ars.app.learning.render_randomization.viewpoint import (LookAtSampler, quat_from_matrix, quat_from_rpy,
                                                             quat_rotate)


def _pil_jpeg(image, quality):
    import io
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray((image.permute(1, 2, 0).numpy() * 255 + .5).astype(np.uint8)).save(buffer, 'JPEG', quality=quality,
                                                                                        subsampling=2)
    buffer.seek(0)
    return Image.open(buffer).convert('RGB')


def generator(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


class Contract(unittest.TestCase):
    def test_groups_get_defaults(self):
        out = validate({'image': {'noise_std': [0, .02]}, 'lighting': {'groups': 4},
                        'cameras': {'wrist': {'position_m': .005}}, 'latency': {'image_age_steps': [0, 1]}})
        self.assertEqual(out['image']['exposure'], [1., 1.])
        self.assertEqual(out['image']['jpeg']['probability'], 0.)
        self.assertEqual(out['lighting']['groups'], 4)
        self.assertEqual(out['lighting']['redraw_steps'], 100)
        self.assertEqual(out['cameras']['wrist'], {'position_m': .005, 'rotation_deg': 0., 'focal_scale': 0.,
                                                   'principal_px': 0.})
        self.assertEqual(validate({}), {})

    def test_refusals(self):
        look = {'target': {'body': 'board'}, 'distance_m': [.5, 1.], 'elevation_deg': [20, 60], 'fov_deg': [58, 90]}
        for bad in ({'unknown': {}},
                    {'cameras': {'top': {'look_at': look, 'position_m': .01}}},   # look_at draws the whole pose
                    {'cameras': {'top': {'look_at': {**look, 'fov_deg': [2, 90]}}}},
                    {'colors': [{'shapes': ['*'], 'palette': [[1, 2, 0]]}]},
                    {'colors': [{'shapes': ['*'], 'palette': [[1, 0, 0]], 'hsv_jitter': .7}]},
                    {'latency': {'image_age_steps': [2, 1]}},
                    {'background': {'environments': []}},
                    {'cameras': {'top': {'look_at': {**look, 'keep_out': {'body': 'robot', 'radius_m': .5}}}}},  # no points
                    {'cameras': {'top': {'look_at': {**look, 'occlusion': {'bodies': ['robot/*'], 'radius_m': .05}}}}},
                    {'cameras': {'top': {'look_at': {**look, 'keep_in_view': {'points_m': [[0, 0, 0]]},
                                                     'occlusion': {'bodies': ['r*'], 'radius_m': .05,
                                                                   'max_fraction': 1.5}}}}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate(bad)
        out = validate({'cameras': {'top': {'look_at': look}},
                        'colors': [{'shapes': ['*'], 'palette': [[1, 0, 0]], 'hsv_jitter': [.02, .08, .08]}]})
        self.assertEqual(out['cameras']['top']['look_at']['candidates'], 32)
        self.assertIsNone(out['cameras']['top']['look_at']['keep_out'])
        self.assertIsNone(out['cameras']['top']['look_at']['occlusion'])
        self.assertEqual(out['colors'][0]['hsv_jitter'], [.02, .08, .08])

    def test_rl_task_camera_rows(self):
        from ars.base.contracts.learning.rl_task import _cameras
        row = {'id': 'top', 'model': 'pinhole', 'width': 848, 'height': 480,
               'intrinsics': {'fx': 400., 'fy': 400., 'cx': 424., 'cy': 240.},
               'mount': {'kind': 'world', 'position': [0, 0, 1], 'quaternion': [1, 0, 0, 0]}, 'size': [224, 126]}
        self.assertEqual(_cameras([row])[0]['size'], [224, 126])
        for bad in ([], [row, row], [{**row, 'size': [0, 126]}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _cameras(bad)


def _packed(images):
    """Warp (worlds, H, W) packed RGBA uint32 (r in the low byte) of float ``images`` (worlds, 3, H, W) in [0, 1]."""
    import warp as wp
    rgb = (images.permute(0, 2, 3, 1) * 255 + .5).to(torch.int64)
    packed = rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16) | (255 << 24)
    return wp.array(packed.numpy().astype(np.uint32), dtype=wp.uint32, device='cpu')


class ImageOps(unittest.TestCase):
    def setUp(self):
        self.images = torch.rand((3, 3, 32, 48), generator=generator())
        self.uint8 = (self.images.permute(0, 2, 3, 1) * 255 + .5).to(torch.uint8)

    def sensor(self, image, mask=(True, True, True)):
        sensor = ops.SensorModel(validate({'image': image})['image'], 3, generator(1), 'cpu')
        sensor.reset_where(torch.tensor(mask))
        return sensor

    def test_neutral_sensor_and_lossless_jpeg(self):
        torch.testing.assert_close(self.sensor({})(_packed(self.images)), self.uint8)
        gray = self.images[:, :1].expand_as(self.images)   # no chroma: only the 8x8 DCT path, lossless at quality 100
        self.assertLess(float((ops.jpeg(gray, torch.full((3,), 100.)) - gray).abs().max()), 3 / 255)

    def test_effects(self):
        x = _packed(self.images)
        blurred = self.sensor({'defocus_sigma_px': [1.5, 1.5]})(x).float()
        self.assertLess(float(blurred.std()), float(self.uint8.float().std()) * .6)
        streaked = self.sensor({'motion_blur': {'exposure_s': [1., 1.], 'max_px': 6.}})(x, torch.tensor([[6., 0.]] * 3))
        self.assertLess(float(streaked.float().diff(dim=2).abs().mean()), float(self.uint8.float().diff(dim=2).abs().mean()))
        torch.testing.assert_close(self.sensor({'motion_blur': {'exposure_s': [1., 1.]}})(x, torch.zeros(3, 2)), self.uint8)
        dark = self.sensor({'exposure': [.5, .5]})(x).float()   # exposure scales linear light
        linear = torch.where(self.images <= .04045, self.images / 12.92, ((self.images + .055) / 1.055) ** 2.4) * .5
        encoded = torch.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
        torch.testing.assert_close(dark, (encoded.permute(0, 2, 3, 1) * 255).round(), atol=1., rtol=0)
        flat = self.sensor({'saturation': [0., 0.]})(x)
        self.assertLessEqual(int((flat[..., 0].int() - flat[..., 2].int()).abs().max()), 1)
        smooth = torch.nn.functional.avg_pool2d(self.images, 5, 1, 2, count_include_pad=False)
        for quality in (10., 50., 90.):   # agrees with a real encoder (PIL, 4:2:0) at the same quality
            ours = ops.jpeg(smooth, torch.full((3,), quality))
            reference = torch.stack([torch.from_numpy(np.asarray(_pil_jpeg(image, int(quality))) / 255.).permute(2, 0, 1)
                                     for image in smooth]).float()
            self.assertLess(float((ours - reference).abs().mean()), .015)
            error, reference_error = ((ours - smooth).abs().mean(), (reference - smooth).abs().mean())
            self.assertLess(abs(float(error / reference_error) - 1.), .25)

    def test_sensor_model_draws_per_world(self):
        sensor = self.sensor({'exposure': [.5, 1.5], 'white_balance': .1, 'grayscale_probability': 1.},
                             mask=(True, True, False))
        self.assertEqual(float(sensor.exposure[2]), 1.)   # a masked-out world keeps its draw
        self.assertNotEqual(float(sensor.exposure[0]), float(sensor.exposure[1]))
        out = sensor(_packed(self.images))
        torch.testing.assert_close(out[:2, ..., 0], out[:2, ..., 1])   # grayscale in the drawn worlds
        torch.testing.assert_close(out[2], self.uint8[2])
        noisy = self.sensor({'noise_std': [.05, .05]})
        first, second = noisy(_packed(self.images)).clone(), noisy(_packed(self.images))
        self.assertFalse(torch.equal(first, second))   # a new noise stream every frame
        self.assertFalse(ops.SensorModel(None, 3, generator(1), 'cpu').active)


class SceneDraws(unittest.TestCase):
    def test_hsv_jitter_bounds(self):
        rgb = torch.tensor([[.8, .1, .1], [.9, .9, .9], [.05, .05, .05]]).repeat(200, 1)
        torch.testing.assert_close(_hsv_jitter(rgb, [0., 0., 0.], generator()), rgb)
        out = _hsv_jitter(rgb, [.02, .08, .08], generator())
        self.assertLess(float((out - rgb).abs().max()), .2)
        self.assertGreater(float((out - rgb).abs().max()), 1e-3)

    def test_kelvin_and_textures(self):
        warm, white, cold = kelvin_rgb(torch.tensor([2700., 6500., 12000.]))
        self.assertGreater(float(white.min()), .9)
        self.assertGreater(float(warm[0] - warm[2]), .3)
        self.assertGreater(float(cold[2] - cold[0]), .1)
        textures = procedural_textures(8, np.random.default_rng(0), random_fraction=.25, size=32)
        self.assertEqual([t.shape for t in textures], [(32, 32, 3)] * 8)
        self.assertTrue(all(t.dtype == np.uint8 and t.std() > 1 for t in textures))
        mean = np.stack([t.reshape(-1, 3).mean(0) for t in procedural_textures(40, np.random.default_rng(1), size=32)])
        self.assertLess(float(((mean.max(1) - mean.min(1)) / mean.max(1)).max()), .75)  # no neon tables
        wood = textures[0].reshape(-1, 3).mean(0)
        self.assertGreater(wood[0], wood[2])   # natural wood tone: more red than blue
        with tempfile.TemporaryDirectory() as root:
            from PIL import Image
            Image.fromarray(np.full((40, 60, 3), 200, np.uint8)).save(Path(root) / 'a.png')
            loaded = directory_textures(root, 4, np.random.default_rng(0), random_fraction=.25, size=32)
            self.assertEqual(len(loaded), 4)
            self.assertTrue(all((t == 200).all() for t in loaded[:3]))


class Poses(unittest.TestCase):
    def test_quaternion_helpers_match_scipy(self):
        rotations = Rotation.random(16, random_state=0)
        q = torch.tensor(rotations.as_quat(), dtype=torch.float64)
        m = torch.tensor(rotations.as_matrix(), dtype=torch.float64)
        got = quat_from_matrix(m)
        torch.testing.assert_close(got * torch.sign((got * q).sum(1, keepdim=True)), q)
        v = torch.randn(16, 3, dtype=torch.float64, generator=generator().manual_seed(2))
        torch.testing.assert_close(quat_rotate(q, v), torch.tensor(rotations.apply(v.numpy())))
        rpy = torch.tensor([[.1, -.2, .3], [0., 0., 1.]], dtype=torch.float64)
        expected = torch.tensor(Rotation.from_euler('xyz', rpy.numpy()).as_quat())
        torch.testing.assert_close(quat_from_rpy(rpy), expected)

    def look_at(self, keep, worlds=64, width=224, height=126, arm=None, **extra):
        labels = ['board', 'robot/base'] + (['robot/arm'] if arm else [])
        parents = [i - 1 if i % len(labels) == 2 else -1 for i in range(worlds * len(labels))]  # arm on base
        index = SimpleNamespace(body_label=labels * worlds, body_world=np.repeat(np.arange(worlds), len(labels)),
                                body_parent=np.array(parents))
        body_q = torch.zeros(worlds, len(labels), 7)
        body_q[..., 6] = 1.
        body_q[:, 1, 0] = -.5                       # the robot stands on -x of the board
        if arm:
            body_q[:, 2, :3] = torch.tensor(arm)
        spec = validate({'cameras': {'top': {'look_at': {
            'target': {'body': 'board'}, 'away_from': 'robot/base', 'distance_m': [.4, .9], 'elevation_deg': [25, 70],
            'azimuth_deg': [-60, 60], 'aim_jitter_m': .02, 'roll_deg': [-10, 10], 'fov_deg': [58, 90],
            'keep_in_view': keep, **extra}}}})['cameras']['top']['look_at']
        sampler = LookAtSampler(spec, index, width, height, worlds, generator(3), 'cpu')
        mounts, calibration = torch.zeros(worlds, 7), torch.zeros(worlds, 4)
        sampler.sample_where(torch.ones(worlds, dtype=torch.bool), body_q, mounts, calibration)
        inverse = torch.cat((-mounts[:, 3:6], mounts[:, 6:]), 1)
        pixels = []
        for corner in keep['points_m']:
            local = quat_rotate(inverse, torch.tensor(corner).expand(worlds, 3) - mounts[:, :3])  # optical frame
            self.assertTrue(bool((local[:, 2] > 0).all()))
            pixels.append(torch.stack((calibration[:, 0] * local[:, 0] / local[:, 2] + calibration[:, 2],
                                       calibration[:, 1] * local[:, 1] / local[:, 2] + calibration[:, 3]), 1))
        fov = torch.rad2deg(2 * torch.atan(width / 2 / calibration[:, 0]))
        self.assertTrue(bool(((fov > 58 - 1e-3) & (fov < 90 + 1e-3)).all()) and float(fov.std()) > 3)  # per world
        return sampler, torch.stack(pixels, 1), mounts

    def test_look_at_keeps_points_in_view(self):
        corners = [[x, y, 0.] for x in (-.1, .1) for y in (-.1, .1)]
        sampler, px, mounts = self.look_at({'points_m': corners, 'margin_px': 4})
        self.assertTrue(bool((mounts[:, 0] > 0).all()))   # on the free side, away from the robot
        self.assertGreater(sampler.acceptance, 0.)
        self.assertEqual(sampler.fallbacks, 0)
        self.assertTrue(bool(((px[..., 0] >= 4 - 1e-3) & (px[..., 0] <= 224 - 5 + 1e-3)
                              & (px[..., 1] >= 4 - 1e-3) & (px[..., 1] <= 126 - 5 + 1e-3)).all()))

    def test_look_at_framing_fills_the_image(self):
        corners = [[x, y, 0.] for x in (-.1, .1) for y in (-.1, .1)]
        keep = {'points_m': corners, 'margin_px': 2, 'edge_band': .1, 'edge_points': 3}
        sampler, px, _ = self.look_at(keep, distance_m=[.1, 1.5], candidates=64)
        self.assertEqual(sampler.fallbacks, 0)
        self.assertGreater(sampler.acceptance, .05)
        inside = (px[..., 0] >= 2 - 1e-3) & (px[..., 0] <= 221 + 1e-3) & (px[..., 1] >= 2 - 1e-3) & (px[..., 1] <= 123 + 1e-3)
        self.assertTrue(bool(inside.all()))
        near = (torch.minimum(px[..., 0], 223 - px[..., 0]) <= 22.4 + 1e-3) | \
            (torch.minimum(px[..., 1], 125 - px[..., 1]) <= 12.6 + 1e-3)
        self.assertTrue(bool((near.sum(1) >= 3).all()))

    def test_look_at_keep_out_of_reach(self):
        corners = [[x, y, 0.] for x in (-.1, .1) for y in (-.1, .1)]
        keep_out = {'body': 'robot/base', 'radius_m': .9, 'side_m': .1}
        sampler, _, mounts = self.look_at({'points_m': corners, 'margin_px': 2}, keep_out=keep_out)
        self.assertEqual(sampler.fallbacks, 0)
        self.assertGreater(sampler.rejections['reach'], 0)              # the rule removed some candidates
        self.assertTrue(bool(((mounts[:, :3] - torch.tensor([-.5, 0., 0.])).norm(dim=1) >= .9 - 1e-5).all()))
        self.assertTrue(bool((mounts[:, 0] >= .1 - 1e-5).all()))         # past the board centre, away from the robot

    def test_look_at_occlusion(self):
        corners = [[x, y, 0.] for x in (-.1, .1) for y in (-.1, .1)]
        occlusion = {'bodies': ['robot/arm'], 'radius_m': .08, 'max_fraction': .3, 'grid': 6}
        arm = [.1, 0., .15]                         # a sphere above the board, towards +x
        sampler, _, mounts = self.look_at({'points_m': corners, 'margin_px': 2}, arm=arm, occlusion=occlusion,
                                          candidates=64)
        self.assertEqual(sampler.fallbacks, 0)
        self.assertGreater(sampler.rejections['occlusion'], 0)
        # brute force: rays from a 6 x 6 board grid to each chosen camera against the sphere
        grid = torch.stack(torch.meshgrid(torch.linspace(-.1, .1, 6), torch.linspace(-.1, .1, 6), indexing='ij'), -1)
        samples = torch.cat((grid.reshape(-1, 2), torch.zeros(36, 1)), 1)
        ts = torch.linspace(0, 1, 2001)[:, None, None]
        rays = samples[None, None] + ts[..., None] * (mounts[None, :, None, :3] - samples[None, None])  # (t, w, 36, 3)
        hidden = ((rays - torch.tensor(arm)).norm(dim=-1).amin(0) < .08).float().mean(-1)
        self.assertLessEqual(float(hidden.max()), .3 + 1e-6)

    def test_occluded_fraction(self):
        from ars.app.learning.render_randomization.viewpoint import occluded_fraction
        g = generator(5)
        samples, eye = torch.rand(3, 16, 3, generator=g), torch.rand(3, 4, 3, generator=g) + torch.tensor([0., 0., 1.])
        start, end = torch.rand(3, 5, 3, generator=g), torch.rand(3, 5, 3, generator=g)
        end[:, 0] = start[:, 0]                                             # a sphere
        got = occluded_fraction(samples, eye, start, end, .1)
        t = torch.linspace(0, 1, 101)
        ray = samples[:, None, :, None] + t[:, None] * (eye[:, :, None, None] - samples[:, None, :, None])  # n k g t 3
        bone = start[:, :, None] + t[:, None] * (end - start)[:, :, None]                                # n m t 3
        gap = (ray[:, :, :, None, :, None] - bone[:, None, None, :, None]).norm(dim=-1).amin((-1, -2, -3))
        self.assertGreater(float(got.max()), 0.)
        torch.testing.assert_close(got, (gap < .1 - 2e-3).float().mean(-1), atol=2 / 16 + 1e-6, rtol=0)
        self.assertTrue(bool((got >= (gap < .1 - 2e-3).float().mean(-1) - 1e-6).all()))   # never misses a clear hit


class HdrAndDelay(unittest.TestCase):
    def test_read_hdr_flat_and_run_length(self):
        from ars.app.learning.render_randomization.background import read_hdr
        rgbe = np.zeros((2, 8, 4), np.uint8)
        rgbe[..., :3] = np.arange(48).reshape(2, 8, 3) + 64
        rgbe[..., 3] = 129                                   # exponent 1: value = mantissa / 128
        expected = rgbe[..., :3] / 128.
        header = b'#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 8\n'
        rle = b''
        for row in rgbe:
            rle += bytes((2, 2, 0, 8))
            for c in range(4):
                channel = row[:, c]
                if c == 3:
                    rle += bytes((128 + 8, channel[0]))          # one run of 8
                else:
                    rle += bytes((8,)) + channel.tobytes()       # one literal of 8
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in (('flat.hdr', rgbe.tobytes()), ('rle.hdr', rle)):
                path = Path(tmp) / name
                path.write_bytes(header + body)
                np.testing.assert_allclose(read_hdr(path), expected, rtol=0, atol=1e-6)

    def test_image_delay_ring(self):
        from ars.app.learning.cameras import CameraObservations
        observations = CameraObservations.__new__(CameraObservations)
        observations.worlds, observations.device, observations.max_age = 3, torch.device('cpu'), 2
        observations.history, observations._head = {}, 0
        observations.age = torch.tensor([0, 1, 2])
        observations._fresh = torch.ones(3, dtype=torch.bool)
        seen = []
        for frame in range(1, 5):
            observations._head = (observations._head + 1) % 3
            seen.append(observations._delayed(('cam', 'rgb'), torch.full((3, 1), float(frame)))[:, 0].tolist())
            observations._fresh.zero_()
        # world 0 sees the newest frame, world 1 one capture older, world 2 two; a reset world starts with its first
        self.assertEqual(seen, [[1, 1, 1], [2, 1, 1], [3, 2, 1], [4, 3, 2]])


if __name__ == '__main__':
    unittest.main()
