"""LiDAR scan patterns, measurement model and pack contract (CPU torch; the GPU cast is tests/integration/test_lidar_cast)."""
import copy
import json
import math
from pathlib import Path
import unittest

import numpy as np
import torch

from ars.base.contracts.robots.lidar import lidar_model
from ars.base.contracts.robots.sensor import rig_rows, validate_sensor_spec
from ars.world.render.sensor.lidar import LidarModel, beam_samples, scan_pattern

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ROOT / 'content/robots/sensors'
PACKS = ('velodyne-vlp-16', 'livox-mid-360', 'hokuyo-ust-10lx')


def pack(name):
    return json.loads((SENSORS / name / 'sensor.json').read_text(encoding='utf-8'))


def model_of(name, **changes):
    scan, model = lidar_model(pack(name), 'lidar')
    model.update(changes)
    return scan, model


def single_ray(model):
    return LidarModel(model, [1.])


def run(effects, r, rho, cos=1., n=20000, seed=0, samples=1):
    shape = (1, n, samples)
    ranges = torch.full(shape, float(r))
    return effects(ranges, torch.full(shape, float(cos)), torch.full(shape, float(rho)),
                   generator=torch.Generator().manual_seed(seed))


class PatternTests(unittest.TestCase):
    def test_vlp16_spinning_geometry(self):
        scan, _ = model_of('velodyne-vlp-16')
        p = scan_pattern(scan)
        self.assertEqual(p['image'], (16, 1800))
        self.assertEqual(len(p['direction']), 16 * 1800)
        np.testing.assert_allclose(sorted(set(np.round(p['elevation_deg'], 6))), np.arange(-15, 16, 2.))
        np.testing.assert_allclose(np.linalg.norm(p['direction'], axis=1), 1, atol=1e-6)
        column_az = p['azimuth_deg'][::16]
        step = (column_az[1:] - column_az[:-1] + 180) % 360 - 180
        np.testing.assert_allclose(step, -0.2, atol=1e-6)  # clockwise
        self.assertTrue(np.all(np.diff(p['time']) >= 0))
        self.assertAlmostEqual(p['period'], .1)
        self.assertAlmostEqual(p['time'][-1], .1 * 1799 / 1800)
        np.testing.assert_array_equal(p['ring'][:16], np.arange(16))

    def test_planar_sector(self):
        scan, _ = model_of('hokuyo-ust-10lx')
        p = scan_pattern(scan)
        self.assertEqual(len(p['direction']), 1081)
        np.testing.assert_allclose(p['azimuth_deg'][[0, 540, 1080]], [-135, 0, 135], atol=1e-9)
        np.testing.assert_allclose(p['direction'][:, 2], 0, atol=1e-7)
        self.assertAlmostEqual(p['time'][-1], .025 * 1080 / 1081)

    def test_mid360_nonrepetitive(self):
        scan, _ = model_of('livox-mid-360')
        frames = [scan_pattern(scan, frame=f) for f in range(10)]
        self.assertEqual(len(frames[0]['direction']), 20000)
        for f in frames:
            self.assertGreaterEqual(f['elevation_deg'].min(), -7 - 1e-9)
            self.assertLessEqual(f['elevation_deg'].max(), 52 + 1e-9)
        self.assertFalse(np.allclose(frames[0]['direction'], frames[1]['direction']))

        def covered(fs):  # occupied 0.5 deg cells
            az = np.concatenate([f['azimuth_deg'] for f in fs])
            el = np.concatenate([f['elevation_deg'] for f in fs])
            return len(set(zip(np.floor(az / .5).astype(int), np.floor(el / .5).astype(int))))
        self.assertGreater(covered(frames), 4 * covered(frames[:1]))

    def test_beam_samples_lie_on_the_divergence_ellipse(self):
        d = np.array([[1., 0., 0.], [0., math.cos(.3), math.sin(.3)]])
        rays, weights = beam_samples(d, [0.2, 0.1], 5)
        self.assertEqual(rays.shape, (2, 5, 3))
        self.assertAlmostEqual(float(weights.sum()), 1., places=6)
        rays = rays.astype(float)
        angles = np.degrees(np.arctan2(np.linalg.norm(np.cross(rays, d[:, None]), axis=-1), (rays * d[:, None]).sum(-1)))
        np.testing.assert_allclose(angles[:, 0], 0, atol=1e-3)
        np.testing.assert_allclose(angles[:, 1:3], .1, atol=2e-5)
        np.testing.assert_allclose(angles[:, 3:5], .05, atol=2e-5)


class ModelTests(unittest.TestCase):
    def test_noise_follows_the_signal_model(self):
        _, m = model_of('velodyne-vlp-16', range_resolution_m=1e-6, min_range_m=1e-3, max_range_m={'0.1': 1e4, '0.8': 2e4},
                        r1=1e4, rho1=.1, q=.29)
        effects = single_ray(m)
        for r, rho in ((5., .8), (30., .8), (40., .1), (55., .1)):
            out = run(effects, r, rho)
            valid = out['range'] > 0
            std = float((out['range'][valid] - r).std())
            expected = math.sqrt(m['sigma_floor_m'] ** 2 + (m['sigma_c'] * r ** 2 / rho) ** 2)
            self.assertAlmostEqual(std / expected, 1., delta=.05, msg=(r, rho))
        weak = run(effects, 55., .1)
        self.assertAlmostEqual(float((weak['range'][weak['range'] > 0] - 55).std()), .038, delta=.002)

    def test_mid360_precision_at_10m(self):
        _, m = model_of('livox-mid-360', range_resolution_m=1e-6)
        out = run(single_ray(m), 10., .8)
        self.assertAlmostEqual(float((out['range'][out['range'] > 0] - 10).std()), .02, delta=.0015)

    def test_detection_matches_the_datasheet_max_range(self):
        _, m = model_of('livox-mid-360')
        effects = single_ray(m)
        fraction = lambda r, rho, cos=1.: float((run(effects, r, rho, cos)['range'] > 0).float().mean())
        self.assertAlmostEqual(fraction(40., .1), .9, delta=.02)
        self.assertAlmostEqual(fraction(70., .8), .9, delta=.02)
        self.assertGreater(fraction(5., .1), .999)
        self.assertLess(fraction(80., .1), .01)
        self.assertLess(fraction(30., .1, cos=.1), fraction(30., .1) - .5)  # grazing incidence
        self.assertEqual(fraction(.02, .8), 0.)  # blind zone (0.1 m, 4 sigma below)
        self.assertEqual(fraction(2., 0.), 0.)  # black

    def test_quantisation_and_zero_convention(self):
        _, m = model_of('livox-mid-360')
        out = run(single_ray(m), 3.3337, .5, n=1000)
        r = out['range'][out['range'] > 0]
        np.testing.assert_allclose((r / 1e-3).numpy(), np.round((r / 1e-3).numpy()), atol=1e-3)
        missing = single_ray(m)(torch.zeros(1, 10, 1), torch.zeros(1, 10, 1), torch.zeros(1, 10, 1),
                                generator=torch.Generator().manual_seed(0))
        self.assertTrue(all(float(missing[k].abs().max()) == 0 for k in ('range', 'reflectivity', 'signal', 'range_ideal')))

    def test_mixed_points_and_return_modes(self):
        _, m = model_of('velodyne-vlp-16', sigma_floor_m=1e-6, sigma_c=0., range_resolution_m=1e-6)
        _, weights = beam_samples(np.array([[1., 0., 0.]]), [.2, .1], 5)

        def beam(background, mode):
            ranges = torch.tensor([[[5., 5., background, 5., background]]])  # centre + one side on the foreground
            ones = torch.ones_like(ranges)
            model = dict(m, return_mode=mode)
            return float(LidarModel(model, weights)(ranges, ones, ones * .8, generator=torch.Generator().manual_seed(0))['range'])
        mixed = beam(5.3, 'strongest')
        self.assertTrue(5. < mixed < 5.3, mixed)  # within return_merge_m: one mixed point between the surfaces
        self.assertAlmostEqual(beam(8., 'strongest'), 5., places=4)
        self.assertAlmostEqual(beam(8., 'first'), 5., places=4)
        self.assertAlmostEqual(beam(8., 'last'), 8., places=4)

    def test_seeded_determinism(self):
        _, m = model_of('velodyne-vlp-16')
        effects = single_ray(m)
        a, b, c = run(effects, 20., .3, seed=1), run(effects, 20., .3, seed=1), run(effects, 20., .3, seed=2)
        self.assertTrue(torch.equal(a['range'], b['range']))
        self.assertFalse(torch.equal(a['range'], c['range']))


class ContractTests(unittest.TestCase):
    def test_lidar_packs_validate_and_resolve(self):
        for name in PACKS:
            with self.subTest(name):
                spec = validate_sensor_spec(pack(name))
                self.assertEqual(spec['default_stream'], 'lidar')
                self.assertTrue(spec['kind'].startswith('sensor.lidar'))
                _, m = lidar_model(spec, 'lidar')
                self.assertTrue(0 < m['q'] < 1 and m['sigma_c'] > 0)
                with self.assertRaises(ValueError):
                    rig_rows(spec, robot='r', binding='b')  # a LiDAR is not a camera row

    def test_refusals(self):
        base = pack('velodyne-vlp-16')
        cases = {
            'uncited': lambda s: s['streams']['lidar']['model']['sigma_floor_m'].pop('source'),
            'direction': lambda s: s['streams']['lidar']['scan']['direction'].update(value='up'),
            'one max range': lambda s: s['streams']['lidar']['model']['max_range_m'].update(value={'0.1': 50.}),
            'samples': lambda s: s['streams']['lidar']['model']['beam_samples'].update(value=4),
            'site': lambda s: s['streams']['lidar'].update(site='optical_x'),
            'unknown field': lambda s: s['streams']['lidar']['model'].update(extra={'value': 1, 'source': 'x', 'level': 'designed'}),
        }
        for label, change in cases.items():
            spec = copy.deepcopy(base)
            change(spec)
            with self.subTest(label), self.assertRaises(ValueError):
                validate_sensor_spec(spec)


if __name__ == '__main__':
    unittest.main()
