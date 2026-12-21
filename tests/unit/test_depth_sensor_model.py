"""Analytic depth sensor responses (torch reference on CPU; the Warp kernel against it on CUDA)."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch

from ars.base.contracts.robots.sensor import depth_model, mode_of, validate_sensor_spec
from ars.world.render.scene import shape_reflectance
from ars.world.render.sensor.depth import DepthSensorModel, linear_luminance, reference, shape_albedo

PACKS = Path(__file__).resolve().parents[2] / 'content/robots/sensors'
CLEAN = dict(base_hole_p=0., grazing=dict(start_deg=90., end_deg=90., hole_p=0.), outlier=dict(p=0., disparity_px=0.),
             saturation=dict(signal=None, hole_p=0.))


def parameters(pack='intel-realsense-d435', stream='depth', size=(848, 480), **override):
    spec = json.loads((PACKS / pack / 'sensor.json').read_bytes())
    return {**depth_model(spec, stream, mode_of(spec['streams'][stream], size)), **override}


def capture(z, params, *, seed=1, albedo=1., fx=None, model_seed=0, device='cpu'):
    h, w = z.shape[-2:]
    model = DepthSensorModel(params, w, h, fx or params['fx'], device=device, seed=model_seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    if not torch.is_tensor(albedo):
        albedo = torch.full_like(z, albedo)
    return model(z.to(device), generator=generator, albedo=albedo.to(device))


def holes(out):
    return (out == 0).float().mean().item()


def tilted(angle, h=96, w=160, fx=1600, z=2.):
    """A plane whose incidence stays near ``angle`` across the narrow view."""
    x = (torch.arange(w) - (w - 1) / 2) / fx
    return (z / (1 + math.tan(math.radians(angle)) * x)).expand(1, h, w).clone()


class DepthSensorTests(unittest.TestCase):
    def test_stereo_rms(self):
        p = parameters(depth_unit_m=0, **CLEAN)  # isolate disparity noise before millimetre rounding
        for z in (.5, 1., 2., 3.):
            with self.subTest(z=z):
                out = capture(torch.full((2, 240, 424), z), p, fx=p['fx'] / 2)
                expected = z*z * math.sqrt(p['subpixel_px']**2 + p['disparity_step_px']**2 / 12) / (p['fx'] * p['baseline_m'])
                self.assertAlmostEqual((out[out > 0] - z).std().item(), expected, delta=.15 * expected)

    def test_noise_is_correlated(self):
        p = parameters(depth_unit_m=0, **CLEAN)
        error = capture(torch.full((2, 240, 424), 1.), p, fx=p['fx'] / 2)[:, :, 64:] - 1.
        def corr(lag):
            a, b = error[..., :-lag], error[..., lag:]
            return ((a * b).mean() / (error * error).mean()).item()
        self.assertGreater(corr(1), .6)
        self.assertLess(corr(4 * p['noise_window_px']), .2)

    def test_disparity_terraces(self):
        p = parameters(depth_unit_m=0, **CLEAN)
        out = capture(torch.full((1, 120, 212), 3.), p, fx=p['fx'] / 4)
        values = out[out > 0].unique()
        bins = p['fx'] * p['baseline_m'] / (values * p['disparity_step_px'])
        self.assertLess((bins - bins.round()).abs().max().item(), 1e-3)
        self.assertLess(len(values), 10 * p['subpixel_px'] / p['disparity_step_px'])  # about +-4 sigma of steps

    def test_invalid_returns(self):
        p = parameters()
        plane = torch.full((4, 96, 160), 2.)
        strong = holes(capture(plane, p, albedo=.8)[..., 16:])
        weak = holes(capture(plane, p, albedo=.02)[..., 16:])
        self.assertLess(strong, p['base_hole_p'] + .05)
        self.assertGreater(weak, strong + .3)
        for z in (p['max_z_m'] + 1, p['min_z_m'] / 2):
            self.assertFalse(capture(torch.full_like(plane, z), p).any())
        p = dict(p, edge=dict(p['edge'], width_px=0), max_incidence_deg=80)  # no edges on a plane; fx 1600 widens windows
        self.assertGreater(holes(capture(tilted(85.), p, fx=1600)), .95)

    def test_grazing_is_gradual(self):
        p = parameters(base_hole_p=0.)
        p['edge'] = dict(p['edge'], width_px=0)
        rates = [holes(capture(tilted(a).expand(4, -1, -1), p, fx=1600)[..., 80:]) for a in (20., 60., 85.)]  # past the band
        self.assertLess(rates[0], .02)
        self.assertLess(rates[0] + .03, rates[1])
        self.assertLess(rates[1] + .03, rates[2])
        self.assertLess(rates[2], .9)

    def test_saturation(self):
        p = parameters(base_hole_p=0.)
        near = holes(capture(torch.full((4, 96, 160), p['min_z_m'] * 1.2), p, albedo=1.)[..., 64:])
        far = holes(capture(torch.full((4, 96, 160), 1.), p, albedo=1.)[..., 32:])
        self.assertGreater(near, far + .1)

    def test_holes_are_clustered(self):
        p = parameters(**{**CLEAN, 'base_hole_p': .1})
        hole = capture(torch.full((2, 240, 424), 1.), p, fx=p['fx'] / 2)[..., 64:] == 0
        rate = hole.float().mean().item()
        self.assertAlmostEqual(rate, .1, delta=.03)
        both = (hole[..., 1:] & hole[..., :-1]).float().mean().item()
        self.assertGreater(both / rate, .5)  # independent holes would give ~0.1

    def test_unmatched_band(self):
        p = parameters(**CLEAN)
        out = capture(torch.ones(1, 96, 160), p)
        stop = math.ceil(p['fx'] * p['baseline_m'])
        self.assertFalse(out[:, :, :stop].any())
        self.assertTrue(out[:, :, stop:].all())

    def test_depth_edges(self):
        ideal = torch.full((1, 144, 240), 2.)
        ideal[:, 32:112, 116:196] = 1.
        for p in (parameters(**CLEAN), parameters('orbbec-femto-bolt', 'depth_nfov_unbinned', None)):
            with self.subTest(kind=p['kind']):
                p = dict(p, pixel_jitter_px=0, edge=dict(p['edge'], width_px=2, hole_p=.3, flying_p=.6))
                out = capture(ideal, p, fx=90)
                edge = out[:, 34:110, 196]
                self.assertTrue((edge == 0).any())
                if p['kind'] == 'tof':
                    self.assertTrue(((edge > 1.01) & (edge < 1.99)).any())
                else:  # background pixels take the foreground depth
                    self.assertTrue(((edge - 1).abs() < .05).any())
                    inner = out[:, 34:110, 194]
                    self.assertFalse(((inner > 1.2) & (inner < 1.8)).any())
                self.assertTrue(((out[:, 50:90, 140:175] - 1).abs() < .06).all())
                self.assertTrue(((out[:, 50:90, 50:80] - 2).abs() < .25).all())

    def test_slopes_are_not_edges(self):
        p = parameters(**CLEAN, pixel_jitter_px=0, max_incidence_deg=89.5,
                       edge=dict(jump_rel=.05, width_px=6, hole_p=1., flying_p=1.))
        out = capture(tilted(70., w=128, fx=400, z=1.), p, fx=400)
        self.assertLess(holes(out[..., 64:]), .01)

    def test_systematic(self):
        p = parameters(depth_unit_m=0, **CLEAN)
        plane = torch.full((8, 96, 192), 1.)
        mean = lambda p, **kw: capture(plane, p, fx=p['fx'] / 4, **kw)[..., 32:].mean((1, 2))
        self.assertLess(mean(p).std().item(), .002)
        p = dict(p, systematic=dict(scale_std=.03, disparity_std_px=0.))
        a = mean(p, model_seed=1)
        self.assertGreater(a.std().item(), .01)
        self.assertLess((a - mean(p, model_seed=1, seed=2)).abs().max().item(), .002)  # per camera, not per frame
        self.assertGreater((a - mean(p, model_seed=2)).abs().max().item(), .01)

    def test_tof_std(self):
        p = parameters('orbbec-femto-bolt', 'depth_nfov_unbinned', None)
        out = capture(torch.full((4, 96, 160), 1.5), p)
        self.assertAlmostEqual(out.std().item(), .00089, delta=.15 * .00089)

    def test_seed(self):
        p = parameters()
        plane = torch.ones(2, 96, 160)
        self.assertTrue(torch.equal(capture(plane, p), capture(plane, p)))
        self.assertFalse(torch.equal(capture(plane, p), capture(plane, p, seed=2)))

    def test_reflectance_lookup(self):
        p = parameters(**CLEAN)
        model = DepthSensorModel(p, 160, 96, p['fx'], device='cpu')
        depth = torch.full((1, 96, 160), 2.)
        seg = torch.zeros(1, 96, 160, dtype=torch.int32)
        black = torch.zeros(1, 3)
        rgb = torch.zeros(1, 96, 160, 3, dtype=torch.uint8)
        g = lambda: torch.Generator().manual_seed(1)
        dark = model.from_render(depth, seg, black, rgb, g())
        bright = model.from_render(depth, seg, black, rgb, g(), (torch.tensor([.5]), torch.ones(1)))
        self.assertGreater(holes(dark[..., 32:]), .9)  # visible black: no return
        self.assertLess(holes(bright[..., 32:]), .01)  # ir_albedo overrides the visible colour

    def test_mesh_texture_counts_once(self):
        """An OBJ's texture already holds the material colour that its display colour repeats: albedo = the texture's."""
        mesh = SimpleNamespace(vertices=np.zeros((3, 3)), uvs=np.zeros((3, 2)), texture=np.full((2, 2, 3), .5, np.float32))
        shape = SimpleNamespace(index=0, type='MESH', material=None, label='cup/mesh', color=(.5,) * 3, srgb=True)
        with mock.patch('ars.world.render.registry.appearance', return_value=dict(materials=[])):
            for recoloured, expected in (((), .214), ((0,), .214 ** 2)):  # a randomised shape keeps the drawn product
                tables = shape_reflectance(None, SimpleNamespace(shapes=[shape], meshes={0: mesh}), 'cpu', recoloured)
                self.assertAlmostEqual(float(shape_albedo(torch.full((1, 3), .5), tables)), expected, delta=.001)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA')
    def test_kernel_matches_reference(self):
        """The kernel (per-pixel albedo and the per-shape render path, with misses and out-of-range pixels) against
        the torch reference."""
        v = torch.arange(96)[:, None].float() / 96
        u = torch.arange(160)[None].float() / 160
        z = (.3 + .9 * v + .1 * u).expand(3, 96, 160).clone()
        box = ((u - .4).abs() < .15) & ((v - .5).abs() < .2)
        z = torch.where(box, z - .2, z)
        z[:, :4] = 0
        z[:, 90:, 120:] = 20.  # past every max range
        seg = torch.where(box, 1, torch.where(u < .7, 0, 2)).int().expand(3, 96, 160).contiguous()
        seg = torch.where(z > 0, seg, -1).int()
        colors = torch.tensor([[.6, .6, .6], [.05, .05, .05], [.9, .3, .1]])
        reflectance = torch.tensor([math.nan, math.nan, .4]), torch.tensor([.8, 1., 1.])
        albedo = torch.where(box, torch.full_like(z, .03), torch.full_like(z, .6))
        stereo = parameters(base_hole_p=.1, grazing=dict(start_deg=45., end_deg=80., hole_p=.45),
                            saturation=dict(signal=3., hole_p=.8), outlier=dict(p=.03, disparity_px=2.),
                            systematic=dict(scale_std=.01, disparity_std_px=.3), pixel_jitter_px=.5,
                            edge=dict(jump_rel=.05, width_px=4, hole_p=.3, flying_p=.6))
        for p in (stereo, parameters('orbbec-femto-bolt', 'depth_nfov_unbinned', None)):
            for source in ('albedo', 'render'):
                with self.subTest(kind=p['kind'], source=source):
                    fx = p['fx'] * 160 / 848
                    model = DepthSensorModel(p, 160, 96, fx, device='cuda', seed=5)
                    g = torch.Generator(device='cuda').manual_seed(3)
                    key = int(model._key(g))
                    g.manual_seed(3)
                    if source == 'albedo':
                        kernel = model(z.cuda(), generator=g, albedo=albedo.cuda()).cpu()
                        a = albedo
                    else:
                        kernel = model.from_render(z.cuda(), seg.cuda(), colors.cuda(), None, g,
                                                   tuple(t.cuda() for t in reflectance)).cpu()
                        ir, texture = reflectance
                        shade = torch.where(ir.isnan(), linear_luminance(colors) * texture, ir)
                        a = torch.where(seg >= 0, shade[seg.long().clamp_min(0)], 0.)
                    ref = reference(model.constants, model.rays.cpu(), z, key, model.seed, albedo=a)
                    # float32 rounding at thresholds
                    self.assertLess(((kernel > 0) != (ref > 0)).float().mean().item(), 1e-3)
                    both = (kernel > 0) & (ref > 0)
                    self.assertLess((kernel - ref)[both].abs().max().item(), .003)
                    self.assertFalse(kernel[:, :4].any() or kernel[:, 90:, 120:].any())

    def test_pack_models(self):
        for path in PACKS.glob('*/sensor.json'):
            spec = validate_sensor_spec(json.loads(path.read_bytes()))
            for stream in spec['streams'].values():
                if stream['kind'] == 'depth':
                    with self.subTest(pack=path.parent.name):
                        self.assertIn('model', stream)

        spec = json.loads((PACKS / 'intel-realsense-d435/sensor.json').read_bytes())
        del spec['streams']['depth']['model']['min_signal']['source']
        with self.assertRaisesRegex(ValueError, 'source'):
            validate_sensor_spec(spec)
        spec = json.loads((PACKS / 'intel-realsense-d435/sensor.json').read_bytes())
        spec['streams']['depth']['model']['grazing']['value']['hole_q'] = .1
        with self.assertRaisesRegex(ValueError, 'hole_q'):
            validate_sensor_spec(spec)


if __name__ == '__main__':
    unittest.main()
