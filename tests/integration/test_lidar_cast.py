"""GPU LiDAR cast on a simple Newton scene: ideal ranges match the geometry, the fused Warp kernel reproduces the CPU
reference measurement model on the traced sub-rays, worlds are independent, a sensor moving during the sweep shows the
rolling-sweep distortion, the non-repetitive pattern matches scan_pattern, and a scan captures into a CUDA graph (no
host synchronisation in the step path)."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SENSORS = ROOT / 'content/robots/sensors'


def scene(worlds, wall_x=5., step=False):
    import newton
    import warp as wp
    world = newton.ModelBuilder()
    body = world.add_body(xform=wp.transform((wall_x + .2, 0., 1.), wp.quat_identity()))
    world.add_shape_box(body, hx=.2, hy=3., hz=2.)
    if step:  # a dark panel 0.2 m in front of the left half of the wall: mixed points along its edge
        world.add_shape_box(-1, xform=wp.transform((wall_x - .25, 1.5, 1.), wp.quat_identity()), hx=.05, hy=1.5, hz=2.)
    builder = newton.ModelBuilder()
    for _ in range(worlds):
        builder.add_world(world)
    builder.add_ground_plane()
    model = builder.finalize('cuda:0')
    if step:
        colours = np.tile(np.array([[.8, .8, .8], [.2, .2, .2]], np.float32), (worlds, 1))
        model.shape_color.assign(np.concatenate([colours, model.shape_color.numpy()[2 * worlds:]]))
    return model, model.state()


def lidar(name, model, changes=None, **kwargs):
    from ars.base.contracts.robots.lidar import lidar_model
    from ars.world.render.newton_warp.lidar import NewtonLidar
    scan, measurement = lidar_model(json.loads((SENSORS / name / 'sensor.json').read_text(encoding='utf-8')), 'lidar')
    measurement.update(changes or {})
    return NewtonLidar(model, scan, measurement, **kwargs)


def pose(*xyz, worlds=1):
    return torch.tensor([[*xyz, 0., 0., 0., 1.]] * worlds, device='cuda')


def clone(out):
    return {k: v.clone() for k, v in out.items()}


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class LidarCastTests(unittest.TestCase):
    def test_static_scan_matches_geometry_and_model(self):
        model, state = scene(2)
        vlp = lidar('velodyne-vlp-16', model, worlds=2)
        start = torch.tensor([[0., 0., 1., 0., 0., 0., 1.], [-1., 0., 1., 0., 0., 0., 1.]], device='cuda')
        out = vlp.scan(state, start)
        d = vlp.direction
        on_wall = (d[:, 0] > .1) & ((d[:, 1] / d[:, 0]).abs() * 6 < 3.) & ((d[:, 2] / d[:, 0]).abs() * 6 < 1.)
        for w, x0 in enumerate((0., -1.)):
            expected = (5. - x0) / d[on_wall, 0]
            torch.testing.assert_close(out['range_ideal'][w, on_wall], expected, atol=2e-3, rtol=0)
            hit = out['range'][w, on_wall] > 0
            self.assertGreater(float(hit.float().mean()), .95)
            error = out['range'][w, on_wall][hit] - expected[hit]
            self.assertLess(abs(float(error.mean())), .01)
            self.assertAlmostEqual(float(error.std()), .024, delta=.01)  # pack sigma floor (strong return)
            points = vlp.points(out)[w, on_wall][hit]
            self.assertLess(float((points[:, 0] - (5. - x0)).abs().max()), .2)
            self.assertEqual(len(set(out['shape'][w, on_wall].tolist())), 1)
        self.assertEqual(tuple(vlp.range_image(out['range']).shape), (2, 16, 1800))
        down = d[:, 2] < -.2
        self.assertTrue(bool((out['range_ideal'][0, down] > 0).all()))

    def test_kernel_matches_the_reference_model(self):
        from ars.world.render.sensor.lidar import LidarModel, beam_samples
        import warp as wp
        model, state = scene(1, step=True)
        exact = {'sigma_floor_m': 1e-7, 'sigma_c': 0., 'range_resolution_m': 0., 'r1': 1e6}
        for mode in ('strongest', 'first', 'last'):
            with self.subTest(mode):
                vlp = lidar('velodyne-vlp-16', model, dict(exact, return_mode=mode), slices=1, max_trace_bytes=1 << 40)
                out = clone(vlp.scan(state, pose(0., 0., 1.)))
                n, s = vlp.beams, vlp.samples
                ranges = wp.to_torch(vlp._depth).reshape(1, n, s)
                rays, weights = beam_samples(vlp.pattern['direction'], vlp.lidar_model['divergence_deg'], s)
                rays = torch.as_tensor(rays, device='cuda')
                cosine = (wp.to_torch(vlp._normal).reshape(1, n, s, 3) * rays[None]).sum(-1).abs()
                rgb = wp.to_torch(vlp._albedo).view(torch.uint8).reshape(1, n, s, 4)[..., :3].float() / 255.
                linear = torch.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                rho = linear @ torch.tensor([.2126, .7152, .0722], device='cuda')
                reference = LidarModel(vlp.lidar_model, weights)(ranges, cosine, rho, generator=torch.Generator('cuda').manual_seed(0))
                torch.testing.assert_close(out['range'], reference['range'], atol=1e-4, rtol=0)
                torch.testing.assert_close(out['reflectivity'], reference['reflectivity'], atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(out['range_ideal'], reference['range_ideal'])
                edge = (out['range'] > 0) & ((out['range'] - out['range_ideal']).abs() > .01)
                if mode == 'strongest':
                    self.assertGreater(int(edge.sum()), 10)  # mixed points along the panel edge

    def test_motion_distortion_sign(self):
        model, state = scene(1)
        ust = lidar('hokuyo-ust-10lx', model, slices=27)
        start = pose(0., 0., 1.)
        end = start.clone()
        end[0, 0] = .25  # 10 m/s towards the wall over the 25 ms sweep
        static = ust.scan(state, start)['range_ideal'][0].clone()
        moving = ust.scan(state, start, end)['range_ideal'][0].clone()
        front = (ust.pattern['azimuth_deg'] > -30) & (ust.pattern['azimuth_deg'] < 30)
        front = torch.as_tensor(front, device=static.device)
        d = ust.direction[front]
        # A beam fired at time t sees the wall from x = v t (slice mid time): ranges shrink by v t / cos(azimuth).
        times = ust.time[front]
        shrink = (static[front] - moving[front]) * d[:, 0]
        self.assertTrue(bool((shrink > 0).all()))
        self.assertLess(float((shrink - 10. * times).abs().max()), 10. * .025 / 27 + 1e-3)
        self.assertTrue(bool(shrink[-20:].mean() > shrink[:20].mean()))  # counter-clockwise: the left side fires later

    def test_nonrepetitive_pattern_and_seeds(self):
        from ars.world.render.sensor.lidar import scan_pattern
        model, state = scene(1)
        mid = lidar('livox-mid-360', model, seed=7, frame=3)
        a = clone(mid.scan(state, pose(0., 0., 1.)))
        expected = scan_pattern(mid.scan_spec, frame=3)['direction']
        np.testing.assert_allclose(mid.direction.cpu().numpy(), expected, atol=2e-5)
        b = clone(mid.scan(state, pose(0., 0., 1.)))
        self.assertFalse(torch.equal(a['range_ideal'], b['range_ideal']))  # frame 4 fires elsewhere
        again = lidar('livox-mid-360', model, seed=7, frame=3)
        self.assertTrue(torch.equal(again.scan(state, pose(0., 0., 1.))['range'], a['range']))
        other = lidar('livox-mid-360', model, seed=8, frame=3)
        self.assertFalse(torch.equal(other.scan(state, pose(0., 0., 1.))['range'], a['range']))

    def test_scan_captures_into_a_cuda_graph(self):
        import warp as wp
        model, state = scene(4)
        vlp = lidar('velodyne-vlp-16', model, worlds=4, outputs=('range', 'range_ideal'))
        start = wp.array(np.tile([0., 0., 1., 0., 0., 0., 1.], (4, 1)).astype(np.float32), dtype=wp.transformf, device='cuda:0')
        end = wp.array(np.tile([.5, 0., 1., 0., 0., 0., 1.], (4, 1)).astype(np.float32), dtype=wp.transformf, device='cuda:0')
        vlp.scan(state, start, end)  # compile kernels outside the capture
        with wp.ScopedCapture(device='cuda:0') as capture:
            vlp.scan(state, start, end)
        frame = int(vlp._frame.numpy()[0])
        wp.capture_launch(capture.graph)
        first = {k: wp.to_torch(v).clone() for k, v in vlp.buffers.items()}
        wp.capture_launch(capture.graph)
        wp.synchronize_device('cuda:0')
        self.assertEqual(int(vlp._frame.numpy()[0]), frame + 2)
        self.assertTrue(torch.equal(first['range_ideal'], wp.to_torch(vlp.buffers['range_ideal'])))
        self.assertFalse(torch.equal(first['range'], wp.to_torch(vlp.buffers['range'])))  # fresh noise per replay
        self.assertGreater(float((first['range_ideal'] > 0).float().mean()), .5)


if __name__ == '__main__':
    unittest.main()
