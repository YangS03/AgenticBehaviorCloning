"""Granular material on Newton's implicit MPM (capability 3.3.2; the solver of examples/dev/mpm-spike).

A 4 x 4 x 6 cm column of sand (3380 particles, 5 mm voxels, 1600 kg/m^3) collapses on the ground. With friction it
settles into a heap whose mean flank angle (atan of 99th-percentile height over 99th-percentile radius) grows with
the friction coefficient; without friction it spreads flat like a liquid. In every run no particle is lost
(finite, inside the domain), none passes through the floor, and the total mass is unchanged."""
import os
from pathlib import Path
import unittest

import numpy as np
import warp as wp

from ars.base.records.artifacts import RunContext
from ars.world.scene.engine import warp_initialized

ROOT = Path(__file__).resolve().parents[2]
DEVICE = os.environ.get('ARS_TEST_DEVICE', 'cpu')
SPACING, VOXEL, WIDTH, HEIGHT, DENSITY, SUBSTEPS = .003, .005, .04, .06, 1600., 4


def collapse(friction, seconds):
    """Run one column collapse; return the deposit measurements."""
    import newton
    from newton.solvers import SolverImplicitMPM
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    n = (round(WIDTH / SPACING), round(WIDTH / SPACING), round(HEIGHT / SPACING))
    points = (np.indices(n).reshape(3, -1).T + .5) * SPACING - [WIDTH / 2, WIDTH / 2, 0.]
    points += np.random.default_rng(7).uniform(-.1, .1, points.shape) * SPACING
    count = len(points)
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), [DENSITY * SPACING ** 3] * count,
                          radius=[SPACING / 2] * count, custom_attributes={'mpm:friction': [friction] * count})
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=.5))
    model = builder.finalize()
    config = SolverImplicitMPM.Config()
    config.voxel_size, config.max_iterations = VOXEL, 50
    solver = SolverImplicitMPM(model, config)
    a, b = model.state(), model.state()
    dt = 1. / (60 * SUBSTEPS)
    for _ in range(round(seconds * 60 * SUBSTEPS)):
        solver.step(a, b, None, None, dt)
        solver.project_outside(b, b, dt)
        a, b = b, a
    q, v = a.particle_q.numpy(), a.particle_qd.numpy()
    radius = np.linalg.norm(q[:, :2], axis=1)
    top, spread = np.percentile(q[:, 2], 99), np.percentile(radius, 99)
    return dict(count=count, finite=bool(np.isfinite(q).all() and np.isfinite(v).all()),
                mass_change=float(abs(model.particle_mass.numpy().sum() / (DENSITY * SPACING ** 3 * count) - 1)),
                min_z=float(q[:, 2].min()), max_radius=float(radius.max()), height=float(top),
                angle_deg=float(np.degrees(np.arctan2(top, spread))), speed_max=float(np.linalg.norm(v, axis=1).max()))


def tilted_layers(theta_deg, frictions, seconds):
    """Two 6 x 6 x 1.5 cm layers side by side on a rough floor, gravity tilted by theta about y; per layer: mean speed
    at the end and mean downhill (x) slide."""
    import math
    import newton
    from newton.solvers import SolverImplicitMPM
    builder = newton.ModelBuilder()
    SolverImplicitMPM.register_custom_attributes(builder)
    side, depth = .06, .015
    n = (round(side / SPACING), round(side / SPACING), round(depth / SPACING))
    layer = (np.indices(n).reshape(3, -1).T + .5) * SPACING - [side / 2, side / 2, 0.]
    offset = side / 2 + .015
    points = np.concatenate([layer - [0., offset, 0.], layer + [0., offset, 0.]])
    points += np.random.default_rng(7).uniform(-.1, .1, points.shape) * SPACING
    count, half = len(points), len(layer)
    builder.add_particles(points.tolist(), np.zeros_like(points).tolist(), [DENSITY * SPACING ** 3] * count,
                          radius=[SPACING / 2] * count,
                          custom_attributes={'mpm:friction': [frictions[0]] * half + [frictions[1]] * half})
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=3.))
    model = builder.finalize()
    theta = math.radians(theta_deg)
    model.set_gravity((9.81 * math.sin(theta), 0., -9.81 * math.cos(theta)))
    config = SolverImplicitMPM.Config()
    config.voxel_size, config.max_iterations = VOXEL, 50
    solver = SolverImplicitMPM(model, config)
    a, b = model.state(), model.state()
    dt = 1. / (60 * SUBSTEPS)
    for _ in range(round(seconds * 60 * SUBSTEPS)):
        solver.step(a, b, None, None, dt)
        solver.project_outside(b, b, dt)
        a, b = b, a
    q, v = a.particle_q.numpy(), a.particle_qd.numpy()
    speed = np.linalg.norm(v, axis=1)
    return [dict(friction=f, finite=bool(np.isfinite(q[k]).all()), speed_mean=float(speed[k].mean()),
                 slide=float((q[k, 0] - points[k, 0]).mean()))
            for f, k in zip(frictions, (slice(0, half), slice(half, None)))]


def measure(device, cache):
    with warp_initialized(cache), wp.ScopedDevice(device):
        out = {f: collapse(f, .5) for f in (1., .5, 0.)}
        out['tilted'] = tilted_layers(30., (.8, .5), 1.)
        return out


class GranularCollapse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        context = RunContext.create(task_id='granular-mpm', candidate_commit='0' * 40, repository=ROOT)
        cls.m = measure(DEVICE, context.cache)

    def test_no_particle_lost_or_through_the_floor(self):
        for friction, run in ((f, r) for f, r in self.m.items() if f != 'tilted'):
            with self.subTest(friction=friction):
                self.assertTrue(run['finite'], run)
                self.assertEqual(run['mass_change'], 0., run)
                # Lowest particle measured >= 0 mm (>= -0.04 mm over 1.5 s); allowed 0.5 mm (a tenth of a voxel)
                # below the floor.
                self.assertGreater(run['min_z'], -.1 * VOXEL, run)
                # Farthest particle measured 0.17 m (frictionless spread); nothing may leave a 0.5 m disc.
                self.assertLess(run['max_radius'], .5, run)

    def test_frictional_heap_settles_at_its_angle(self):
        steep, mid = self.m[1.], self.m[.5]
        # Measured 19.1 deg (friction 1.0) and 6.0 deg (friction 0.5) on CPU and CUDA; +-3 deg / +-1.5 deg.
        self.assertAlmostEqual(steep['angle_deg'], 19.1, delta=3., msg=steep)
        self.assertAlmostEqual(mid['angle_deg'], 6., delta=1.5, msg=mid)
        # At rest after 0.5 s: fastest particle measured <= 14 mm/s (the collapse itself moves at ~1 m/s); limit 5 cm/s.
        self.assertLess(steep['speed_max'], .05, steep)
        self.assertLess(mid['speed_max'], .05, mid)

    def test_tilted_layer_holds_below_and_flows_above_its_friction_angle(self):
        # Gravity tilted 30 deg (tan 0.577): the friction-0.8 layer (tan 30 = 0.72 friction) must come to rest and the
        # friction-0.5 layer (tan 30 = 1.15 friction) must keep flowing. Measured after 1 s on CPU and CUDA: mean
        # speed 0.16-0.26 mm/s and 11.2-11.8 mm/s, mean downhill slide 17 mm (edge slump) and 55 mm. Limits 2 mm/s,
        # 5 mm/s and a slide at least twice the holding layer's.
        hold, flow = self.m['tilted']
        self.assertTrue(hold['finite'] and flow['finite'], self.m['tilted'])
        self.assertLess(hold['speed_mean'], .002, hold)
        self.assertGreater(flow['speed_mean'], .005, flow)
        self.assertGreater(flow['slide'], 2 * hold['slide'], self.m['tilted'])

    def test_frictionless_material_spreads_flat(self):
        flat = self.m[0.]
        # Measured 0.8 mm high and 0.3 deg after 0.5 s (the 6 cm column is gone); limits 3 mm and 1 deg.
        self.assertLess(flat['height'], .003, flat)
        self.assertLess(flat['angle_deg'], 1., flat)
        self.assertLess(flat['angle_deg'], self.m[.5]['angle_deg'] / 3, self.m)


if __name__ == '__main__':
    unittest.main()
