"""Fluid forces on rigid boxes (SceneConfig.fluid, solver_options density/viscosity/wind) against closed-form values.

Drag: light 10 cm foam cubes (5 kg/m^3, 5 g) fall 1.5 s in air (1.204 kg/m^3, 1.8e-5 Pa s). MuJoCo's inertia-box model
gives F = 1/2 rho A v^2 + 3 pi D mu v (A = 0.01 m^2, D = 0.1 m); the ellipsoid model (fluidcoef blunt 0.5) on the same
cube gives F = 0.5 rho pi a^2 v^2 + 3 pi D mu v (a = 0.05 m). Terminal speed solves F = m g; after 1.5 s (> 5 time
constants) the measured speed is within 1 % of it, while the same cube without a medium falls at g t.
Buoyancy: slabs 0.2 x 0.2 x 0.06 m of 500 and 800 kg/m^3 dropped into water (1000 kg/m^3, surface z = 0.5 m) float
at draft h rho_body / rho_water (30 and 48 mm); mean draft over the last second of 4 s within 1 mm, tilt below 1 deg;
a 2000 kg/m^3 box sinks to the floor.
"""
import math
import os
import unittest

import numpy as np

from ars.base.contracts.scene.config import SceneConfig
from ars.base.records.artifacts import RunContext
from ars.world.scene.compiler import compile_scene

G = 9.81
AIR = dict(density=1.204, viscosity=1.8e-5)
FOAM = 5.  # kg/m^3
HALF = .05  # cube half extent, m
SPEED_TOLERANCE = .01  # relative
DRAFT_TOLERANCE_M = .001
TILT_TOLERANCE_DEG = 1.


def _box(name, x, z, half, density):
    return {'name': name, 'position': [x, 0., z], 'half_extents': list(half), 'density': density}


def _terminal(mass, quadratic, diameter):
    """Positive root of quadratic v^2 + 3 pi D mu v = m g."""
    linear = 3 * math.pi * diameter * AIR['viscosity']
    return (-linear + math.sqrt(linear ** 2 + 4 * quadratic * mass * G)) / (2 * quadratic)


class FluidForces(unittest.TestCase):
    def _run(self, scene, seconds):
        device = os.environ.get('ARS_TEST_DEVICE', 'cpu')
        ctx = RunContext.create(task_id='fluid-forces', candidate_commit='0' * 40)
        base = {'schema_version': 1, 'solver': 'mujoco', 'control_hz': 50., 'substeps': 4}
        e = compile_scene(SceneConfig.from_dict({**base, **scene}), device=device, use_cuda_graph=device != 'cpu',
                          cache=ctx.cache)
        self.addCleanup(e.close)
        labels = list(e.model.body_label)
        heights = []
        for step in range(int(round(seconds * 50))):
            e.step(1)
            heights.append(e.state_0.body_q.numpy()[:, 2].copy())
        return labels, e.state_0.body_q.numpy(), e.state_0.body_qd.numpy(), np.array(heights)

    def test_light_box_reaches_terminal_velocity(self):
        seconds = 1.5
        cubes = [_box('foam', 0., 20., (HALF,) * 3, FOAM), _box('egg', 1., 20., (HALF,) * 3, FOAM)]
        labels, _, qd, _ = self._run({'bodies': cubes, 'solver_options': AIR,
                                      'fluid': {'ellipsoids': [{'entity': 'egg'}]}}, seconds)
        mass = FOAM * (2 * HALF) ** 3
        expected = {'foam': _terminal(mass, .5 * AIR['density'] * (2 * HALF) ** 2, 2 * HALF),
                    'egg': _terminal(mass, .5 * AIR['density'] * math.pi * HALF ** 2, 2 * HALF)}
        for name, speed in expected.items():
            measured = -qd[labels.index(name), 2]
            print(f'{name}: terminal {measured:.4f} m/s, analytic {speed:.4f} m/s')
            self.assertLess(abs(measured - speed) / speed, SPEED_TOLERANCE, name)
        labels, _, qd, _ = self._run({'bodies': cubes[:1]}, seconds)
        self.assertAlmostEqual(-qd[labels.index('foam'), 2], G * seconds, delta=.01 * G * seconds)

    def test_slab_floats_at_archimedes_depth(self):
        half = (.1, .1, .03)
        water = {'name': 'water', 'density': 1000., 'region': [[-2., -2., 0.], [2., 2., .5]]}
        bodies = [_box('pine', 0., .55, half, 500.), _box('oak', .5, .55, half, 800.),
                  _box('brick', 1., .55, (.05,) * 3, 2000.)]
        labels, q, _, heights = self._run({'bodies': bodies, 'fluid': {'liquids': [water]}}, 4.)
        for name, density in (('pine', 500.), ('oak', 800.)):
            i = labels.index(name)
            draft = .5 - (heights[-50:, i].mean() - half[2])
            expected = 2 * half[2] * density / 1000.
            tilt = math.degrees(2 * math.asin(min(1., math.hypot(q[i, 3], q[i, 4]))))
            print(f'{name}: draft {draft * 1e3:.3f} mm, analytic {expected * 1e3:.3f} mm, tilt {tilt:.3f} deg')
            self.assertLess(abs(draft - expected), DRAFT_TOLERANCE_M, name)
            self.assertLess(tilt, TILT_TOLERANCE_DEG, name)
        self.assertLess(q[labels.index('brick'), 2], .05 + .002)


if __name__ == '__main__':
    unittest.main()
