"""Seed the lowest fraction of a closed superellipsoid."""
from dataclasses import replace

import numpy as np

from .kind import MaterialKind

BEANBAG = MaterialKind(
    name="filled_shell", phase="granular", solver="mpm", density=40., spacing_m=.02,
    params=dict(friction=.5, wall_friction=.6, young_modulus=2e5, poisson_ratio=.3,
                yield_stress=300., viscosity=0., yield_pressure=1e5, tensile_yield_ratio=.003,
                voxel_ratio=2., iterations=50, collider="pic27", volume_recovery_time=.03),
    color=(.12, .38, .52), limits=("Filled shells require CUDA and two-way MPM.",),
    calibration="tests/integration/test_beanbag.py")


# Cohesion (Pa), friction and recovery time (s).
GRAINS = {"beads": (185., .45, .06), "rice": (5., .48, .025), "beans": (3., .4, .025),
          "sand": (2., .65, .02), "flour": (120., .55, .12)}


def points(fill, spacing):
    radii = np.array(fill.size)/2
    axes = [(np.arange(int(2*r/spacing))+.5)*spacing-r for r in radii]
    p = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    p += np.random.default_rng(0).uniform(-.12, .12, p.shape)*spacing
    p = p[np.sum(abs(p/(radii-.65*spacing))**fill.power, axis=1) <= 1.]
    p = p[np.argsort(p[:, 2])[:round(len(p)*fill.fill_fraction)]]
    return p + [0, 0, radii[2]] + fill.position


def material_for(fill, count, spacing):
    cohesion, friction, recovery = GRAINS[fill.contents]
    strength = fill.firmness or cohesion
    params = dict(BEANBAG.params, friction=fill.bead_friction or friction, yield_stress=strength,
                  wall_friction=fill.fabric, tensile_yield_ratio=strength/1e5, volume_recovery_time=recovery)
    return replace(BEANBAG, density=fill.mass/(count*spacing**3), params=params)
