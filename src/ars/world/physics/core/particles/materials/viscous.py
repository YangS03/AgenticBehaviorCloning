"""Bingham liquid presets for implicit MPM."""
from .kind import MaterialKind


def liquid(name, density, yield_pa, viscosity, color):
    return MaterialKind(
        name=name, phase="liquid", solver="mpm", density=density, spacing_m=.0025,
        params=dict(young_modulus=5.e4, poisson_ratio=.45, yield_stress=yield_pa, viscosity=viscosity,
                    friction=0., yield_pressure=1.e9, tensile_yield_ratio=1.e-4, voxel_ratio=2.,
                    iterations=500, carry_residual_strain="none"),
        color=color, limits=("Illustrative viscosity and yield stress; no temperature or shear thinning.",),
        calibration="tests/integration/test_particle_emitters.py")


SHAMPOO = liquid("shampoo", 1050., 16., 4., (.24, .79, .68))
HONEY = liquid("honey", 1400., 0., 8., (.94, .48, .06))
