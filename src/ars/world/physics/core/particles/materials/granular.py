"""Bulk granular presets for Newton implicit MPM. Friction coefficients are dimensionless."""
import math

from .granular_repose import deposit_readout
from .kind import MaterialKind

LIMITS = ("granular material is a frictional continuum at 2.5 mm resolution; single grains are not resolved",
          "rigid bodies push the granular material; it carries and loads bodies only with particle_options.coupling "
          "two_way (one-way by default: its weight is not felt by the robot or the cup)",
          "multi-solver scenes run granular MPM alongside PBF water in a composite coupler, without direct water-grain particle interaction",
          "grains slide on every surface with the lowest wall friction of the scene materials, whatever the surface")


def granular(name, density, repose_deg, wall_friction, color, axes=None, *, friction=None, yield_pa=0.):
    calibration = "tests/integration/test_granular_repose.py"
    if friction is None:
        # Inclined-layer estimate for materials without a free-heap calibration.
        friction = round(math.tan(math.radians(repose_deg)) / .88, 3)
        calibration = "tests/integration/test_particles_granular.py"
    return MaterialKind(
        name=name, phase="granular", solver="mpm", density=density, spacing_m=.0025,
        params=dict(friction=friction, wall_friction=wall_friction, young_modulus=1e15,
                    poisson_ratio=.3, yield_stress=yield_pa, viscosity=0., yield_pressure=1e15,
                    tensile_yield_ratio=0., voxel_ratio=2., iterations=500, collider="pic27"),
        grain_axes_m=axes, color=color, limits=LIMITS, deposit_readout=deposit_readout,
        calibration=calibration)


# Bulk targets and test conditions: examples/fluids-granular/free-heap/README.md. Grain axes (render only) as in
# examples/fluids-granular/mpm-emitter.
SAND = granular("sand", 1600., 34., .45, (.76, .66, .47))
SAND_REPOSE = granular("sand_repose", 1600., 34., .14, (.76, .66, .47), friction=1.2)
RICE = granular("rice", 850., 32., .35, (.93, .91, .84), (.003, .0012, .0009))
RICE_REPOSE = granular("rice_repose", 850., 32.6, .14, (.93, .91, .84), (.003, .0012, .0009), friction=1.2)
SUGAR = granular("sugar", 837., 40.5, .167, (.96, .95, .90), (.00025,)*3)
SUGAR_REPOSE = granular("sugar_repose", 837., 32.4, .167, (.96, .95, .90), (.00025,)*3, friction=.75, yield_pa=22.)
CEREAL = granular("cereal", 733., 34., .098, (.86, .71, .49), (.00025,)*3)
CEREAL_REPOSE = granular("cereal_repose", 733., 23., .098, (.86, .71, .49), (.00025,)*3, friction=.85, yield_pa=17.)
BEANS = granular("beans", 780., 27., .3, (.45, .22, .16))
