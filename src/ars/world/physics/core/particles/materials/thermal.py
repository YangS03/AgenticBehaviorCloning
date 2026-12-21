"""Temperature-responsive food presets. Curve endpoints and assumptions are in the example."""
from dataclasses import dataclass
from math import tau

from .kind import MaterialKind


@dataclass(frozen=True, kw_only=True)  # own fields keyword-only: MaterialKind ends in defaulted fields
class ThermalMaterial(MaterialKind):
    mutable_parameters = ("young_modulus", "poisson_ratio", "yield_stress", "viscosity")
    interval: tuple
    # G' (Pa), yield stress (Pa), post-yield viscosity (Pa s).
    cold: tuple
    melted: tuple

    def register_state(self, builder):
        import newton
        import warp as wp
        builder.add_custom_attribute(newton.ModelBuilder.CustomAttribute(
            name="particle_temperature", dtype=wp.float64, frequency=newton.Model.AttributeFrequency.PARTICLE,
            assignment=newton.Model.AttributeAssignment.STATE, default=293.15))

    def update_material(self, state, m, start, end):
        import warp as wp
        from .thermal_kernel import update
        wp.launch(update, end-start, [state.particle_temperature, start, wp.vec2(*self.interval),
                  wp.vec3(*self.cold), wp.vec3(*self.melted), m.young_modulus, m.poisson_ratio,
                  m.yield_stress, m.viscosity], device=state.particle_temperature.device)


def food(name, density, color, interval, cold, melted):
    return ThermalMaterial(name, 'plastic', 'mpm', density, .004,
                           dict(young_modulus=2.8*cold[0], poisson_ratio=.4, yield_stress=cold[1],
                                viscosity=cold[2], friction=0., yield_pressure=1.e8, tensile_yield_ratio=.01,
                                voxel_ratio=2., iterations=500, carry_residual_strain='none'),
                           color, ('Heating branch; composition and temper are fixed.',),
                           'tests/integration/test_thermal_material.py', interval=interval, cold=cold, melted=melted)


BUTTER = food('meltable_butter', 920., (.95, .79, .42), (4., 35.),
              (6.e6, 95000., 8.e5/tau), (30., 95000.*30./6.e6, 18./tau))
CHOCOLATE = food('meltable_chocolate', 1300., (.12, .045, .022), (34., 40.),
                  (1.e5, 5.03*1.e5/120., .94*1.e5/120.), (120., 5.03, .94))
