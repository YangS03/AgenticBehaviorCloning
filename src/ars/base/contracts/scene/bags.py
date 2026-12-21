"""Bag cut and material in SI units."""
from dataclasses import dataclass

from ars.base.contracts.validate import identifier, number, vector

# Gauge [m], density [kg/m³], membrane [N/m], RGB.
FILMS = {
    'ldpe': (16e-6, 923., 3640., (.76, .89, .98)),
    'produce': (12e-6, 940., 2900., (.88, .96, .79)),
    'nylon': (65e-6, 1130., 48286., (.14, .54, .55)),
}


@dataclass(frozen=True)
class Bag:
    name: str
    position: tuple
    kind: str = 'bag'
    handles: str = 'loops'
    film: str = 'ldpe'
    radius: float = .1
    height: float = .22
    feed_friction: float = .0005

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'position', vector(self.position, 3, 'position'))
        if self.kind != 'bag' or self.handles not in ('loops', 'drawstring') or self.film not in FILMS:
            raise ValueError('unknown bag cut or film')
        number(self.radius, 'radius', positive=True)
        number(self.height, 'height', positive=True)
        number(self.feed_friction, 'feed_friction', nonnegative=True)

    @property
    def areal_density(self):
        gauge, density = FILMS[self.film][:2]
        return gauge * density

    stretch_stiffness = property(lambda self: FILMS[self.film][2])
    bending = property(lambda self: self.stretch_stiffness * FILMS[self.film][0]**2 / 24)
    color = property(lambda self: FILMS[self.film][3])
    quaternion = (0., 0., 0., 1.)
    sets = fixed_sets = ()
    # Not a flat design cloth: no hoop, pretension, surface mesh, pattern or puncture (the embroidery fields of UipcCloth).
    surface = hoop = pattern = None
    pretension = 0.
    pierceable = False
    thickness = .00015
    poisson = .3
    # libuipc takes shear per unit width directly. Pass Et to its Young-to-shear conversion.
    shear_young = property(lambda self: self.stretch_stiffness * (1 - self.poisson**2))


@dataclass(frozen=True)
class Cargo:
    name: str
    position: tuple
    mass: float
    color: tuple
    half_extents: tuple
    radius: float

    def __post_init__(self):
        identifier(self.name)
        for key in ('position', 'color', 'half_extents'):
            object.__setattr__(self, key, vector(getattr(self, key), 3, key, positive=key == 'half_extents'))
        number(self.mass, 'mass', positive=True)
        number(self.radius, 'radius', positive=True)
