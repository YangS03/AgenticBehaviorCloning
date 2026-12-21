"""Fluid forces on rigid scene bodies and objects (SceneConfig.fluid). Units: metre, kilogram, second; Z up.

The surrounding medium is MuJoCo's own (SolverOptions.density / viscosity / wind): every body gets drag and lift from it,
by default from its inertia box, and from an ellipsoid fitted to each geom for the entities in ``ellipsoids``
(MuJoCo fluidshape="ellipsoid" with fluidcoef). MuJoCo's medium has no buoyancy and no surface. ``liquids`` add both:
an axis-aligned liquid volume whose top face is a flat surface; bodies and objects inside it get Archimedes buoyancy and
MuJoCo's inertia-box drag at the liquid density, scaled by their submerged fraction (world.physics.effects.common.liquid_forces).
"""
from dataclasses import dataclass, fields

from ars.base.contracts.validate import identifier, number, object_fields, vector

# MuJoCo's fluidcoef defaults: blunt drag, slender drag, angular drag, Kutta lift, Magnus lift.
ELLIPSOID_COEFFICIENTS = (.5, .25, 1.5, 1., 1.)


@dataclass(frozen=True)
class FluidShape:
    """MuJoCo's ellipsoid fluid model on every geom of one body or object (by scene entity name)."""
    entity: str
    coefficients: tuple[float, float, float, float, float] = ELLIPSOID_COEFFICIENTS

    def __post_init__(self):
        identifier(self.entity, "fluid.ellipsoids.entity")
        object.__setattr__(self, "coefficients", vector(self.coefficients, 5, "fluid.ellipsoids.coefficients"))
        if any(c < 0 for c in self.coefficients[:3]):
            raise ValueError("fluid.ellipsoids.coefficients: drag coefficients must be nonnegative")


@dataclass(frozen=True)
class Liquid:
    """A still liquid filling the box region [[x0, y0, z0], [x1, y1, z1]]; z1 is its flat surface."""
    name: str
    density: float
    region: tuple[tuple[float, float, float], tuple[float, float, float]]

    def __post_init__(self):
        identifier(self.name, "fluid.liquids.name")
        number(self.density, "fluid.liquids.density", positive=True)
        if not isinstance(self.region, (list, tuple)) or len(self.region) != 2:
            raise ValueError("fluid.liquids.region: expected [[x0, y0, z0], [x1, y1, z1]]")
        low, high = (vector(p, 3, "fluid.liquids.region") for p in self.region)
        if any(a >= b for a, b in zip(low, high)):
            raise ValueError("fluid.liquids.region: lower corner must be below the upper corner on every axis")
        object.__setattr__(self, "region", (low, high))


@dataclass(frozen=True)
class FluidConfig:
    ellipsoids: tuple[FluidShape, ...] = ()
    liquids: tuple[Liquid, ...] = ()

    def __post_init__(self):
        if not self.ellipsoids and not self.liquids:
            raise ValueError("fluid: declare ellipsoids or liquids (omit the block otherwise)")
        names = [s.entity for s in self.ellipsoids]
        if len(set(names)) != len(names):
            raise ValueError("fluid.ellipsoids: duplicate entity")
        if len({x.name for x in self.liquids}) != len(self.liquids):
            raise ValueError("fluid.liquids: duplicate name")

    @classmethod
    def from_dict(cls, value):
        object_fields(value, {"ellipsoids", "liquids"}, "fluid")
        rows = {}
        for key, kind in (("ellipsoids", FluidShape), ("liquids", Liquid)):
            items = value.get(key, [])
            if not isinstance(items, list):
                raise ValueError(f"fluid.{key}: expected a list")
            for item in items:
                object_fields(item, (f.name for f in fields(kind)), f"fluid.{key}")
            try:
                rows[key] = tuple(kind(**item) for item in items)
            except TypeError as exc:
                raise ValueError(f"fluid.{key}: {exc}") from exc
        return cls(**rows)


def check_fluid(scene):
    """Ellipsoid entities name scene bodies or objects."""
    fluid = scene.fluid
    if fluid is None:
        return
    if not isinstance(fluid, FluidConfig):
        raise ValueError("invalid fluid")
    known = {b.name for b in scene.bodies} | {o.name for o in scene.objects}
    missing = sorted(s.entity for s in fluid.ellipsoids if s.entity not in known)
    if missing:
        raise ValueError(f"fluid.ellipsoids: {missing} are not scene bodies or objects")
