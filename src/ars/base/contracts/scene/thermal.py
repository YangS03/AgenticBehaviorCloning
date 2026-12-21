"""Lumped temperatures in kelvin. Particle capacities and ambient conductances are per particle."""
from dataclasses import dataclass

from ars.base.contracts.validate import number


@dataclass(frozen=True)
class ThermalNode:
    name: str
    capacity_j_k: float
    initial_k: float = 293.15
    ambient_w_k: float = 0.
    power_w: float = 0.
    setpoint_k: float | None = None

    def __post_init__(self):
        number(self.capacity_j_k, 'capacity_j_k', positive=True)
        number(self.initial_k, 'initial_k', nonnegative=True)
        number(self.ambient_w_k, 'ambient_w_k', nonnegative=True)
        number(self.power_w, 'power_w')
        if self.setpoint_k is not None:
            number(self.setpoint_k, 'setpoint_k', nonnegative=True)
            if self.power_w:
                raise ValueError('thermal node accepts power or setpoint')


@dataclass(frozen=True)
class ThermalLink:
    a: str
    b: str
    conductance_w_k: float
    gap_m: float = 0.

    def __post_init__(self):
        number(self.conductance_w_k, 'conductance_w_k', positive=True)
        number(self.gap_m, 'gap_m', nonnegative=True)


@dataclass(frozen=True)
class ThermalConfig:
    nodes: tuple
    links: tuple = ()
    ambient_k: float = 293.15

    @classmethod
    def from_dict(cls, value):
        return cls(**{**value, 'nodes': tuple(ThermalNode(**n) for n in value['nodes']),
                      'links': tuple(ThermalLink(**l) for l in value.get('links', ()))})

    def check(self, scene):
        number(self.ambient_k, 'ambient_k', nonnegative=True)
        bodies = {b.name for b in scene.bodies}
        particles = {p.name for p in scene.particles}
        names = {n.name for n in self.nodes}
        if not names or len(names) != len(self.nodes) or names - (bodies | particles):
            raise ValueError('thermal nodes must name distinct scene boxes or particle groups')
        edges = set()
        for link in self.links:
            edge = frozenset((link.a, link.b))
            if edge - names or edge in edges or link.a == link.b and link.a in bodies:
                raise ValueError('thermal links require distinct pairs of declared nodes')
            edges.add(edge)
