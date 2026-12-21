"""Cables of a scene: straight MuJoCo 1-D flex rods (discrete elastic rods without twist) on the mujoco solver.

A cable is segments + 1 vertices from start along direction, each a point mass, joined by edges whose lengths an
equality constraint holds; young sets the bending stiffness (EI = young * pi * radius^4 / 4) and contact uses the
capsule of the given radius around every edge. world.physics.core.builders.cable builds it; the solver row admits it
(base.contracts.solvers MUJOCO). Units: metre, kilogram, pascal, second.

A cable with cut_force_n and cutters is cuttable (world.physics.effects.common.cutting.cables): when every body of one of its cutters
(a blade pair such as the two blades of scissors or two gripper fingers, or one knife pressing it onto anything) presses
on it with at least cut_force_n newtons, at points less than CUT_REACH_SEGMENTS segment lengths apart along the cable,
it severs there into two independent cables (pieces <name>/<n>) that keep simulating.
"""
from dataclasses import dataclass, fields

from ars.base.contracts.validate import identifier, number, object_fields, vector

# The blades of one cutter must press within this many segment lengths of each other along the cable to sever it.
CUT_REACH_SEGMENTS = 1.5


@dataclass(frozen=True)
class Cable:
    name: str
    start: tuple[float, float, float]
    direction: tuple[float, float, float]
    length: float
    segments: int
    radius: float
    mass: float
    young: float
    # Rayleigh damping of the bending elasticity, in seconds (MuJoCo flex elasticity damping).
    damping: float = .005
    friction: float = .5
    # 'start' / 'end': that vertex is held fixed in the world (a ball anchor; the cable turns freely about it).
    anchors: tuple[str, ...] = ()
    # Normal force (N) each body of a cutter must press on the cable with to sever it; None: not cuttable.
    cut_force_n: float | None = None
    # Each cutter is a list of one or two body names (scene body, '<object>/<link>' or '<robot>/<link>').
    cutters: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        identifier(self.name)
        for key in ('start', 'direction'):
            object.__setattr__(self, key, vector(getattr(self, key), 3, key))
        if sum(x * x for x in self.direction) < 1e-12:
            raise ValueError('cable direction must be nonzero')
        if type(self.segments) is not int or self.segments < 2:
            raise ValueError('cable segments must be at least 2')
        for key in ('length', 'radius', 'mass', 'young'):
            number(getattr(self, key), f'cable {key}', positive=True)
        for key in ('damping', 'friction'):
            number(getattr(self, key), f'cable {key}', nonnegative=True)
        if self.length / self.segments <= 2 * self.radius:
            raise ValueError('cable segments must be longer than the cable diameter')
        if (not isinstance(self.anchors, (list, tuple)) or any(a not in ('start', 'end') for a in self.anchors)
                or len(set(self.anchors)) != len(self.anchors)):
            raise ValueError('cable anchors must be unique start/end')
        object.__setattr__(self, 'anchors', tuple(self.anchors))
        if self.cut_force_n is not None:
            number(self.cut_force_n, 'cable cut_force_n', positive=True)
        if not isinstance(self.cutters, (list, tuple)) or any(
                not isinstance(c, (list, tuple)) or not 1 <= len(c) <= 2 or len(set(c)) != len(c)
                or any(not isinstance(b, str) or not b for b in c) for c in self.cutters):
            raise ValueError('cable cutters must be lists of one or two distinct body names')
        object.__setattr__(self, 'cutters', tuple(tuple(c) for c in self.cutters))
        if (self.cut_force_n is None) != (not self.cutters):
            raise ValueError('a cuttable cable needs both cut_force_n and cutters')

    @property
    def cuttable(self):
        return self.cut_force_n is not None

    def point_at(self, s):
        """Rest position of material coordinate s (m from the start vertex)."""
        norm = sum(x * x for x in self.direction) ** .5
        return tuple(a + x / norm * s for a, x in zip(self.start, self.direction))

    def points(self):
        """Rest vertex positions, start to end."""
        norm = sum(x * x for x in self.direction) ** .5
        step = [x / norm * self.length / self.segments for x in self.direction]
        return [tuple(a + i * s for a, s in zip(self.start, step)) for i in range(self.segments + 1)]


def parse_cables(data):
    cables = data.get('cables', [])
    if not isinstance(cables, list):
        raise ValueError('cables must be a list')
    built = []
    for cable in cables:
        object_fields(cable, (f.name for f in fields(Cable)), 'cable')
        try:
            built.append(Cable(**cable))
        except TypeError as exc:
            raise ValueError(f'cable: {exc}') from exc
    return tuple(built)
