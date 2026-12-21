"""Single-world MuJoCo passive elements, in SI units."""
from dataclasses import dataclass, fields

from ars.base.contracts.validate import number, object_fields


@dataclass(frozen=True)
class Magnet:
    body_a: str
    body_b: str
    force_at_clamp: float
    clamp_distance: float
    exponent: float = 4.

    def __post_init__(self):
        for key in ('force_at_clamp', 'clamp_distance', 'exponent'):
            number(getattr(self, key), key, positive=True)


@dataclass(frozen=True)
class LinearSpring:
    body_a: str
    body_b: str
    stiffness: float
    rest_length: float

    def __post_init__(self):
        number(self.stiffness, 'stiffness', positive=True)
        number(self.rest_length, 'rest_length', nonnegative=True)


@dataclass(frozen=True)
class TorsionalSpring:
    joint: str
    stiffness: float
    rest_angle: float = 0.

    def __post_init__(self):
        number(self.stiffness, 'stiffness', positive=True)
        number(self.rest_angle, 'rest_angle')


@dataclass(frozen=True)
class Detent:
    joint: str
    pitch: float
    peak: float
    offset: float = 0.

    def __post_init__(self):
        number(self.pitch, 'pitch', positive=True)
        number(self.peak, 'peak', positive=True)
        number(self.offset, 'offset')


@dataclass(frozen=True)
class PassiveForces:
    magnets: tuple[Magnet, ...] = ()
    linear_springs: tuple[LinearSpring, ...] = ()
    torsional_springs: tuple[TorsionalSpring, ...] = ()
    detents: tuple[Detent, ...] = ()

    @classmethod
    def from_dict(cls, data):
        kinds = dict(magnets=Magnet, linear_springs=LinearSpring, torsional_springs=TorsionalSpring, detents=Detent)
        object_fields(data, kinds, 'passive_forces')
        groups = {}
        for name, rows in data.items():
            kind = kinds[name]
            for row in rows:
                object_fields(row, [f.name for f in fields(kind)], name)
            groups[name] = tuple(kind(**row) for row in rows)
        return cls(**groups)
