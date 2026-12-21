"""A region-filled PBF bath sharing rigid colliders with a porous FBA soft grid."""
from dataclasses import dataclass, fields

from .particles import ParticleEntity, parse_particles
from ..validate import number, object_fields


@dataclass(frozen=True)
class PorousBath:
    body: str
    liquid: ParticleEntity
    porosity: float
    wet_stiffness_ratio: float

    @classmethod
    def from_dict(cls, row):
        object_fields(row, (f.name for f in fields(cls)), 'porous_bath')
        liquid, = parse_particles({'particles': [row['liquid']]})['particles']
        return cls(**{**row, 'liquid': liquid})

    def check(self, scene):
        if scene.fba is None or self.body not in {s.name for s in scene.softs}:
            raise ValueError('porous_bath.body requires an FBA soft volume')
        if not 0 < number(self.porosity, 'porosity') < 1 or not 0 < number(self.wet_stiffness_ratio, 'wet_stiffness_ratio') < 1:
            raise ValueError('porosity and wet_stiffness_ratio must be in (0,1)')
        if self.liquid.material not in ('water', 'milk') or self.liquid.fill.region is None or self.liquid.max_age_s is not None:
            raise ValueError('porous_bath requires a region-filled PBF liquid without expiry')
