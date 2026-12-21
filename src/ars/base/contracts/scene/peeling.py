"""Cohesive rind on fixed fruit, or a blade shaving a rigid ellipsoid."""
from dataclasses import dataclass

from ars.base.contracts.scene.cutting import Blade
from ars.base.contracts.validate import identifier, number, vector


@dataclass(frozen=True)
class Nail:
    body: str
    tip: tuple
    radius: float = .008
    release_body: str = ''
    release_gap: float = .02

    def __post_init__(self):
        object.__setattr__(self, 'tip', vector(self.tip, 3, 'tip'))
        number(self.radius, 'radius', positive=True)


@dataclass(frozen=True)
class Rind:
    name: str
    position: tuple
    radius: float
    height: float
    roundness: float = 0.
    core_inset: tuple = (.0026, .0026)
    flesh_color: tuple = (1., .87, .55)
    collar: float = 0.
    adhesion: float = 6.
    strength: float = 4500.
    cell_size: float = .011
    anisotropy: float = 1.
    fibre: str = 'meridian'
    field: tuple = ()
    toughness_along: float = 130.
    toughness_across: float = 130.
    tensile_strength: float = 65000.
    seed: int = 0
    nails: tuple = ()
    puncture_force: float = .35
    stem_height: float = 0.
    color: tuple = (.96, .68, .05)

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'position', vector(self.position, 3, 'position'))
        object.__setattr__(self, 'flesh_color', vector(self.flesh_color, 3, 'flesh_color'))
        object.__setattr__(self, 'color', vector(self.color, 3, 'color'))
        object.__setattr__(self, 'core_inset', vector(self.core_inset, 2, 'core_inset', positive=True))
        object.__setattr__(self, 'nails', tuple(Nail(**n) if isinstance(n, dict) else n for n in self.nails))
        object.__setattr__(self, 'field', tuple(vector(v, 2, 'field') for v in self.field))
        for key in ('radius', 'height', 'adhesion', 'strength', 'cell_size', 'toughness_along',
                    'toughness_across', 'tensile_strength', 'puncture_force'):
            number(getattr(self, key), key, positive=True)
        if self.anisotropy < 1 or self.fibre not in ('axis', 'meridian', 'field') or (self.fibre == 'field' and not self.field):
            raise ValueError('rind requires anisotropy >= 1 and a fibre direction')
        if not 0 <= self.roundness <= 1 or not 0 <= self.collar < 1:
            raise ValueError('rind roundness or collar out of range')


@dataclass(frozen=True)
class Peeling:
    name: str
    body: str
    radii: tuple
    blade: Blade
    tool: str = 'peeler'
    thickness: float = .001
    max_depth: float = .002
    resistance: float = 300.
    tensile_strength: float = 65000.
    toughness_across: float = 130.
    seed: int = 0
    flesh_color: tuple = (1., .915, .672)
    skin_roughness: float = .29
    flesh_roughness: float = .255
    transmission: float = .055
    ior: float = 1.34
    grain: float = 1.
    cell_count: int = 65000
    edge_noise: float = .00012
    bevel_angle: float = .48
    color: tuple = (.72, .045, .015)

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'radii', vector(self.radii, 3, 'radii', positive=True))
        object.__setattr__(self, 'flesh_color', vector(self.flesh_color, 3, 'flesh_color'))
        object.__setattr__(self, 'color', vector(self.color, 3, 'color'))
        for key in ('thickness', 'max_depth', 'resistance', 'tensile_strength', 'toughness_across'):
            number(getattr(self, key), key, positive=True)
        if self.tool not in ('knife', 'peeler') or not isinstance(self.blade, Blade):
            raise ValueError('peeling requires a knife or peeler blade')
        if not self.body or self.body == self.blade.body or self.max_depth < self.thickness:
            raise ValueError('peeling needs distinct bodies and max_depth >= thickness')


def metrics(scene):
    if getattr(scene, 'peeling', None):
        return {scene.peeling.name + '_' + k for k in ('removed', 'strips', 'longest_m', 'depth_m', 'gouges', 'breaks')}
    if getattr(scene, 'cloth_uipc', None) and scene.cloth_uipc.rind:
        return {scene.cloth_uipc.rind.name + '_' + k for k in ('removed', 'pieces', 'largest', 'smallest', 'median', 'gouges', 'punctures')}
    return set()
