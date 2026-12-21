"""libuipc cloth and adhered films (SceneConfig.cloth_uipc): IPC shells owned by libuipc, mirrored rigid colliders,
optional soft substrates, and cohesive-zone adhered films (base.contracts.physics.cohesive).

The cloth is never a Newton particle. Each collider body's shapes become libuipc affine bodies (ABD): a fixed body
stays fixed, every other body is driven to its pose by a SoftTransformConstraint spring and gets the cloth's contact
wrench back (world.physics.backends.uipc.cloth). Contact only: no cloth vertex is ever attached to a body, except the rim of a
hooped fabric, which the hoop body clamps.

Hand embroidery uses the same block: `needles` are rigid bodies that libuipc owns (the robot holds them through its
collider fingers), each `threads` entry is a rod tied to a needle eye with an optional end knot, and a cloth with a
`pierce_force` is punctured by a pushed needle: the fibres part into a thread-sized slit that stays open, and the thread
slides through it with friction (world.physics.effects.uipc.stitching). The stitches it makes are backend-neutral
scene evidence (contracts.scene.stitches).

Adhered films (`films`, optionally on `soft_substrates`) are shells held to a rigid host body, the world or a soft
substrate by a runtime cohesive zone (contracts.physics.cohesive; optional tear seams and plastic bending); the
peel reaction goes back to a rigid host body (world.physics.effects.uipc.films). Never attach a cloth or film vertex
to a robot gripper: grasping is contact and friction only.
"""
from dataclasses import dataclass, field, fields
import math

from ars.base.contracts.scene.elastic_loop import ElasticLoop
from ars.base.contracts.scene.rebond import RebondSeam
from ars.base.contracts.scene.bags import Bag, Cargo
from ars.base.contracts.scene.deformables import ParticleSet
from ars.base.contracts.scene.paper import PAPER_PRESETS, PLASTIC_MODES, PlasticBending, ScoredCrease, paper_material
from ars.base.contracts.scene.peeling import Rind
from ars.base.contracts.scene.geometry import MeshSource
from ars.base.contracts.validate import identifier, number, object_fields, vector
from ars.base.contracts import solvers

TOLERANCES = ('tight', 'fast', 'stitch')
TRIANGULATIONS = ('default', 'alternating', 'union_jack')


# Fabric presets (simulation priors, not measured on a specific fabric): membrane stretch K [N/m], shear_young [Pa],
# bending κ [N·m], areal density [kg/m²], contact half thickness [m] and the axial needle force that punctures it [N].
# Each value can be overridden on the cloth.
FABRICS = {
    'zip_ldpe': dict(stretch_stiffness=9500., shear_young=2e8, bending=1.27e-6, areal_density=.0368,
                     thickness=2e-5, pierce_force=.3),
    'silicone_bladder': dict(stretch_stiffness=2500., shear_young=2e6, bending=2.1e-4, areal_density=1.1,
                             thickness=5e-4, pierce_force=1.),
    'cotton': dict(stretch_stiffness=600., shear_young=1.4e6, bending=5e-5, areal_density=.15, thickness=6e-5,
                   pierce_force=.25),
    'linen': dict(stretch_stiffness=900., shear_young=2e6, bending=8e-5, areal_density=.2, thickness=7e-5,
                  pierce_force=.35),
    'felt': dict(stretch_stiffness=300., shear_young=5e5, bending=2e-4, areal_density=.3, thickness=4e-4,
                 pierce_force=.5),
}
CLOTH_DEFAULTS = dict(areal_density=.3, stretch_stiffness=1100., shear_young=1e5, bending=4e-5)
FILM_SHAPES = ('rectangle', 'disk', 'polygon')
FILM_ZONES = ('full', 'rim')
TAB_SIDES = ('+x', '-x', '+y', '-y', 'corner_pp', 'corner_pm', 'corner_mp', 'corner_mm')
ANCHOR_EDGES = ('+x', '-x', '+y', '-y')
TEAR_KINDS = ('rim', 'line')
FILM_METRICS = ('peeled_fraction', 'film_detached', 'film_torn', 'torn_fraction',
                'readhered_area', 'readhered_fraction', 'bonded_area', 'bond_force_n', 'rebond_cycles',
                'peel_force_n', 'shear_force_n')

# Calibrated material presets for thin adhered films:
# - foil: aluminum/laminated foil seal (high membrane stiffness, StrainPlasticDiscreteShellBending for permanent curl)
# - pe_cling: thin PE cling/lidding film (compliant bending, smooth drape/curl on peel, glossy translucent tint)
# - pet_protector: stiff elastic PET screen protector (springs flat when released, reversible pressure-sensitive adhesion)
FILM_PRESETS = {
    'foil': dict(
        thickness=2.5e-4, areal_density=0.22, stretch_stiffness=8000., poisson=0.33, shear_young=2e6,
        bending=0.008, plastic_bending=True, plastic_yield=0.03, plastic_hardening=0.0,
        adhesion_gc=8.0, adhesion_sigma_max=6000.0, mode_mix_ratio=1.5,
        readhesion_ratio=0.0, readhesion_gap_m=0.002, color=(0.82, 0.84, 0.87),
    ),
    'pe_cling': dict(
        thickness=2.0e-4, areal_density=0.14, stretch_stiffness=2500., poisson=0.35, shear_young=4e5,
        bending=8e-5, plastic_bending=False, plastic_yield=0.0, plastic_hardening=0.0,
        adhesion_gc=6.0, adhesion_sigma_max=4500.0, mode_mix_ratio=1.6,
        readhesion_ratio=0.0, readhesion_gap_m=0.002, color=(0.90, 0.72, 0.28),
    ),
    'pet_protector': dict(
        thickness=3.5e-4, areal_density=0.35, stretch_stiffness=15000., poisson=0.35, shear_young=4e6,
        bending=8e-3, plastic_bending=False, plastic_yield=0.0, plastic_hardening=0.0,
        adhesion_gc=4.5, adhesion_sigma_max=3500.0, mode_mix_ratio=1.8,
        readhesion_ratio=0.65, readhesion_gap_m=0.0025, color=(0.76, 0.86, 0.94),
    ),
}


FILM_OPTICS = {
    'foil': dict(transmission=0.),
    'pe_cling': dict(transmission=.96, ior=1.51),
    'pet_protector': dict(transmission=.96, ior=1.57),
}


@dataclass(frozen=True)
class UipcCloth:
    """One shell. A grid lies in its local XY plane from the corner `position` (size [m], cells per side); a disk
    (`radius` [m], mean `edge` length [m]) is centred on `position`; a mesh `surface` is read in its own frame.
    `quaternion` (x, y, z, w) turns any of them about `position`; the local +Z side is the front.

    Material (calibrated on the stage-2 drop scene, 0.06 m overhang droop about -33 mm):
    stretch_stiffness K = E·2r/(1-ν²) [N/m] (membrane), shear_young [Pa], bending κ [N·m] (DiscreteShellBending),
    thickness r = contact half thickness [m] (default min(1 mm, 0.15 × mean edge)); areal_density [kg/m²].
    `fabric` (FABRICS) fills every material value left unset; its pierce_force is the typical value to give.

    Embroidery (grid or disk only): `hoop` names a scene body that clamps the outer rim (the rim follows it and the
    clamp load goes back to it); `pretension` is the biaxial strain the hoop holds (the rest shape is that much
    smaller). `pierce_force` [N] makes the cloth punctureable by needles; the slit rests `slit_gap` wide (default: the
    widest thread or needle and its contact distances fit) and about 2.5 default gaps long; a needle within
    `reuse_radius` of an earlier hole goes through that hole. `pattern` is a drawn line, points [m]
    in the local XY plane relative to `position` (unstrained, as on the hooped fabric), drawn in `pattern_color`; stitch
    goals measure against it with `pattern_tolerance` [m]."""
    name: str
    position: tuple
    size: tuple | None = None
    cells: tuple | None = None
    surface: MeshSource | None = None
    radius: float | None = None
    edge: float | None = None
    quaternion: tuple = (0., 0., 0., 1.)
    fabric: str | None = None
    areal_density: float | None = None
    stretch_stiffness: float | None = None
    poisson: float = .3
    shear_young: float | None = None
    bending: float | None = None
    thickness: float | None = None
    color: tuple | None = None
    back_color: tuple | None = None
    triangulation: str = 'default'
    plastic_bending: PlasticBending | None = None
    creases: tuple = ()
    hoop: str | None = None
    pretension: float = 0.
    pierce_force: float | None = None
    slit_gap: float | None = None
    reuse_radius: float = 1.5e-3
    pattern: tuple | None = None
    pattern_tolerance: float = 1e-3
    pattern_color: tuple = (.15, .2, .55)
    sets: tuple = ()
    fixed_sets: tuple = ()

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'position', vector(self.position, 3, 'position'))
        object.__setattr__(self, 'quaternion', vector(self.quaternion, 4, 'quaternion'))
        if abs(sum(v*v for v in self.quaternion)-1.) > 1e-6:
            raise ValueError('cloth_uipc cloth quaternion must be normalized')
        shapes = [self.surface is not None, self.radius is not None, self.size is not None or self.cells is not None]
        if sum(shapes) != 1:
            raise ValueError('cloth_uipc cloth: give exactly one of size/cells, radius/edge or surface')
        if self.radius is not None:
            number(self.radius, 'radius', positive=True)
            number(self.edge, 'edge', positive=True)
            if self.edge > self.radius / 2:
                raise ValueError('cloth_uipc disk: edge must be at most half the radius')
        elif self.edge is not None:
            raise ValueError('cloth_uipc edge belongs to a disk cloth (radius)')
        elif self.surface is None:
            object.__setattr__(self, 'size', vector(self.size, 2, 'size', positive=True))
            if (not isinstance(self.cells, (tuple, list)) or len(self.cells) != 2
                    or any(type(v) is not int or v < 1 for v in self.cells)):
                raise ValueError('cloth_uipc cells must be two positive integers')
            object.__setattr__(self, 'cells', tuple(self.cells))
        elif not isinstance(self.surface, MeshSource):
            raise ValueError('cloth_uipc mesh cloth requires a MeshSource surface')
        preset = {}
        if self.fabric is not None:
            if self.fabric not in FABRICS:
                raise ValueError(f'cloth_uipc fabric: one of {sorted(FABRICS)}')
            preset = FABRICS[self.fabric]
        for key, default in CLOTH_DEFAULTS.items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, preset.get(key, default))
        if self.thickness is None and 'thickness' in preset:
            object.__setattr__(self, 'thickness', preset['thickness'])
        for key in ('areal_density', 'stretch_stiffness', 'shear_young'):
            number(getattr(self, key), key, positive=True)
        number(self.bending, 'bending', nonnegative=True)
        number(self.poisson, 'poisson', nonnegative=True)
        if self.poisson >= .5:
            raise ValueError('poisson: must be below 0.5')
        if self.thickness is not None:
            number(self.thickness, 'thickness', positive=True)
        if self.triangulation not in TRIANGULATIONS:
            raise ValueError(f'cloth_uipc triangulation: one of {TRIANGULATIONS}')
        if (self.surface is not None or self.radius is not None) and self.triangulation != 'default':
            raise ValueError('cloth_uipc triangulation applies only to grid cloths')
        if self.color is not None:
            object.__setattr__(self, 'color', vector(self.color, 3, 'color'))
        if self.back_color is not None:
            object.__setattr__(self, 'back_color', vector(self.back_color, 3, 'back_color'))
        if self.plastic_bending is not None:
            if not isinstance(self.plastic_bending, PlasticBending):
                raise ValueError('cloth_uipc plastic_bending: expected PlasticBending')
            if self.bending <= 0:
                raise ValueError('cloth_uipc plastic_bending requires positive bending stiffness')
        if not isinstance(self.creases, (tuple, list)) or not all(isinstance(c, ScoredCrease) for c in self.creases):
            raise ValueError('cloth_uipc creases: expected a sequence of ScoredCrease')
        object.__setattr__(self, 'creases', tuple(self.creases))
        if self.hoop is not None and (not isinstance(self.hoop, str) or not self.hoop):
            raise ValueError('cloth_uipc hoop: expected a body label')
        number(self.pretension, 'pretension', nonnegative=True)
        if self.pretension >= .2:
            raise ValueError('cloth_uipc pretension: must be below 0.2')
        if self.pretension and self.hoop is None:
            raise ValueError('cloth_uipc pretension needs a hoop that holds it')
        for key in ('pierce_force', 'slit_gap'):
            if getattr(self, key) is not None:
                number(getattr(self, key), key, positive=True)
        number(self.reuse_radius, 'reuse_radius', positive=True)
        number(self.pattern_tolerance, 'pattern_tolerance', positive=True)
        object.__setattr__(self, 'pattern_color', vector(self.pattern_color, 3, 'pattern_color'))
        if (self.pierce_force is not None or self.hoop is not None or self.pattern is not None) and self.surface is not None:
            raise ValueError('cloth_uipc hoop, pierce_force and pattern need a flat grid or disk cloth')
        if self.pattern is not None:
            if not isinstance(self.pattern, (tuple, list)) or len(self.pattern) < 2:
                raise ValueError('cloth_uipc pattern: expected at least two points')
            points = tuple(vector(p, 2, 'pattern point') for p in self.pattern)
            if any(math.dist(a, b) <= 0. for a, b in zip(points, points[1:])):
                raise ValueError('cloth_uipc pattern: repeated point')
            object.__setattr__(self, 'pattern', points)
        if not isinstance(self.sets, (tuple, list)) or not all(isinstance(s, ParticleSet) for s in self.sets):
            raise ValueError('cloth_uipc sets: expected ParticleSet entries')
        object.__setattr__(self, 'sets', tuple(self.sets))
        names = {s.name for s in self.sets}
        if len(names) != len(self.sets):
            raise ValueError('cloth_uipc: duplicate particle set')
        if not isinstance(self.fixed_sets, (tuple, list)) or any(not isinstance(s, str) or s not in names for s in self.fixed_sets):
            raise ValueError('cloth_uipc fixed_sets must name declared sets')
        object.__setattr__(self, 'fixed_sets', tuple(self.fixed_sets))

    @property
    def pierceable(self):
        return self.pierce_force is not None

    @classmethod
    def from_dict(cls, row):
        allowed = {f.name for f in fields(cls)} | {'preset', 'gsm'}
        object_fields(row, allowed, 'cloth_uipc cloth')
        row = dict(row)
        preset, gsm = row.pop('preset', None), row.pop('gsm', None)
        defaults = {}
        if preset is not None:
            if preset not in PAPER_PRESETS:
                raise ValueError(f'cloth_uipc preset: one of {tuple(PAPER_PRESETS)}')
            defaults.update(PAPER_PRESETS[preset])
        if gsm is not None:
            defaults.update(paper_material(gsm))
        if (row.get('surface') is not None or row.get('radius') is not None) and 'triangulation' not in row:
            defaults.pop('triangulation', None)
        merged = {**defaults, **row}
        if merged.get('surface') is not None and not isinstance(merged['surface'], MeshSource):
            object_fields(merged['surface'], (f.name for f in fields(MeshSource)), 'cloth_uipc surface')
            merged['surface'] = MeshSource(**merged['surface'])
        if 'sets' in merged and merged['sets'] is not None:
            merged['sets'] = tuple(s if isinstance(s, ParticleSet) else
                                   (object_fields(s, (f.name for f in fields(ParticleSet)), 'cloth_uipc set') or ParticleSet(**s))
                                   for s in merged['sets'])
        pb = merged.get('plastic_bending')
        if pb is not None and not isinstance(pb, PlasticBending):
            merged['plastic_bending'] = PlasticBending.from_dict(pb)
        if 'creases' in merged and merged['creases'] is not None:
            merged['creases'] = tuple(c if isinstance(c, ScoredCrease) else ScoredCrease.from_dict(c)
                                      for c in merged['creases'])
        return cls(**merged)


@dataclass(frozen=True)
class FilmTab:
    """Unbonded pull tab protruding from a film edge or corner so a robot gripper can pinch it by friction."""
    side: str = '+x'
    length: float = 0.022
    width: float = 0.026
    lift_angle_deg: float = 18.0
    position_frac: float = 0.5

    def __post_init__(self):
        if self.side not in TAB_SIDES:
            raise ValueError(f'film tab side: one of {TAB_SIDES}')
        number(self.length, 'tab length', positive=True)
        number(self.width, 'tab width', positive=True)
        number(self.lift_angle_deg, 'tab lift_angle_deg')
        if not -60.0 <= self.lift_angle_deg <= 85.0:
            raise ValueError('tab lift_angle_deg: must be in [-60, 85]')
        number(self.position_frac, 'tab position_frac', nonnegative=True)
        if self.position_frac > 1.0:
            raise ValueError('tab position_frac: must be in [0, 1]')


@dataclass(frozen=True)
class FilmTearLine:
    """Optional breakable tear seam along a container rim or across the sheet (CohesiveSeam)."""
    kind: str = 'rim'
    gc: float = 10.0
    sigma_max: float = 7000.0
    offset_m: float = 0.008

    def __post_init__(self):
        if self.kind not in TEAR_KINDS:
            raise ValueError(f'film tear_line kind: one of {TEAR_KINDS}')
        number(self.gc, 'tear_line gc', positive=True)
        number(self.sigma_max, 'tear_line sigma_max', positive=True)
        number(self.offset_m, 'tear_line offset_m', positive=True)


@dataclass(frozen=True)
class UipcSoftSubstrate:
    """Deformable StableNeoHookean substrate inside libuipc so an adhered film can bond to a soft surface."""
    name: str
    position: tuple
    size: tuple
    cells: tuple = (6, 6, 2)
    quaternion: tuple = (0., 0., 0., 1.)
    young: float = 8e4
    poisson: float = 0.42
    density: float = 600.0
    fixed_bottom: bool = True
    color: tuple | None = (0.38, 0.42, 0.48)

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'position', vector(self.position, 3, 'position'))
        object.__setattr__(self, 'size', vector(self.size, 3, 'size', positive=True))
        object.__setattr__(self, 'quaternion', vector(self.quaternion, 4, 'quaternion'))
        if abs(sum(v*v for v in self.quaternion) - 1.) > 1e-6:
            raise ValueError('soft_substrate quaternion must be normalized')
        if (not isinstance(self.cells, (tuple, list)) or len(self.cells) != 3
                or any(type(v) is not int or v < 1 for v in self.cells)):
            raise ValueError('soft_substrate cells must be three positive integers')
        object.__setattr__(self, 'cells', tuple(self.cells))
        number(self.young, 'soft_substrate young', positive=True)
        number(self.poisson, 'soft_substrate poisson', nonnegative=True)
        if self.poisson >= 0.495:
            raise ValueError('soft_substrate poisson: must be below 0.495')
        number(self.density, 'soft_substrate density', positive=True)
        if type(self.fixed_bottom) is not bool:
            raise ValueError('soft_substrate fixed_bottom: expected boolean')
        if self.color is not None:
            object.__setattr__(self, 'color', vector(self.color, 3, 'color'))


@dataclass(frozen=True)
class UipcFilm:
    """Thin adhered film on a rigid body, world surface, or UipcSoftSubstrate.

    `position` is the film centre on the host surface (world frame at t=0); `quaternion` (x, y, z, w) rotates the
    local XY plane (+Z = outward normal away from host). Material defaults come from `FILM_PRESETS[material]`
    and any explicitly supplied numeric field overrides the preset.
    """
    name: str
    host_body: str
    position: tuple
    shape: str = 'rectangle'
    size: tuple | None = None
    radius: float | None = None
    outline: tuple | None = None
    cells: tuple = (12, 12)
    quaternion: tuple = (0., 0., 0., 1.)
    material: str = 'pe_cling'
    adhesion_zone: str = 'full'
    rim_width: float = 0.012
    anchor_edge: str | None = None
    tab: FilmTab | None = None
    tear_line: FilmTearLine | None = None
    thickness: float | None = None
    areal_density: float | None = None
    stretch_stiffness: float | None = None
    poisson: float | None = None
    shear_young: float | None = None
    bending: float | None = None
    plastic_bending: bool | None = None
    plastic_yield: float | None = None
    plastic_hardening: float | None = None
    adhesion_gc: float | None = None
    adhesion_sigma_max: float | None = None
    mode_mix_ratio: float | None = None
    readhesion_ratio: float | None = None
    readhesion_gap_m: float | None = None
    clearance: float | None = None
    color: tuple | None = None
    back_color: tuple | None = None
    double_sided: bool = False
    rebond: RebondSeam | None = None

    def __repr__(self):
        # Fixed-topology checkpoints fingerprint this repr. Keep legacy films byte-compatible.
        args = (f'{f.name}={getattr(self, f.name)!r}' for f in fields(self) if f.name != 'rebond' or self.rebond)
        return f'{type(self).__qualname__}({", ".join(args)})'

    def __post_init__(self):
        identifier(self.name)
        if not isinstance(self.host_body, str) or not self.host_body:
            raise ValueError('film host_body: expected a body label, world, or soft substrate name')
        object.__setattr__(self, 'position', vector(self.position, 3, 'film position'))
        object.__setattr__(self, 'quaternion', vector(self.quaternion, 4, 'film quaternion'))
        if abs(sum(v*v for v in self.quaternion) - 1.) > 1e-6:
            raise ValueError('film quaternion must be normalized')
        if self.rebond and (self.tear_line or self.anchor_edge):
            raise ValueError('a rebond patch requires detachable film sites without a tear line or fixed edge')
        if self.shape not in FILM_SHAPES:
            raise ValueError(f'film shape: one of {FILM_SHAPES}')
        if self.shape == 'rectangle':
            object.__setattr__(self, 'size', vector(self.size, 2, 'film size', positive=True))
            if self.radius is not None or self.outline is not None:
                raise ValueError('rectangle film takes size, not radius/outline')
        elif self.shape == 'disk':
            number(self.radius, 'film radius', positive=True)
            if self.size is not None or self.outline is not None:
                raise ValueError('disk film takes radius, not size/outline')
        else:
            if not isinstance(self.outline, (tuple, list)) or len(self.outline) < 3:
                raise ValueError('polygon film requires outline with at least 3 [x, y] points')
            pts = tuple(vector(p, 2, 'film outline point') for p in self.outline)
            object.__setattr__(self, 'outline', pts)
            if self.size is not None or self.radius is not None:
                raise ValueError('polygon film takes outline, not size/radius')
        if (not isinstance(self.cells, (tuple, list)) or len(self.cells) != 2
                or any(type(v) is not int or v < 2 for v in self.cells)):
            raise ValueError('film cells must be two integers >= 2')
        object.__setattr__(self, 'cells', tuple(self.cells))
        if self.material not in FILM_PRESETS:
            raise ValueError(f'film material: one of {tuple(FILM_PRESETS)}')
        if self.adhesion_zone not in FILM_ZONES:
            raise ValueError(f'film adhesion_zone: one of {FILM_ZONES}')
        number(self.rim_width, 'film rim_width', positive=True)
        if self.anchor_edge is not None and self.anchor_edge not in ANCHOR_EDGES:
            raise ValueError(f'film anchor_edge: one of {ANCHOR_EDGES}')
        if self.tab is not None and not isinstance(self.tab, FilmTab):
            raise ValueError('film tab: expected FilmTab')
        if self.tear_line is not None and not isinstance(self.tear_line, FilmTearLine):
            raise ValueError('film tear_line: expected FilmTearLine')
        for key in ('thickness', 'areal_density', 'stretch_stiffness', 'shear_young',
                    'adhesion_gc', 'adhesion_sigma_max', 'mode_mix_ratio', 'readhesion_gap_m'):
            val = getattr(self, key)
            if val is not None:
                number(val, f'film {key}', positive=True)
        for key in ('bending', 'poisson', 'plastic_yield', 'plastic_hardening', 'readhesion_ratio', 'clearance'):
            val = getattr(self, key)
            if val is not None:
                number(val, f'film {key}', nonnegative=True)
        if self.poisson is not None and self.poisson >= 0.5:
            raise ValueError('film poisson: must be below 0.5')
        if self.readhesion_ratio is not None and self.readhesion_ratio > 1.0:
            raise ValueError('film readhesion_ratio: must be in [0, 1]')
        if self.plastic_bending is not None and type(self.plastic_bending) is not bool:
            raise ValueError('film plastic_bending: expected boolean')
        if self.color is not None:
            object.__setattr__(self, 'color', vector(self.color, 3, 'film color'))
        if self.back_color is not None:
            object.__setattr__(self, 'back_color', vector(self.back_color, 3, 'film back_color'))
        if type(self.double_sided) is not bool:
            raise ValueError('film double_sided: expected boolean')

    def resolved(self) -> dict:
        """Preset material parameters merged with explicit overrides."""
        out = dict(FILM_PRESETS[self.material])
        for key in list(out):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        return out


@dataclass(frozen=True)
class UipcCollider:
    """A scene body the cloth or film touches: `body` is a Newton body label (an object, a robot link) or 'world' for the
    static shapes; `shapes` narrows it to these shape labels (default: every colliding shape of the body). `friction`
    is its friction with the cloth, threads, needles and knots."""
    body: str
    shapes: tuple = ()
    friction: float = .5

    def __post_init__(self):
        if not isinstance(self.body, str) or not self.body:
            raise ValueError('cloth_uipc collider body: expected a body label')
        if not isinstance(self.shapes, (tuple, list)) or any(not isinstance(s, str) or not s for s in self.shapes):
            raise ValueError('cloth_uipc collider shapes: expected shape labels')
        object.__setattr__(self, 'shapes', tuple(self.shapes))
        number(self.friction, 'collider friction', nonnegative=True)


@dataclass(frozen=True)
class UipcNeedle:
    """A sewing needle libuipc owns: a straight tapered rigid shaft from its eye at `position` [m] to the tip `length`
    [m] along local +Z of `quaternion`. Hands hold it through their collider shapes (contact and friction only).
    `friction` is its friction with the cloth (polished steel glides)."""
    name: str
    position: tuple
    quaternion: tuple = (0., 0., 0., 1.)
    length: float = .04
    diameter: float = 6.4e-4
    density: float = 7800.
    friction: float = .04
    color: tuple = (.75, .76, .78)

    def __post_init__(self):
        identifier(self.name)
        object.__setattr__(self, 'position', vector(self.position, 3, 'needle position'))
        object.__setattr__(self, 'quaternion', vector(self.quaternion, 4, 'needle quaternion'))
        if abs(sum(v*v for v in self.quaternion)-1.) > 1e-6:
            raise ValueError('cloth_uipc needle quaternion must be normalized')
        for key in ('length', 'diameter', 'density'):
            number(getattr(self, key), 'needle ' + key, positive=True)
        if self.length < 10 * self.diameter:
            raise ValueError('cloth_uipc needle: length must be at least ten diameters')
        number(self.friction, 'needle friction', nonnegative=True)
        object.__setattr__(self, 'color', vector(self.color, 3, 'needle color'))


@dataclass(frozen=True)
class UipcThread:
    """A thread (rod) tied to the eye of `needle`: `length` [m], `diameter` [m], `segments` (default one per 2 mm),
    axial `young` [Pa], rod `bending` modulus [Pa], `density` [kg/m³]. It starts straight from the eye along
    `direction` (default: behind the needle, opposite its tip). `knot` is the diameter [m] of the stopper knot at the
    free end (0: no knot). `friction` with the cloth, `self_friction` with itself."""
    name: str
    needle: str
    length: float = .15
    diameter: float = 7.6e-4
    segments: int | None = None
    young: float = 2.5e8
    bending: float = 8e6
    density: float = 1300.
    friction: float = .14
    self_friction: float = .3
    knot: float = 3e-3
    direction: tuple | None = None
    color: tuple = (.85, .25, .5)

    def __post_init__(self):
        identifier(self.name)
        identifier(self.needle)
        for key in ('length', 'diameter', 'young', 'density'):
            number(getattr(self, key), 'thread ' + key, positive=True)
        number(self.bending, 'thread bending', nonnegative=True)
        for key in ('friction', 'self_friction', 'knot'):
            number(getattr(self, key), 'thread ' + key, nonnegative=True)
        if self.segments is None:
            object.__setattr__(self, 'segments', max(4, round(self.length / 2e-3)))
        if type(self.segments) is not int or self.segments < 4:
            raise ValueError('cloth_uipc thread segments: integer of at least 4')
        if self.length / self.segments < self.diameter:
            raise ValueError('cloth_uipc thread: segments shorter than the diameter')
        if self.knot and self.knot <= 2 * self.diameter:
            raise ValueError('cloth_uipc thread knot: must be wider than two thread diameters')
        if self.direction is not None:
            direction = vector(self.direction, 3, 'thread direction')
            if math.hypot(*direction) <= 0.:
                raise ValueError('cloth_uipc thread direction: zero vector')
            object.__setattr__(self, 'direction', direction)
        object.__setattr__(self, 'color', vector(self.color, 3, 'thread color'))


@dataclass(frozen=True)
class ClothUipcConfig:
    """libuipc settings. `tolerance` 'tight' (default) converges Newton to 1e-4 m/s: contact forces fed back to the
    bodies are right. 'fast' (velocity_tol 0.5 m/s) is 2-4x faster and only for visual runs: its force readout can
    have the wrong sign. 'stitch' (velocity_tol 1e-3 m/s, at most 64 Newton iterations) is the default of embroidery
    scenes (needles, threads, hoops, pierceable cloths): mm-scale needle contact does not converge to 1e-4 in time. The libuipc step is at most `max_dt` (s); a control step runs ceil(control dt / max_dt) of them.
    Mirrored bodies: `proxy_stiffness` K [N/m] and `proxy_mass` [kg] per shape set the driving spring (its strength
    is K·dt²/m, libuipc's constraint energy has no dt²); rotation is `proxy_rotation_factor` times stiffer.
    `clamp_stiffness` [N/m] per rim vertex holds a hooped fabric to its hoop.
    Adhered films: `films` (UipcFilm) and the deformable `soft_substrates` they may sit on; a scene needs a cloth or a
    film. Films keep a fixed topology: they cannot share a scene with needles, threads or hooped fabric.
    A `rind` (contracts.scene.peeling) builds its own fixed core and skin cells: it takes no cloths, films, cargo,
    needles or threads."""
    cloths: tuple = ()
    colliders: tuple = ()
    needles: tuple = ()
    threads: tuple = ()
    films: tuple = ()
    soft_substrates: tuple = ()
    cloth_friction: float = .3
    ground: bool = True
    d_hat: float | None = None
    max_dt: float = 1. / 120.
    tolerance: str | None = None
    proxy_stiffness: float = 2000.
    proxy_mass: float = .01
    proxy_rotation_factor: float = 1e4
    contact_resistance: float = 1e8
    clamp_stiffness: float = 200.
    cargo: tuple = ()
    auto_colliders: bool = True
    collider_friction: float = .5
    rind: Rind | None = None
    liquid_shell: str | None = None
    elastic_loops: tuple = field(default=(), repr=False)

    def __post_init__(self):
        if not isinstance(self.cloths, (tuple, list)) or not all(isinstance(c, (UipcCloth, Bag)) for c in self.cloths):
            raise ValueError('cloth_uipc: invalid cloths')
        if self.rind is not None and (not isinstance(self.rind, Rind) or self.cloths or self.films
                                      or self.soft_substrates or self.cargo or self.needles or self.threads):
            raise ValueError('rind generates its own cloths')
        object.__setattr__(self, 'cloths', tuple(self.cloths))
        for key, kind in (('colliders', UipcCollider), ('needles', UipcNeedle), ('threads', UipcThread), ('cargo', Cargo),
                          ('films', UipcFilm), ('soft_substrates', UipcSoftSubstrate), ('elastic_loops', ElasticLoop)):
            value = getattr(self, key)
            if not isinstance(value, (tuple, list)) or not all(isinstance(c, kind) for c in value):
                raise ValueError(f'cloth_uipc: invalid {key}')
            object.__setattr__(self, key, tuple(value))
        if self.elastic_loops and (self.embroidery or self.rind):
            raise ValueError('elastic loops require a fixed-topology rod or shell scene')
        if self.elastic_loops and self.d_hat is None:
            object.__setattr__(self, 'd_hat', .2 * min(loop.radius for loop in self.elastic_loops))
        if not self.cloths and not self.films and not self.rind and not self.elastic_loops:
            raise ValueError('cloth_uipc: at least one cloth or film required')
        if len({c.name for c in self.cloths}) != len(self.cloths):
            raise ValueError('cloth_uipc: duplicate cloth name')
        names = [c.name for c in (*self.cloths, *self.needles, *self.threads, *self.cargo, *self.films,
                                  *self.soft_substrates, *self.elastic_loops)]
        if len(set(names)) != len(names):
            raise ValueError('cloth_uipc: duplicate cloth, film, substrate, needle, thread or cargo name')
        if self.cargo and self.embroidery:
            raise ValueError('cloth_uipc cargo cannot share a scene with needles, threads or hooped fabric')
        if (self.films or self.soft_substrates) and self.embroidery:
            raise ValueError('cloth_uipc films cannot share a scene with needles, threads or hooped fabric')
        if len({c.body for c in self.colliders}) != len(self.colliders):
            raise ValueError('cloth_uipc: duplicate collider body')
        needles = {n.name for n in self.needles}
        if any(t.needle not in needles for t in self.threads):
            raise ValueError('cloth_uipc thread: unknown needle')
        if len({t.needle for t in self.threads}) != len(self.threads):
            raise ValueError('cloth_uipc: one thread per needle')
        if self.threads and not any(c.pierceable for c in self.cloths):
            raise ValueError('cloth_uipc threads need a cloth with a pierce_force')
        hoops = {c.hoop for c in self.cloths if c.hoop is not None}
        if hoops & {c.body for c in self.colliders}:
            raise ValueError('cloth_uipc: a hoop body clamps its cloth and cannot also be a collider')
        if type(self.ground) is not bool:
            raise ValueError('cloth_uipc ground: expected a boolean')
        if self.tolerance is None:
            object.__setattr__(self, 'tolerance', 'stitch' if self.embroidery else 'tight')
        if self.tolerance not in TOLERANCES:
            raise ValueError(f'cloth_uipc tolerance: one of {TOLERANCES}')
        number(self.cloth_friction, 'cloth_friction', nonnegative=True)
        for key in ('max_dt', 'proxy_stiffness', 'proxy_mass', 'proxy_rotation_factor', 'contact_resistance',
                    'clamp_stiffness'):
            number(getattr(self, key), key, positive=True)
        if self.d_hat is not None:
            number(self.d_hat, 'd_hat', positive=True)
        if type(self.auto_colliders) is not bool:
            raise ValueError('cloth_uipc auto_colliders: expected a boolean')
        number(self.collider_friction, 'collider_friction', nonnegative=True)
        if self.liquid_shell is not None:
            if not isinstance(self.liquid_shell, str) or not self.liquid_shell:
                raise ValueError('cloth_uipc liquid_shell: expected a cloth name')
            if self.liquid_shell not in {c.name for c in self.cloths}:
                raise ValueError(f'cloth_uipc liquid_shell: unknown cloth {self.liquid_shell!r}')
            if self.embroidery:
                raise ValueError('cloth_uipc liquid_shell cannot share a scene with needles, threads or hooped fabric')

    def checkpoint_key(self):
        """Preserve the config identity of saved scenes that predate rods."""
        return repr((self, self.elastic_loops)) if self.elastic_loops else repr(self)

    @property
    def embroidery(self):
        """True when the cloth topology or attachments can change (needles, threads, hoops): the effect then rebuilds
        its libuipc world from its own state instead of dumping it."""
        return bool(self.needles or self.threads or any(c.hoop is not None or c.pierceable for c in self.cloths))

    @classmethod
    def from_dict(cls, data):
        object_fields(data, (f.name for f in fields(cls)), 'cloth_uipc')
        if data.get('rind') is not None:
            data = {**data, 'rind': Rind(**data['rind'])}
        cloths = []
        for row in data.get('cloths', ()):
            if row.get('kind') == 'bag':
                object_fields(row, (f.name for f in fields(Bag)), 'cloth_uipc bag')
                cloths.append(Bag(**row))
                continue
            cloths.append(UipcCloth.from_dict(row))
        parsed = dict(cloths=tuple(cloths))
        for key, kind in (('colliders', UipcCollider), ('needles', UipcNeedle), ('threads', UipcThread), ('cargo', Cargo),
                          ('elastic_loops', ElasticLoop)):
            rows = []
            for row in data.get(key, ()):
                object_fields(row, (f.name for f in fields(kind)), 'cloth_uipc ' + key.rstrip('s'))
                rows.append(kind(**row))
            parsed[key] = tuple(rows)
        films = []
        for row in data.get('films', ()):
            object_fields(row, (f.name for f in fields(UipcFilm)), 'cloth_uipc film')
            row = dict(row)
            if row.get('tab') is not None:
                object_fields(row['tab'], (f.name for f in fields(FilmTab)), 'film tab')
                row['tab'] = FilmTab(**row['tab'])
            if row.get('tear_line') is not None:
                object_fields(row['tear_line'], (f.name for f in fields(FilmTearLine)), 'film tear_line')
                row['tear_line'] = FilmTearLine(**row['tear_line'])
            if row.get('rebond') is not None:
                row['rebond'] = RebondSeam(**row['rebond'])
            films.append(UipcFilm(**row))
        substrates = []
        for row in data.get('soft_substrates', ()):
            object_fields(row, (f.name for f in fields(UipcSoftSubstrate)), 'cloth_uipc soft_substrate')
            substrates.append(UipcSoftSubstrate(**row))
        parsed.update(films=tuple(films), soft_substrates=tuple(substrates))
        return cls(**{**data, **parsed})


PBF_LIQUID_MATERIALS = ('water', 'milk')


def check_cloth_uipc(scene):
    """Combinations SceneConfig accepts with cloth_uipc: one MuJoCo rigid world, optional particles (PBF/MPM,
    surface fluids). Two-way LiquidShell coupling activates only when cloth_uipc.liquid_shell names a cloth."""
    config = scene.cloth_uipc
    if config is None:
        return
    if not isinstance(config, ClothUipcConfig):
        raise ValueError('invalid cloth_uipc')
    solvers.check_cloth_uipc(scene)
    cut = {c.name for c in scene.cuttables}
    if cut:
        attached = [f.host_body for f in config.films] + [getattr(c, 'hoop', None) for c in config.cloths]
        if config.rind:
            attached.extend(b for n in config.rind.nails for b in (n.body, n.release_body))
        for collider in config.colliders:
            if collider.body in cut and set(collider.shapes) - {collider.body + '/collision'}:
                raise ValueError('cuttable cloth colliders must select the collision hulls of the body')
        if cut.intersection(attached):
            raise ValueError('a cloth attachment or film host must remain a single body across cuts')
        if (any(getattr(c, 'plastic_bending', None) for c in config.cloths)
                or any(f.resolved()['plastic_bending'] for f in config.films)):
            raise ValueError('rigid cutting cannot carry libuipc plastic hinge history across changing colliders')
    if any(e.material == 'filled_shell' for e in scene.particles):
        raise ValueError('cloth_uipc cannot be combined with filled_shell particles')
    if config.liquid_shell is not None:
        if not any(e.material in PBF_LIQUID_MATERIALS for e in scene.particles):
            raise ValueError('cloth_uipc liquid_shell requires PBF liquid particles (water or milk)')
    if (scene.cloths or scene.softs or scene.rods or scene.host or scene.one_way or scene.fba
            or scene.fba_coupling):
        raise ValueError('cloth_uipc cannot be combined with Newton cloth or soft bodies, rods, Host, OneWay or FBA')
