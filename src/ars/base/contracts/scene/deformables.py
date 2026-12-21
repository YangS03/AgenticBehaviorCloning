"""Deformable entities of a scene: cloth grids and meshes, soft volumes, rods, particle sets and their contact."""
from dataclasses import dataclass, fields
from ars.base.contracts.scene.geometry import MeshSource
from ars.base.contracts.validate import identifier, number, object_fields, vector


@dataclass(frozen=True)
class ClothSlab:
    thickness: float
    core_shear_modulus: float
    core_lame_lambda: float
    core_damping: float

    def __post_init__(self):
        number(self.thickness, "slab thickness", positive=True)
        for key in ("core_shear_modulus", "core_lame_lambda", "core_damping"):
            number(getattr(self, key), key, nonnegative=True)


@dataclass(frozen=True)
class ParticleSet:
    name: str
    indices: tuple[int, ...] | None = None
    axis: int | None = None
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        identifier(self.name)
        if self.indices is not None:
            if any(v is not None for v in (self.axis,self.lower,self.upper)):raise ValueError("indices and band are exclusive")
            if not isinstance(self.indices,(list,tuple)) or not self.indices or any(type(i) is not int or i<0 for i in self.indices):
                raise ValueError("particle indices must be nonempty nonnegative integers")
            if len(set(self.indices))!=len(self.indices):raise ValueError("duplicate particle index")
            object.__setattr__(self,"indices",tuple(self.indices))
        else:
            if type(self.axis) is not int or self.axis not in (0,1,2):raise ValueError("particle band axis must be 0,1,2")
            number(self.lower,"particle band lower");number(self.upper,"particle band upper")
            if self.lower>self.upper:raise ValueError("particle band is reversed")


@dataclass(frozen=True)
class ClothGrid:
    name: str
    position: tuple[float,float,float]
    size: tuple[float,float]
    cells: tuple[int,int]
    areal_density: float
    particle_radius: float
    tri_ke: float
    tri_ka: float
    tri_kd: float
    edge_ke: float
    edge_kd: float
    quaternion: tuple[float,float,float,float]=(0.,0.,0.,1.)
    zero_rest_angle: bool | None = None
    slab: ClothSlab | None = None
    surface: MeshSource | None = None
    sets: tuple[ParticleSet, ...] = ()
    fixed_sets: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.name)
        for key,n in (("position",3),("quaternion",4)):
            object.__setattr__(self,key,vector(getattr(self,key),n,key,positive=key=="size"))
        if abs(sum(v*v for v in self.quaternion)-1.)>1e-6:raise ValueError("cloth quaternion must be normalized")
        if self.surface is None:
            object.__setattr__(self, "size", vector(self.size, 2, "size", positive=True))
            if not isinstance(self.cells,(tuple,list)) or len(self.cells)!=2 or any(type(v) is not int or v<1 for v in self.cells):raise ValueError("cloth cells must be positive integers")
            object.__setattr__(self,"cells",tuple(self.cells))
        elif not isinstance(self.surface, MeshSource) or self.size is not None or self.cells is not None:
            raise ValueError("mesh cloth requires MeshSource and no grid size/cells")
        if self.zero_rest_angle is None:
            object.__setattr__(self, "zero_rest_angle", self.surface is None)
        for key in ("areal_density","particle_radius"):number(getattr(self,key),key,positive=True)
        for key in ("tri_ke","tri_ka","tri_kd","edge_ke","edge_kd"):number(getattr(self,key),key,nonnegative=True)
        if type(self.zero_rest_angle) is not bool:raise ValueError("zero_rest_angle must be bool")
        if self.slab is not None and not isinstance(self.slab, ClothSlab):raise ValueError("invalid cloth slab")
        if not isinstance(self.sets,(tuple,list)) or not all(isinstance(s,ParticleSet) for s in self.sets):raise ValueError("invalid particle sets")
        object.__setattr__(self,"sets",tuple(self.sets))
        names={s.name for s in self.sets}
        if len(names)!=len(self.sets):raise ValueError("duplicate particle set")
        if not isinstance(self.fixed_sets,(list,tuple)) or any(not isinstance(s,str) or s not in names for s in self.fixed_sets):
            raise ValueError("unknown fixed particle set")
        if len(set(self.fixed_sets))!=len(self.fixed_sets):raise ValueError("duplicate fixed set")
        object.__setattr__(self,"fixed_sets",tuple(self.fixed_sets))


@dataclass(frozen=True)
class SoftShape:
    """A rounded filled shape built on a soft grid's tet lattice (world.assets.shapes.cushion): `size` is the box of the rest
    shape and `cells` its lattice. cushion and pillow: rounded planform, domed top and bottom meeting at a pinched seam;
    bolster: a round roll along local x. The ratios are fractions of the box."""
    kind: str = "cushion"
    edge_ratio: float = .14    # seam thickness / loft
    corner_round: float = .14  # planform corner rounding
    puff: float = .45          # dome exponent: lower is plumper

    def __post_init__(self):
        if self.kind not in ("cushion", "pillow", "bolster"):raise ValueError("soft shape kind must be cushion, pillow or bolster")
        for key, high in (("edge_ratio", 1.), ("corner_round", .5), ("puff", 2.)):
            if number(getattr(self, key), "shape."+key, positive=True) > high:raise ValueError(f"shape.{key} must be at most {high}")


@dataclass(frozen=True)
class SoftPlasticity:
    """Fill compaction on FBA tets (fba.integration.plasticity): compression beyond yield_strain along a tet's softest
    axis (locked at its first yield) shortens its rest length by a = hardening_ratio*(strain - yield_strain), at most
    max_compaction: a permanent dent. Stretch beyond 1 + fluff_yield along that axis lowers a again by fluff_rate per
    unit of excess stretch (re-fluffing). The bulk Lame lambda grows by densification*mu*(a/max_compaction)**
    densification_power as the fill jams. On subsequent compression cycles, a decays exponentially with recovered
    volume divided by rest volume, at dimensionless rate cycle_rate."""
    yield_strain: float = .08
    hardening_ratio: float = .82
    max_compaction: float = .4
    densification: float = 1.5
    densification_power: float = 2.
    fluff_yield: float = .1
    fluff_rate: float = .5
    cycle_rate: float = 0.

    def __post_init__(self):
        for key in ("hardening_ratio", "max_compaction", "densification_power", "fluff_rate"):
            number(getattr(self, key), "plasticity."+key, positive=True)
        for key in ("yield_strain", "densification", "fluff_yield", "cycle_rate"):
            number(getattr(self, key), "plasticity."+key, nonnegative=True)
        if self.max_compaction >= .8 or self.yield_strain >= 1:raise ValueError("plasticity: max_compaction < 0.8 and yield_strain < 1")


@dataclass(frozen=True)
class SoftCover:
    """How renderers draw a soft's surface: its boundary refined by `subdivisions` Loop steps (0-2) blended by
    `smoothing` (0: flat midpoints, 1: full Loop). Texture coordinates come from the rest surface in metres, so a
    look's planar texture tiles every `size` metres on it."""
    subdivisions: int = 1
    smoothing: float = .45

    def __post_init__(self):
        if type(self.subdivisions) is not int or not 0 <= self.subdivisions <= 2:raise ValueError("cover.subdivisions must be 0, 1 or 2")
        number(self.smoothing, "cover.smoothing", nonnegative=True)
        if self.smoothing > 1:raise ValueError("cover.smoothing must be in [0, 1]")


SOFT_PARTS = (("shape", SoftShape), ("plasticity", SoftPlasticity), ("cover", SoftCover))


@dataclass(frozen=True)
class SoftGrid:
    name: str
    position: tuple[float,float,float]
    size: tuple[float,float,float] | None
    cells: tuple[int,int,int] | None
    density: float
    young: float
    poisson: float
    stiffness_damping: float
    particle_radius: float
    quaternion: tuple[float,float,float,float]=(0.,0.,0.,1.)

    volume: MeshSource | None = None
    sets: tuple[ParticleSet,...] = ()
    fixed_sets: tuple[str,...] = ()
    shape: SoftShape | None = None  # a rounded filled shape on the grid (needs size and cells)
    plasticity: SoftPlasticity | None = None  # fill compaction (FBA, stretching_model neohookean or corotational)
    cover: SoftCover | None = None  # render surface; None draws the plain boundary

    def __post_init__(self):
        identifier(self.name)
        for key,n in (("position",3),("quaternion",4)):
            object.__setattr__(self,key,vector(getattr(self,key),n,key,positive=key=="size"))
        if abs(sum(v*v for v in self.quaternion)-1.)>1e-6:raise ValueError("soft quaternion must be normalized")
        for key,cls in SOFT_PARTS:
            if getattr(self,key) is not None and not isinstance(getattr(self,key),cls):raise ValueError("invalid soft "+key)
        if self.shape is not None and self.volume is not None:raise ValueError("a soft shape builds its own volume: no volume mesh")
        if self.volume is None:
            object.__setattr__(self,"size",vector(self.size,3,"size",positive=True))
            if not isinstance(self.cells,(tuple,list)) or len(self.cells)!=3 or any(type(v) is not int or v<1 for v in self.cells):raise ValueError("soft cells must be positive integers")
            object.__setattr__(self,"cells",tuple(self.cells))
        elif not isinstance(self.volume,MeshSource) or self.size is not None or self.cells is not None:
            raise ValueError("soft volume excludes grid size/cells")
        for key in ("density","young","particle_radius"):number(getattr(self,key),key,positive=True)
        number(self.stiffness_damping,"stiffness_damping",nonnegative=True)
        number(self.poisson,"poisson")
        if not -1.<self.poisson<.5:raise ValueError("poisson must be in (-1,0.5)")
        if self.plasticity is not None:
            mu,lam=self.lame
            # Projective Dynamics converges while the densified bulk term stays below the stretch weight (lambda < 2 mu).
            if lam/mu+self.plasticity.densification>=2.:raise ValueError("plasticity: lambda/mu + densification must stay below 2; lower poisson or densification")

        if not isinstance(self.sets,(tuple,list)) or not all(isinstance(s,ParticleSet) for s in self.sets):raise ValueError("invalid particle sets")
        object.__setattr__(self,"sets",tuple(self.sets))
        names={s.name for s in self.sets}
        if len(names)!=len(self.sets):raise ValueError("duplicate particle set")
        if not isinstance(self.fixed_sets,(list,tuple)) or any(not isinstance(s,str) or s not in names for s in self.fixed_sets):
            raise ValueError("unknown fixed particle set")
        if len(set(self.fixed_sets))!=len(self.fixed_sets):raise ValueError("duplicate fixed set")
        object.__setattr__(self,"fixed_sets",tuple(self.fixed_sets))

    @property
    def lame(self):
        e,nu=self.young,self.poisson
        return e/(2.*(1.+nu)),e*nu/((1.+nu)*(1.-2.*nu))


@dataclass(frozen=True)
class Rod:
    name: str
    start: tuple[float,float,float]
    direction: tuple[float,float,float]
    length: float
    segments: int
    radius: float
    density: float
    stretch_ke: float
    stretch_kd: float
    bend_ke: float
    bend_kd: float
    contact_ke: float
    contact_kd: float
    friction: float
    contact_gap: float
    anchors: tuple[str,...]=()

    nodes: tuple[tuple[float,float,float],...] | None = None
    # Per-joint transverse shear [N/m] and twist [N·m/rad] of the Newton rod joints, with damping. None keeps Newton's
    # defaults: shear = stretch_ke, twist = bend_ke (damping: stretch_kd, bend_kd while both of a pair are None).
    shear_ke: float | None = None
    shear_kd: float | None = None
    twist_ke: float | None = None
    twist_kd: float | None = None

    def __post_init__(self):
        if self.nodes is not None:
            import math
            if not isinstance(self.nodes,(tuple,list)) or len(self.nodes)<3:raise ValueError("rod nodes require at least three points")
            nodes=tuple(vector(p,3,"rod node") for p in self.nodes)
            legs=[tuple(b-a for a,b in zip(p,q)) for p,q in zip(nodes,nodes[1:])]
            lengths=[math.sqrt(sum(x*x for x in leg)) for leg in legs]
            if any(v<=1e-12 for v in lengths):raise ValueError("zero length rod leg")
            object.__setattr__(self,"nodes",nodes)
            object.__setattr__(self,"start",nodes[0])
            object.__setattr__(self,"direction",tuple(x/lengths[0] for x in legs[0]))
            object.__setattr__(self,"length",sum(lengths))
            object.__setattr__(self,"segments",len(nodes)-1)
        identifier(self.name)
        for key in ('start','direction'):
            object.__setattr__(self,key,vector(getattr(self,key),3,key))
        if sum(x*x for x in self.direction)<1e-12:raise ValueError('rod direction must be nonzero')
        if type(self.segments) is not int or self.segments<2:raise ValueError('rod segments must be at least 2')
        for key in ('length','radius','density','stretch_ke','bend_ke'):number(getattr(self,key),key,positive=True)
        for key in ('stretch_kd','bend_kd','contact_ke','contact_kd','friction','contact_gap'):number(getattr(self,key),key,nonnegative=True)
        for key in ('shear_ke','twist_ke'):
            if getattr(self,key) is not None:number(getattr(self,key),key,positive=True)
        for key in ('shear_kd','twist_kd'):
            if getattr(self,key) is not None:number(getattr(self,key),key,nonnegative=True)
        if not isinstance(self.anchors,(list,tuple)) or any(a not in ('start','end') for a in self.anchors) or len(set(self.anchors))!=len(self.anchors):raise ValueError('rod anchors must be unique start/end')
        object.__setattr__(self,'anchors',tuple(self.anchors))

    @property
    def twist_shear(self):
        """True when the rod sets its own shear or twist response (registry feature 'rod_twist_shear')."""
        return any(getattr(self,k) is not None for k in ('shear_ke','shear_kd','twist_ke','twist_kd'))


@dataclass(frozen=True)
class SoftContact:
    ke: float=1000.
    kd: float=10.
    friction: float=.3

    def __post_init__(self):
        for key in ("ke","kd","friction"):number(getattr(self,key),key,nonnegative=True)


@dataclass(frozen=True)
class SelfContactConfig:
    distance: float = .002
    gap: float = 0.
    topological_filter: int = 2
    rest_exclusion: float = 0.
    vertex_capacity: int = 32
    edge_capacity: int = 64

    def __post_init__(self):
        number(self.distance, "self_contact.distance", positive=True)
        for key in ("gap", "rest_exclusion"):
            number(getattr(self, key), "self_contact."+key, nonnegative=True)
        for key in ("topological_filter", "vertex_capacity", "edge_capacity"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "topological_filter" else 1):
                raise ValueError("invalid self_contact."+key)


def parse_cloths(data):
    cloths=data.get("cloths",[])
    if not isinstance(cloths,list):raise ValueError("cloths must be a list")
    built=[]
    for cloth in cloths:
        object_fields(cloth,(f.name for f in fields(ClothGrid)),"cloth")
        sets=cloth.get("sets",[])
        if not isinstance(sets,list):raise ValueError("particle sets must be a list")
        parsed_sets=[]
        for value in sets:
            object_fields(value,(f.name for f in fields(ParticleSet)),"particle set")
            try:parsed_sets.append(ParticleSet(**value))
            except TypeError as exc:raise ValueError(f"particle set: {exc}") from exc
        cloth={**cloth,"sets":tuple(parsed_sets)}
        if cloth.get("surface") is not None:
            object_fields(cloth["surface"], (f.name for f in fields(MeshSource)), "cloth surface")
            try:cloth = {**cloth, "surface": MeshSource(**cloth["surface"])}
            except TypeError as exc:raise ValueError(f"cloth surface: {exc}") from exc
            cloth.setdefault("size", None)
            cloth.setdefault("cells", None)
        if cloth.get("slab") is not None:
            object_fields(cloth["slab"], (f.name for f in fields(ClothSlab)), "cloth slab")
            try:cloth = {**cloth, "slab": ClothSlab(**cloth["slab"])}
            except TypeError as exc:raise ValueError(f"cloth slab: {exc}") from exc
        try:built.append(ClothGrid(**cloth))
        except TypeError as exc:raise ValueError(f"cloth: {exc}") from exc
    return built


def parse_softs(data):
    softs=data.get("softs",[])
    if not isinstance(softs,list):raise ValueError("softs must be a list")
    soft_built=[]
    for soft in softs:
        object_fields(soft,(f.name for f in fields(SoftGrid)),"soft")
        sets=soft.get("sets",[])
        if not isinstance(sets,list):raise ValueError("particle sets must be a list")
        parsed=[]
        for item in sets:
            object_fields(item,(f.name for f in fields(ParticleSet)),"particle set")
            try:parsed.append(ParticleSet(**item))
            except TypeError as exc:raise ValueError(f"particle set: {exc}") from exc
        soft={**soft,"sets":tuple(parsed)}
        for key,cls in SOFT_PARTS:
            if soft.get(key) is not None:
                object_fields(soft[key],(f.name for f in fields(cls)),"soft "+key)
                soft={**soft,key:cls(**soft[key])}
        if soft.get("volume") is not None:
            object_fields(soft["volume"],(f.name for f in fields(MeshSource)),"soft volume")
            try:soft={**soft,"volume":MeshSource(**soft["volume"])}
            except TypeError as exc:raise ValueError(f"soft volume: {exc}") from exc
            soft.setdefault("size",None);soft.setdefault("cells",None)
        try:soft_built.append(SoftGrid(**soft))
        except TypeError as exc:raise ValueError(f"soft: {exc}") from exc
    return soft_built


def parse_rods(data):
    rods=data.get("rods",[])
    if not isinstance(rods,list):raise ValueError("rods must be a list")
    rod_built=[]
    for rod in rods:
        object_fields(rod,(f.name for f in fields(Rod)),"rod")
        if rod.get("nodes") is not None:
            rod={**dict(start=None,direction=None,length=None,segments=None),**rod}
        try:rod_built.append(Rod(**rod))
        except TypeError as exc:raise ValueError(f"rod: {exc}") from exc
    return rod_built
