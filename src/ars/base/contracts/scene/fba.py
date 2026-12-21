"""Pure, explicit FBA configuration; engine objects belong to assembly."""
from dataclasses import dataclass, fields
import math


def _number(value, name, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(name + ': finite ' + ('positive' if positive else 'nonnegative') + ' number required')


@dataclass(frozen=True)
class FBAShapeRadius:
    entity: str
    radius: float

    def __post_init__(self):
        if not isinstance(self.entity, str) or not self.entity:
            raise ValueError('FBA shape override requires a stable entity name')
        _number(self.radius, 'fba.shape_particle_radius.radius')


@dataclass(frozen=True)
class FBASelfContactGroup:
    entities: tuple[str, ...]
    margin: float

    def __post_init__(self):
        if not isinstance(self.entities, (list, tuple)) or not self.entities or any(not isinstance(n, str) or not n for n in self.entities):
            raise ValueError('FBA contact group requires entity names')
        if len(set(self.entities)) != len(self.entities):
            raise ValueError('duplicate FBA group entity')
        object.__setattr__(self, 'entities', tuple(self.entities))
        _number(self.margin, 'fba.group.margin', positive=True)


@dataclass(frozen=True)
class FBAConfig:
    pin_stiffness: float = 1e12
    stretching_model: str = 'arap'
    friction: bool = True
    friction_anchors: bool = False
    lambda_cap: float | None = None
    nsn_schur_mode: str = 'full'
    nsn_sparse_storage: bool = False
    contact_partition_radius: float | None = None
    contact_regularization: float = 1e-2
    face_contacts: bool = False
    face_contact_edge_radius: float = 3e-3
    nsn_linear_iterations: int | None = None
    nsn_lite_accumulate: bool = False
    face_contact_gap: float | None = None
    particle_enable_self_contact: bool = False
    particle_self_contact_mode: str = 'vertex_face'
    particle_self_contact_edge_edge: bool = False
    particle_self_contact_edge_edge_ratio: float = .9
    particle_self_contact_margin: float = .002
    particle_self_contact_gap: float | None = None
    particle_self_contact_truncation: float | None = .85
    particle_topological_contact_filter_threshold: int = 2
    particle_rest_shape_contact_exclusion_radius: float = 0.
    rayleigh_alpha: float = 0.
    rayleigh_beta: float = 0.
    contact_warmstart: bool = False
    self_contact_friction: float = .5
    shape_particle_radius: tuple[FBAShapeRadius, ...] = ()
    self_contact_groups: tuple[FBASelfContactGroup, ...] = ()
    contact_capacity: int = 16384
    memory_budget_bytes: int = 268435456
    contact_stiffness: float | None = None

    def __post_init__(self):
        for name in ('friction','friction_anchors','nsn_sparse_storage','face_contacts','nsn_lite_accumulate',
                     'particle_enable_self_contact','particle_self_contact_edge_edge','contact_warmstart'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('fba.' + name + ': bool required')
        for name in ('pin_stiffness','contact_regularization','face_contact_edge_radius','particle_self_contact_edge_edge_ratio',
                     'particle_self_contact_margin','particle_rest_shape_contact_exclusion_radius','rayleigh_alpha','rayleigh_beta','self_contact_friction'):
            _number(getattr(self, name), 'fba.'+name, positive=name in ('pin_stiffness','particle_self_contact_margin'))
        for name in ('lambda_cap','face_contact_gap','particle_self_contact_gap','particle_self_contact_truncation','contact_stiffness','contact_partition_radius'):
            if getattr(self,name) is not None:
                _number(getattr(self,name), 'fba.'+name, positive=name in ('lambda_cap','contact_stiffness'))
        for name in ('contact_capacity','memory_budget_bytes','particle_topological_contact_filter_threshold','nsn_linear_iterations'):
            value = getattr(self, name)
            if name == 'nsn_linear_iterations' and value is None:
                continue
            if type(value) is not int or value < (0 if name == 'particle_topological_contact_filter_threshold' else 1):
                raise ValueError('fba.'+name+': invalid integer')
        if self.stretching_model not in ('arap','corotational','neohookean') or self.nsn_schur_mode not in ('full','lite'):
            raise ValueError('unsupported FBA material or Schur mode')
        if self.particle_self_contact_mode not in ('vertex_face','vertex_vertex'):
            raise ValueError('unsupported FBA self contact mode')
        if self.friction_anchors and not self.friction:
            raise ValueError('FBA anchors require friction')
        if self.contact_stiffness is not None and (not self.friction or self.nsn_schur_mode != 'full'):
            raise ValueError('fba.contact_stiffness requires friction and full Schur mode')
        if self.contact_warmstart and (not self.friction or self.nsn_schur_mode != 'full'):
            raise ValueError('FBA warmstart requires friction and full Schur mode')
        if (self.nsn_sparse_storage or self.face_contacts) and (not self.friction or self.nsn_schur_mode != 'full'):
            raise ValueError('FBA sparse storage and face contacts require friction and full Schur mode')
        if self.nsn_lite_accumulate and (not self.friction or self.nsn_schur_mode != 'lite'):
            raise ValueError('FBA lite accumulation requires friction and lite Schur mode')
        if self.particle_self_contact_truncation is not None and not self.particle_self_contact_truncation < 1:
            raise ValueError('fba.particle_self_contact_truncation: relaxation in (0, 1) required')
        if self.particle_enable_self_contact and (not self.friction or self.particle_self_contact_edge_edge_ratio <= 0):
            raise ValueError('FBA self contact requires friction and positive edge ratio')
        if self.friction_anchors and (self.shape_particle_radius or self.self_contact_groups):
            raise ValueError('FBA anchors exclude shape radius overrides and self-contact groups')
        for name, cls in (('shape_particle_radius', FBAShapeRadius), ('self_contact_groups', FBASelfContactGroup)):
            values = getattr(self, name)
            if not isinstance(values, (list,tuple)) or not all(isinstance(v, cls) for v in values):
                raise ValueError('invalid fba.'+name)
            object.__setattr__(self,name,tuple(values))
        names = [r.entity for r in self.shape_particle_radius]
        if len(names) != len(set(names)):
            raise ValueError('duplicate FBA shape entity')
        grouped = [name for group in self.self_contact_groups for name in group.entities]
        if len(grouped) != len(set(grouped)):
            raise ValueError('FBA contact groups overlap')
        if self.self_contact_groups and not self.particle_enable_self_contact:
            raise ValueError('FBA groups require self contact')


@dataclass(frozen=True)
class FBACouplingConfig:
    direction: str
    soft_iterations: int = 10

    def __post_init__(self):
        if self.direction not in ('one_way','two_way'):
            raise ValueError('fba_coupling.direction must be one_way or two_way')
        if type(self.soft_iterations) is not int or self.soft_iterations < 1:
            raise ValueError('fba_coupling.soft_iterations must be positive integer')


def parse(cls, data):
    if cls is FBAConfig and isinstance(data, dict) and 'rayleigh_corotated' in data:
        raise ValueError('remove fba.rayleigh_corotated from the scene: stiffness damping is always rotation-free')
    if not isinstance(data, dict) or data.keys()-{f.name for f in fields(cls)}:
        raise ValueError(cls.__name__+': expected object with known fields')
    values = dict(data)
    if cls is FBAConfig:
        for name, item in (('shape_particle_radius',FBAShapeRadius),('self_contact_groups',FBASelfContactGroup)):
            if name in values:
                if not isinstance(values[name], list):
                    raise ValueError(name+': list required')
                values[name] = tuple(parse(item,v) for v in values[name])
    try:
        return cls(**values)
    except TypeError as exc:
        raise ValueError(cls.__name__+': '+str(exc)) from exc
