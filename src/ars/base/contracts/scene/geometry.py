"""Rigid boxes, static obstacles and mesh sources of a scene. Units: metre, kilogram; quaternions xyzw."""
from dataclasses import dataclass, fields
from pathlib import Path
from ars.base.contracts.validate import identifier, number, object_fields, vector


@dataclass(frozen=True)
class Box:
    name: str
    position: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    quaternion: tuple[float, float, float, float] = (0., 0., 0., 1.)
    density: float = 1000.
    friction: float = 0.5
    # Coefficient of restitution 0..1 of the box's contacts (MuJoCo only); None keeps the default contact.
    restitution: float | None = None
    kinematic: bool = False
    role: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or self.name == "ground":
            raise ValueError("body.name: nonempty, unique, non-ground name required")
        for key, length in (("position", 3), ("half_extents", 3), ("quaternion", 4)):
            object.__setattr__(self, key, vector(getattr(self, key), length, key, positive=key == "half_extents"))
        if abs(sum(x*x for x in self.quaternion) - 1.) > 1e-6:
            raise ValueError("quaternion: expected a unit quaternion in xyzw order")
        number(self.density, "density", positive=True)
        number(self.friction, "friction", nonnegative=True)
        check_shape_role(self.role)
        if type(self.kinematic) is not bool:raise ValueError("body.kinematic must be boolean")
        if self.restitution is not None:
            object.__setattr__(self, "restitution", restitution(self.restitution))


def check_shape_role(role):
    if role not in (None, "collision", "visual+collision"):
        raise ValueError("shape.role must be collision or visual+collision")


def restitution(value):
    """A coefficient of restitution: a number in [0, 1]."""
    value = number(value, "restitution", nonnegative=True)
    if value > 1:
        raise ValueError("restitution must be in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class MeshSource:
    root: str
    path: str
    sha256: str
    license: str
    scale: float = 1.
    unit: str = "m"

    def __post_init__(self):
        import re
        if not isinstance(self.root, str) or not Path(self.root).is_absolute():raise ValueError("mesh root must be absolute")
        if not isinstance(self.path, str) or not self.path or Path(self.path).is_absolute():raise ValueError("mesh path must be source-relative")
        if not isinstance(self.sha256, str) or not re.fullmatch("[0-9a-f]{64}", self.sha256):raise ValueError("mesh SHA256 required")
        if not isinstance(self.license, str) or not self.license.strip():raise ValueError("mesh license required")
        number(self.scale, "mesh scale", positive=True)
        if self.unit != "m":raise ValueError("mesh source unit must be metres; convert explicitly before loading")


@dataclass(frozen=True)
class StaticShape:
    name: str
    kind: str
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float] = (0., 0., 0., 1.)
    half_extents: tuple[float, float, float] | None = None
    radius: float | None = None
    friction: float = .5

    half_height: float | None = None
    contact_ke: float | None = None
    contact_kd: float | None = None
    role: str | None = None

    def __post_init__(self):
        check_shape_role(self.role)
        identifier(self.name)
        if self.name == "ground":raise ValueError("reserved static shape name")
        object.__setattr__(self,"position",vector(self.position,3,"static.position"))
        object.__setattr__(self,"quaternion",vector(self.quaternion,4,"static.quaternion"))
        if abs(sum(x*x for x in self.quaternion)-1.) > 1e-6:raise ValueError("static quaternion must be unit xyzw")
        number(self.friction,"static.friction",nonnegative=True)
        for key in ("contact_ke","contact_kd"):
            if getattr(self,key) is not None:number(getattr(self,key),key,nonnegative=True)
        if self.kind == "sphere" and self.half_extents is None and self.half_height is None:
            number(self.radius,"static.radius",positive=True)
        elif self.kind == "box" and self.radius is None and self.half_height is None:
            object.__setattr__(self,"half_extents",vector(self.half_extents,3,"static.half_extents",positive=True))
        elif self.kind == "cylinder" and self.half_extents is None:
            number(self.radius,"static.radius",positive=True);number(self.half_height,"static.half_height",positive=True)
        else:raise ValueError("static shape requires exclusive sphere, box or cylinder dimensions")


def parse_bodies(data):
    bodies = []
    for body in data["bodies"]:
        object_fields(body, (f.name for f in fields(Box)), "body")
        try:
            bodies.append(Box(**body))
        except TypeError as exc:
            raise ValueError(f"body: {exc}") from exc
    return bodies


def parse_statics(data):
    statics = data.get("statics", [])
    if not isinstance(statics,list):raise ValueError("statics must be a list")
    static_built=[]
    for item in statics:
        object_fields(item,(f.name for f in fields(StaticShape)),"static shape")
        try:static_built.append(StaticShape(**item))
        except TypeError as exc:raise ValueError(f"static shape: {exc}") from exc
    return static_built
