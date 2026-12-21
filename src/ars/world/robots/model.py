"""Serializable robot semantics, independent of execution libraries."""
from dataclasses import asdict, dataclass, fields, field
import hashlib
import json
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class RobotModelIR:
    schema: str
    source: dict
    semantics: dict
    bodies: tuple
    joints: tuple
    geometries: tuple
    sites: tuple
    actuators: tuple
    tendons: tuple
    equalities: tuple
    sensors: tuple
    cameras: tuple
    keyframes: tuple
    contacts: dict
    options: dict
    native: dict
    capabilities: tuple
    resources: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.schema not in {"ars.robot-model.v1","ars.robot-model.v2"}:
            raise ValueError("unsupported robot IR schema")
        for name in ("bodies", "joints", "geometries", "sites", "actuators", "tendons", "equalities", "sensors", "cameras", "keyframes", "capabilities"):
            rows = getattr(self, name)
            if not isinstance(rows, (list, tuple)) or any(not isinstance(x, dict) for x in rows):
                raise ValueError(f"invalid IR {name}")
            object.__setattr__(self, name, tuple(rows))
        json.dumps(asdict(self), allow_nan=False)

    def to_dict(self):
        value=asdict(self)
        if self.schema=="ars.robot-model.v1" and not self.resources:value.pop("resources")
        return value

    @property
    def sha256(self):
        return fingerprint(self.to_dict())

    @classmethod
    def from_dict(cls, value):
        value=dict(value)
        if value.get("schema")=="ars.robot-model.v1":value.setdefault("resources",{})
        if set(value) != {f.name for f in fields(cls)}:
            raise ValueError("invalid IR fields")
        return cls(**value)

    @classmethod
    def read(cls, path):
        from ars.base.contracts.validate import read_json
        value = read_json(path)
        ir = cls.from_dict(value["model"])
        if value.get("sha256") != ir.sha256:
            raise ValueError("IR fingerprint mismatch")
        return ir


@dataclass(frozen=True)
class PreparedRobot:
    ir: RobotModelIR
    directory: Path
    xml: Path


@dataclass(frozen=True)
class CompiledRobotBinding:
    instance: str
    model_sha256: str
    source: dict
    coordinates: dict
    dofs: dict
    actuators: dict
    ranges: dict
    initial_controls: dict
    sites: dict
    capabilities: tuple
    world_id: int = 0
    semantics: dict = field(default_factory=dict)
    kinematic_xml: str = ""
    mount_pose: tuple = (0.,0.,0.,0.,0.,0.,1.)
    render_materials: dict = field(default_factory=dict)
    base_body: int | None = None
    base_com: tuple = (0., 0., 0.)
    support: dict = field(default_factory=dict)
    # Sorted shape indices whose colour is an MJCF rgba: a display colour, sRGB-encoded as MuJoCo shows it
    # (adapters.newton._render_srgb). A tuple like every other field, so the checkpoint identity (asdict) stays JSON.
    render_srgb: tuple = ()
