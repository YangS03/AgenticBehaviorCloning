"""Declarations for rigid produce and the cutting edge in a blade body's local frame."""

from dataclasses import dataclass

from ars.base.contracts.scene.geometry import MeshSource
from ars.base.contracts.validate import identifier, number, vector


@dataclass(frozen=True)
class FractureMaterial:
    energy_j: float
    thickness_m: float | None = None
    max_fragments: int = 16

    def __post_init__(self):
        number(self.energy_j, "fracture.energy_j", positive=True)
        if self.thickness_m is not None:
            number(self.thickness_m, "fracture.thickness_m", positive=True)
        if type(self.max_fragments) is not int or self.max_fragments < 3:
            raise ValueError("fracture.max_fragments must be an integer of at least three")


@dataclass(frozen=True)
class Cuttable:
    name: str
    surface: MeshSource
    position: tuple
    density: float
    entry_force_n: float | None
    cutting_force_n_per_m: float | None
    material_source: str
    color: tuple
    cut_color: tuple
    friction: float = 0.5
    quaternion: tuple = (0.0, 0.0, 0.0, 1.0)

    # Discard components below this volume (m³), always retaining the largest.
    min_piece_volume_m3: float = 1e-12

    fracture: FractureMaterial | None = None

    @classmethod
    def from_dict(cls, entry):
        values = {**entry, "surface": MeshSource(**entry["surface"])}
        if values.get("fracture") is not None:
            values["fracture"] = FractureMaterial(**values["fracture"])
            values.setdefault("entry_force_n", None)
            values.setdefault("cutting_force_n_per_m", None)
        return cls(**values)

    def __post_init__(self):
        identifier(self.name)
        if self.fracture:
            object.__setattr__(self, "min_piece_volume_m3", 0.0)
        else:
            number(self.min_piece_volume_m3, "cuttable.min_piece_volume_m3", positive=True)
            number(self.entry_force_n, "entry_force_n", positive=True)
            number(self.cutting_force_n_per_m, "cutting_force_n_per_m", positive=True)
        number(self.density, "density", positive=True)
        number(self.friction, "cuttable.friction", nonnegative=True)
        if not self.material_source.strip():
            raise ValueError("cuttable.material_source requires a measurement source or prior")
        for field in ("position", "color", "cut_color", "quaternion"):
            object.__setattr__(
                self, field, vector(getattr(self, field), 4 if field == "quaternion" else 3, field)
            )
        if abs(sum(q * q for q in self.quaternion) - 1) > 1e-6:
            raise ValueError("cuttable quaternion must be unit length")
        if any(not 0 <= x <= 1 for x in (*self.color, *self.cut_color)):
            raise ValueError("cuttable material colors require RGB in [0,1]")


@dataclass(frozen=True)
class Blade:
    body: str
    edge: tuple
    feed: tuple
    half_thickness: float

    def __post_init__(self):
        if not self.body or len(self.edge) != 2:
            raise ValueError("blade requires a body and two edge endpoints")
        edge = tuple(vector(p, 3, "blade.edge") for p in self.edge)
        feed = vector(self.feed, 3, "blade.feed")
        along = tuple(b - a for a, b in zip(*edge))
        length = sum(x * x for x in along) ** 0.5
        if (
            not length
            or abs(sum(x * x for x in feed) - 1) > 1e-6
            or abs(sum(a * b for a, b in zip(along, feed))) > 1e-6 * length
        ):
            raise ValueError("blade feed must be a unit vector perpendicular to a nonempty edge")
        number(self.half_thickness, "blade.half_thickness", positive=True)
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "feed", feed)
