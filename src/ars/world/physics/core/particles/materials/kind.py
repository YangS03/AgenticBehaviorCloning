"""One particle material: phase, solver, density, spacing, solver parameters, colour and stated limits."""
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class MaterialKind:
    name: str
    phase: str
    solver: str
    density: float
    spacing_m: float
    params: dict
    color: tuple
    limits: tuple
    calibration: str
    grain_axes_m: tuple | None = None
    deposit_readout: Callable | None = None
