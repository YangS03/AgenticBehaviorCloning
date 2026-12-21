"""Bilinear cohesive damage shared by film and peeling models."""
import numpy as np

from ars.base.contracts.physics.cohesive import MIN_DAMAGE_SPAN


def bilinear_damage(opening: np.ndarray, delta_0: float, delta_f: float) -> np.ndarray:
    """Damage D in [0, 1] from effective separation opening (vectorized)."""
    out = np.zeros_like(opening, dtype=np.float64)
    span = max(delta_f - delta_0, MIN_DAMAGE_SPAN)
    active = opening > delta_0
    if np.any(active):
        d = opening[active]
        val = (delta_f * (d - delta_0)) / (d * span)
        out[active] = np.clip(val, 0.0, 1.0)
    return out
