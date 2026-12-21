"""Shared neutral cohesive-zone adhesion and seam-tearing contract (stdlib-only, backend-agnostic).

Both thin adhered films (lidding films, foil seals, screen protectors) and fruit-peeling shells share this bilinear
traction-separation cohesive zone specification (Xu & Needleman / Camanho & Davila mixed-mode bilinear law). The
runtime NumPy state stepper lives in `ars.world.physics.effects.uipc.cohesive:CohesiveState`.
"""
from dataclasses import dataclass

from ars.base.contracts.validate import number

DETACHED_DAMAGE = 0.99
MIN_DAMAGE_SPAN = 1e-9


@dataclass(frozen=True)
class CohesiveZone:
    """Bilinear traction-separation adhesion law per unit area."""
    gc: float = 6.0                  # Fracture energy [J/m^2]
    sigma_max: float = 4500.0        # Peak cohesive stress [Pa]
    mode_mix_ratio: float = 1.5      # Shear/normal critical opening ratio (>= 1 amplifies shallow-angle peel force)
    readhesion_ratio: float = 0.0    # Restored bond strength fraction in [0, 1] when pressed back into contact
    readhesion_gap_m: float = 0.002  # Max gap [m] to trigger pressure-sensitive re-adhesion
    k_penalty: float | None = None   # Optional initial stiffness per unit area [Pa/m]; defaults to 5 * sigma_max / delta_f

    def __post_init__(self):
        number(self.gc, 'cohesive gc', positive=True)
        number(self.sigma_max, 'cohesive sigma_max', positive=True)
        number(self.mode_mix_ratio, 'cohesive mode_mix_ratio', positive=True)
        number(self.readhesion_ratio, 'cohesive readhesion_ratio', nonnegative=True)
        if self.readhesion_ratio > 1.0:
            raise ValueError('cohesive readhesion_ratio: must be in [0, 1]')
        number(self.readhesion_gap_m, 'cohesive readhesion_gap_m', positive=True)
        if self.k_penalty is not None:
            number(self.k_penalty, 'cohesive k_penalty', positive=True)

    @property
    def delta_f(self) -> float:
        """Full separation opening [m] for bilinear law: area = 0.5 * sigma_max * delta_f = gc."""
        return 2.0 * self.gc / self.sigma_max

    @property
    def k0_area(self) -> float:
        """Initial stiffness per unit area [N/m^3 = Pa/m]."""
        min_k0 = 2.0 * self.sigma_max / max(self.delta_f, MIN_DAMAGE_SPAN)
        if self.k_penalty is not None:
            return max(float(self.k_penalty), min_k0 * 1.05)
        return 5.0 * self.sigma_max / max(self.delta_f, MIN_DAMAGE_SPAN)

    @property
    def delta_0(self) -> float:
        """Damage initiation opening [m], strictly below delta_f."""
        return min(0.5 * self.delta_f, self.sigma_max / self.k0_area)


@dataclass(frozen=True)
class CohesiveSeam:
    """Bilinear cohesive law along a breakable tear line or seam (per unit seam length)."""
    gc: float = 12.0                 # Seam fracture energy per unit sheet area [J/m^2]
    sigma_max: float = 8000.0        # Peak cohesive stress [Pa]
    thickness_m: float = 0.0005      # Effective cross-section thickness [m]
    k_penalty: float | None = None

    def __post_init__(self):
        number(self.gc, 'seam gc', positive=True)
        number(self.sigma_max, 'seam sigma_max', positive=True)
        number(self.thickness_m, 'seam thickness_m', positive=True)
        if self.k_penalty is not None:
            number(self.k_penalty, 'seam k_penalty', positive=True)

    @property
    def delta_f(self) -> float:
        return 2.0 * self.gc / self.sigma_max

    @property
    def k0_area(self) -> float:
        min_k0 = 2.0 * self.sigma_max / max(self.delta_f, MIN_DAMAGE_SPAN)
        if self.k_penalty is not None:
            return max(float(self.k_penalty), min_k0 * 1.05)
        return 5.0 * self.sigma_max / max(self.delta_f, MIN_DAMAGE_SPAN)

    @property
    def delta_0(self) -> float:
        return min(0.5 * self.delta_f, self.sigma_max / self.k0_area)
