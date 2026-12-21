"""One continuous world-space tracer source. SI units, Z up."""
from dataclasses import dataclass

from ars.base.contracts.validate import number, vector


@dataclass(frozen=True)
class GasSource:
    position: tuple
    rate_hz: float
    lifetime_s: float
    rise_m_s: float
    diffusion_m2_s: float
    drift_m_s: tuple = (0., 0., 0.)
    radius_m: float = .012
    color: tuple = (.92, .94, .96)

    def __post_init__(self):
        for name in ('position', 'drift_m_s', 'color'):
            object.__setattr__(self, name, vector(getattr(self, name), 3, name))
        for name in ('rate_hz', 'lifetime_s', 'radius_m'):
            number(getattr(self, name), name, positive=True)
        for name in ('rise_m_s', 'diffusion_m2_s'):
            number(getattr(self, name), name, nonnegative=True)
        if any(not 0 <= c <= 1 for c in self.color):
            raise ValueError('gas color channels must be in [0, 1]')
