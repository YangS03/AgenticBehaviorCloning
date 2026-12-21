"""Fresh patch capacities and pressure-triggered contact adhesion."""
from dataclasses import dataclass

from ars.base.contracts.validate import number


@dataclass(frozen=True)
class RebondSeam:
    peel_n: float
    shear_n: float
    break_m: float
    engage_m: float
    tack_retention: float = 1.
    initially_bonded: bool = True
    onset_ratio: float = 1.
    engage_pressure_pa: float = 2000.

    def __post_init__(self):
        for key in ('peel_n', 'shear_n', 'break_m', 'engage_m', 'tack_retention', 'engage_pressure_pa', 'onset_ratio'):
            number(getattr(self, key), key, positive=True)
        if type(self.initially_bonded) is not bool:
            raise ValueError('rebond initially_bonded must be boolean')
        if self.onset_ratio > 1.:
            raise ValueError('rebond onset_ratio must be at most one')
        if self.engage_m >= self.break_m or self.shear_n < self.peel_n or self.tack_retention > 1:
            raise ValueError('rebond requires engage_m < break_m, shear_n >= peel_n and tack_retention <= 1')
