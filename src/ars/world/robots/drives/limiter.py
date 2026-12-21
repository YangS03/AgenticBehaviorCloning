"""Speed and acceleration limits on a body twist command, the base counterpart of the arm's joint profile limits.

Every twist source (base moves, pack acceptance, later RL and replay) passes through one `BaseLimiter` before the drive
maps it to wheels, steering or a gait command. Plain numpy; no drive kind here."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BaseLimits:
    """One base's motion limits, body frame: planar speed (m/s), yaw rate (rad/s), their accelerations, and the
    smallest turning radius (m; 0 turns on the spot)."""
    speed_m_s: float
    yaw_rad_s: float
    accel_m_s2: float
    yaw_accel_rad_s2: float
    min_turning_radius_m: float = 0.

    @classmethod
    def from_properties(cls, values, *, min_turning_radius_m=0.):
        return cls(float(values['max_speed_m_s']), float(values['max_yaw_rad_s']), float(values['max_accel_m_s2']),
                   float(values['max_yaw_accel_rad_s2']), float(min_turning_radius_m))


class BaseLimiter:
    """Bounds a commanded twist (vx, vy, wz): the planar part and the yaw rate scale together so the path curvature is
    kept, then each changes by at most its acceleration times dt (planar change as a vector)."""

    def __init__(self, limits, *, holonomic=True):
        self.limits = limits
        self.holonomic = holonomic
        self.twist = np.zeros(3)

    def reset_to_state(self, twist=(0., 0., 0.)):
        """Start from this measured twist (after a debug state write or a reset), so the next command does not jump."""
        self.twist = np.array(twist, dtype=float)
        if not self.holonomic:
            self.twist[1] = 0.

    def step(self, target, dt, *, speed=None, accel=None):
        """The limited twist for this control step. `speed` / `accel` (linear, yaw) may tighten the declared limits."""
        lim = self.limits
        speed = (lim.speed_m_s, lim.yaw_rad_s) if speed is None else speed
        accel = (lim.accel_m_s2, lim.yaw_accel_rad_s2) if accel is None else accel
        target = np.array(target, dtype=float)
        if not self.holonomic:
            target[1] = 0.
        over = max(float(np.linalg.norm(target[:2])) / max(speed[0], 1e-12), abs(target[2]) / max(speed[1], 1e-12))
        if over > 1. + 1e-9:  # rounding at the cap is not an excess
            target /= over
        change = target[:2] - self.twist[:2]
        self.twist[:2] += change * min(1., accel[0] * dt / max(float(np.linalg.norm(change)), 1e-12))
        self.twist[2] += np.clip(target[2] - self.twist[2], -accel[1] * dt, accel[1] * dt)
        return self.twist.copy()
