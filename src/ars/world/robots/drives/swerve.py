"""Independent steerable modules, excluding passive casters."""
import numpy as np


def commands(twist, centres, radii, angles):
    centres = np.asarray(centres)
    vx = twist[0] - twist[2] * centres[:, 1]
    vy = twist[1] + twist[2] * centres[:, 0]
    speed = np.hypot(vx, vy)
    delta = (np.arctan2(vy, vx) - angles + np.pi) % (2 * np.pi) - np.pi
    reverse = np.abs(delta) > np.pi / 2
    delta = np.where(reverse, delta - np.sign(delta) * np.pi, delta)
    return angles + np.where(speed > 0, delta, 0.), np.where(reverse, -speed, speed) / radii


def odometry(rates, angles, centres, radii):
    speeds = rates * np.asarray(radii)
    vx, vy = speeds * np.cos(angles), speeds * np.sin(angles)
    centres = np.asarray(centres)
    count = len(centres)
    matrix = np.vstack((np.column_stack((np.ones(count), np.zeros(count), -centres[:, 1])),
                        np.column_stack((np.zeros(count), np.ones(count), centres[:, 0]))))
    return np.linalg.lstsq(matrix, np.r_[vx, vy], rcond=None)[0]


def rolling_rates(rates, target_angles, measured_angles):
    """Project each desired rolling velocity onto its current steering direction."""
    return rates * np.cos(np.asarray(target_angles) - measured_angles)
