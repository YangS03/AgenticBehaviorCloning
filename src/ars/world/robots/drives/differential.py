"""Differential wheels with unpowered trailing casters."""
import numpy as np


def commands(twist, lateral_positions, radii):
    return (twist[0] - np.asarray(lateral_positions) * twist[2]) / np.asarray(radii)


def odometry(wheel_rates, lateral_positions, radii):
    matrix = np.column_stack((np.ones(len(lateral_positions)), -np.asarray(lateral_positions)))
    speed, yaw_rate = np.linalg.lstsq(matrix, np.asarray(wheel_rates) * radii, rcond=None)[0]
    return np.array([speed, 0., yaw_rate])
