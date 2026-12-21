"""Tracked drive: differential belt speed and ideal encoder odometry."""
import numpy as np
from .differential import commands, odometry


def encoder_matrix(track_gauge_m, encoder_radius_m):
    """Map chassis twist to left/right encoder rad/s for a no-slip belt."""
    half = track_gauge_m / 2
    return np.array([[1., 0., -half], [1., 0., half]]) / encoder_radius_m
