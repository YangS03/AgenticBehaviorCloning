"""Ackermann drive referenced to the midpoint of the unsteered axle."""
import numpy as np
from . import swerve


def commands(twist, centres, radii, min_radius):
    speed = twist[0]
    bound = abs(speed) / min_radius
    yaw = np.clip(twist[2], -bound, bound)
    return swerve.commands((speed, 0., yaw), centres, radii, np.zeros(len(centres)))


def odometry(rates, angles, centres, radii):
    return swerve.odometry(rates, angles, centres, radii)
