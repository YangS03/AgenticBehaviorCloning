"""Side-paired wheel drive with optional yaw-rate feedback for tire scrub."""
import numpy as np
from .differential import commands, odometry as encoder_odometry


def feedback_commands(twist, yaw_rate, correction, dt, response_s, lateral_positions, radii, max_speed, longitudinal_positions=None):
    """Integrate gyro yaw error within the wheel speed budget left after translation."""
    y = np.asarray(lateral_positions)
    bound = max(0., max_speed - abs(twist[0])) / np.max(np.abs(y))
    # Approximate the scrubbed path by the radius from the turn centre to the hub.
    # The gyro loop corrects the remaining longitudinal slip.
    feedforward = twist[2]
    if longitudinal_positions is not None:
        feedforward *= np.mean(np.hypot(y, longitudinal_positions)) / np.mean(np.abs(y))
    yaw = np.clip(feedforward + correction + (twist[2] - yaw_rate)*dt/response_s, -bound, bound)
    return commands((twist[0], 0., yaw), y, radii), yaw - feedforward


def odometry(wheel_rates, lateral_positions, radii, *, gyro_yaw=None):
    twist = encoder_odometry(wheel_rates, lateral_positions, radii)
    if gyro_yaw is not None:
        twist[2] = gyro_yaw
    return twist
