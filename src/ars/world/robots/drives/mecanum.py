"""Wheel Jacobian for rollers at a fixed angle in the chassis contact plane."""
import numpy as np


def jacobian(centres, rolling_angles, roller_angles, radii):
    """Angles run from chassis x to wheel rolling direction, then to the passive hinge."""
    centres = np.asarray(centres)
    heading = np.asarray(rolling_angles)
    roller = heading + roller_angles
    axes = np.column_stack((np.cos(roller), np.sin(roller)))
    moment = centres[:, 0] * axes[:, 1] - centres[:, 1] * axes[:, 0]
    return np.column_stack((axes, moment)) / (np.asarray(radii) * np.cos(roller_angles))[:, None]


def commands(twist, matrix):
    return matrix @ twist


def odometry(wheel_rates, matrix):
    return np.linalg.lstsq(matrix, wheel_rates, rcond=None)[0]


class EquivalentRollers:
    """Keep each smooth sphere's effective contact axle in its wheel mount frame."""

    def __init__(self, model, spin_joints, roller_joints):
        self.spin = np.array([model.joint(name).qposadr[0] for name in spin_joints])
        self.zero = model.qpos0[self.spin].copy()
        drive_axes = np.array([model.joint(name).axis for name in spin_joints]).reshape(-1, 3)
        self.rollers = np.array([model.joint(name).id for name in roller_joints])
        axes = model.jnt_axis[self.rollers].copy()
        self.parallel = drive_axes * np.sum(drive_axes * axes, axis=1)[:, None]
        self.transverse = axes - self.parallel
        self.binormal = np.cross(drive_axes, axes)

    def update(self, model, data):
        # The contact sphere has no preferred orientation. Express its axle in the spinning hub.
        phase = (data.qpos[self.spin] - self.zero)[:, None]
        model.jnt_axis[self.rollers] = self.parallel + np.cos(phase)*self.transverse - np.sin(phase)*self.binormal
