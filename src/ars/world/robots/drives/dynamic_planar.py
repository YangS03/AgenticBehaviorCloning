"""Force-limited x/y/yaw chassis drive. Linear forces use the instance axes."""
import math
import numpy as np


def _limited(vector, maximum):
    length = np.linalg.norm(vector)
    return vector if length <= maximum else vector * (maximum / length)


def effort(target, velocity, yaw, dt, mass, inertia_z, limits, *, holonomic, eff_mass=None, eff_inertia_z=None):
    """Map a body twist request and measured instance twist to planar motor commands."""
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    linear = np.array(target[:2], dtype=float)
    if not holonomic:
        linear[1] = 0
    linear = _limited(linear, limits['max_speed_m_s'])
    yaw_rate = np.clip(target[2], -limits['max_yaw_rad_s'], limits['max_yaw_rad_s'])
    if 'wheel_velocity_matrix' in limits:
        wheel_rates = np.asarray(limits['wheel_velocity_matrix']) @ np.r_[linear, yaw_rate]
        scale = max(1., np.max(np.abs(wheel_rates)) / limits['wheel_rate_limit_rad_s'])
        linear, yaw_rate = linear / scale, yaw_rate / scale
    accel = _limited((rotation @ linear - velocity[:2]) / dt, limits['max_accel_m_s2'])
    alpha = np.clip((yaw_rate - velocity[2]) / dt, -limits['max_yaw_accel_rad_s2'], limits['max_yaw_accel_rad_s2'])
    # Use the Schur-complement effective base inertia for the 1-step deadbeat gain so
    # articulated whole-body robots do not exceed the discrete-time stability limit, while
    # keeping total robot mass for floor traction.
    m_ctrl = mass if eff_mass is None else min(mass, eff_mass)
    iz_ctrl = inertia_z if eff_inertia_z is None else min(inertia_z, eff_inertia_z)
    force = m_ctrl * accel
    torque = iz_ctrl * alpha
    # Translation and rotation share the wheel force budget.
    traction = limits['traction_mu'] * mass * 9.81
    available = min(limits['force_N'], traction)
    moment = min(limits['torque_Nm'], traction * limits['traction_radius_m'])
    resistance = 0.
    if limits.get('drive') in ('skid', 'skid_steer', 'skid-steer', 'tracked'):
        # Uniform longitudinal loading: mean absolute lever arm is L/4.
        # Resolve the lateral fraction of the sliding velocity at that arm.
        length = limits.get('wheelbase_m') or limits['footprint_m'][0]
        arm = length / 4
        slip = abs(velocity[2]) * arm
        # Linear creepage up to the rated rolling speed, bounded by Coulomb friction.
        scrub = traction * arm * min(1., slip / limits['max_speed_m_s'])
        resistance = np.sign(velocity[2]) * min(scrub, inertia_z * abs(velocity[2]) / dt)
        torque += resistance
    demand = np.linalg.norm(force) / available + abs(torque) / moment
    scale = max(1., demand)
    force /= scale
    remaining = moment * max(0., 1. - np.linalg.norm(force) / available)
    return np.r_[force, np.clip(torque / scale - resistance, -remaining, remaining)]
