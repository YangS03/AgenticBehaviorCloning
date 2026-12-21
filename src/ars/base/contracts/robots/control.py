"""The robot control stack, as a spec (no engine imports). Implementation: world.physics.control.

    tcp_target --(the one differential IK)--> joint_target --> interpolation (L3) --> joint controller (L4) --> actuators
    RL action (absolute | delta | ee_delta) -------------^

- One method for every motor: arm, hand and gripper joints alike go through joint_target, the same interpolation and
  the robot's own joint controller. No layer above L4 knows what kind of joint it drives; the per-joint limits are
  data (the pack's part.json actuator_limits).
- joint_target is the common entry: agents, scripted experts and RL policies all write joint_target waypoints; what
  they record is that stream.
- L3 interpolation, every physics substep: a linear ramp from the previous commanded waypoint to the new one, followed
  by an acceleration-limited setpoint. Per-joint limits = the pack's declared max_speed (converted to actuator input
  units through the actuator's own law, or the row's declared stroke) x speed_fraction; acceleration = that speed /
  ACCEL_RAMP_S. A waypoint is first clipped to the joint
  range and to speed x duration from the previous one (projection acts on waypoints, never on measured state).
- L4 joint controller, per device, mimicking the real one: the pack's actuator model (PD law, force limits; a gripper
  with its own firmware controller, e.g. a force-limited position mode, is modelled there) plus the real controller's
  gravity feed-forward factors (controller.json gravity_factor). Nothing the real controller does not do.
"""

# Fraction of the pack's datasheet joint speed every robot moves at unless its scene or a policy sets one.
DEFAULT_SPEED_FRACTION = 0.8
# The same for learning (training, its reset sets and experts) where neither the rl-task's action.joint.speed_fraction nor
# the scene sets one. It is part of a trained policy: changing it changes what a recorded action does.
RL_SPEED_FRACTION = 0.2
# The default when a sealed scene or a command journal does not name it: both were made before it was recorded.
UNRECORDED_SPEED_FRACTION = 0.2
# Acceleration limit when the pack declares none: the speed limit is reached in this long.
ACCEL_RAMP_S = 0.05
# RL action maps onto joint_target, per joint (world.physics.control.actions; inverses give exact behaviour-cloning
# labels from a recorded joint_target stream):
#   absolute  w_k = q_ref + scale * clamp(a, -1, 1)     (linear, invertible; gripper joints: q_ref = range centre,
#                                                          scale = half the range)
#   delta     w_k = w_{k-1} + step * clamp(a, -1, 1),   step = joint speed limit x policy period, w_{k-1} = the
#                                                          previous commanded, projected waypoint
#   ee_delta  w_k = DLS(seed w_{k-1}, base-frame TCP displacement scale_ee * clamp(a, -1, 1))
ACTION_MODES = ('absolute', 'delta', 'ee_delta')


def speed_fraction(value):
    """A checked speed fraction in (0, 1]; None gives DEFAULT_SPEED_FRACTION."""
    if value is None:
        return DEFAULT_SPEED_FRACTION
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0. < value <= 1.:
        raise ValueError('speed_fraction must be in (0, 1]')
    return float(value)
