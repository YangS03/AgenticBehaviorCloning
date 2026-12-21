"""L1 action maps of the control stack (base.contracts.robots.control): normalised actions <-> joint_target waypoints,
batched torch, shared by RL (app.learning.tasks.goal.env), the agent's policy tier and behaviour-cloning converters.

Relative actions build on the previous COMMANDED waypoint (the projected target the interpolation already holds),
never on measured state, so labels computed from a recorded joint_target stream replay to the same stream.
"""
import torch


def joint_step(speed, period_s):
    """Per-joint action scale of joint_delta: the joint speed limit x the policy period, so |a| <= 1 is exactly the
    set of legal steps and a = +-1 is full speed."""
    return torch.as_tensor(speed, dtype=torch.float32) * float(period_s)


def to_joint_target(mode, action, *, previous=None, reference=None, scale=None):
    """joint_target from a joint action (W, J): 'absolute' -> reference + scale * clamp(a); 'delta' -> previous +
    scale * clamp(a). The result is projected by the interpolation controller (range, speed)."""
    a = action.clamp(-1., 1.)
    if mode == 'absolute':
        return reference + scale * a
    if mode == 'delta':
        return previous + scale * a
    raise ValueError(f'joint action mode must be absolute or delta, not {mode!r}')


def from_joint_target(mode, target, *, previous=None, reference=None, scale=None):
    """The action that reproduces ``target`` (inverse of to_joint_target): exact behaviour-cloning labels from a
    recorded stream of projected waypoints."""
    if mode == 'absolute':
        return (target - reference) / scale
    if mode == 'delta':
        return (target - previous) / scale
    raise ValueError(f'joint action mode must be absolute or delta, not {mode!r}')


def range_reference(lower, upper):
    """(reference, scale) of an absolute action spanning a joint's whole range: a = -1 is the lower end, +1 the upper
    (how a gripper's or hand's joints are commanded absolutely; the same map as every other absolute joint)."""
    return (lower + upper) / 2., (upper - lower) / 2.
