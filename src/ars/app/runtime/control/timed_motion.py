"""Timed motions of evaluated agents: a target and the time to reach it in (`within_s` of tcp_target and actuators).

When the speed limits do not let the robot arrive in time, it is still on its way at the end and the caller is told.
"""
import math

import numpy as np

from ars.base.contracts.robots.control import ACCEL_RAMP_S
from ars.world.physics.control.stack import ControlStack, control_stack_of, input_speeds, joint_actuators, missing_limits
from ars.world.robots.joint_profile import transit_profile
from ars.world.robots.validation import channel_kind

# Joint speed (rad/s) of a hand actuator whose pack declares none, in a timed motion: small servo hands reach 8 to 10
# without load (LEAP 8.5, Allegro 9.5). Any other undeclared actuator crosses its input range in one second.
HAND_SPEED = 8.
TIMED_SHARE = .8  # part of a timed motion's duration it uses when the speed limits leave room; the rest is to settle


def timed_speeds(execution, instance):
    """({actuator: input units per second}, driven): the speed limits of a timed motion, and whether the control stack
    drives this robot (its pack declares every speed), so that every command of it keeps to them."""
    binding = next((b for b in execution.model_bindings if b.instance == instance and b.world_id == 0), None)
    if binding is None:
        raise ValueError(f'unknown robot instance {instance!r}')
    stack = control_stack_of(execution)
    if stack is not None and stack.owned(instance):
        setpoints = stack.joints(instance)
        return dict(zip(setpoints.names, map(float, setpoints.speed_limits))), True
    names = joint_actuators(execution, binding)
    missing = set(missing_limits(binding, names))
    declared = [a for a in names if a not in missing]
    speeds = dict(zip(declared, input_speeds(execution, binding, declared))) if declared else {}
    hand = {a for name, channel in binding.semantics.get('channels', {}).items() if channel_kind(name, channel) == 'hand'
            for a in channel.get('actuators', ())}
    for name in missing:
        span = binding.ranges[name]
        speeds[name] = HAND_SPEED if name in hand or span is None or not np.isfinite(span).all() else float(span[1] - span[0])
    return {a: float(speeds[a]) for a in names}, False


def timed_inputs(execution, instance, inputs, within_s):
    """(seconds, profile): the time the speed limits need for the actuator inputs `inputs`, and the ramp that takes the
    robot there, stepped by session/stepping.py (None for a robot the control stack drives: it ramps every target).
    A ramp that needs longer than `within_s` goes on at the next step, unless a new target replaces it."""
    stack = control_stack_of(execution)
    if stack is not None and set(inputs) <= stack.owned(instance):
        return stack.seconds_to(instance, inputs), None
    speeds = timed_speeds(execution, instance)[0]
    start = next(r for r in execution.snapshot()['model_robots'] if r['instance'] == instance)['inputs']
    ramp, hz = min(ACCEL_RAMP_S, within_s/2), execution.config.control_hz
    travel = {a: abs(v - start[a]) for a, v in inputs.items()}
    needed = max(ramp + d/speeds[a] if d else 0. for a, d in travel.items())
    # The actuators arrive together after most of the time: a servo with a low force limit cannot follow needless speed.
    seconds = max(needed, 2*ramp, TIMED_SHARE*within_s)
    pace = {a: d/(seconds - ramp) or speeds[a] for a, d in travel.items()}
    axes = {a: transit_profile(start[a], v, 0., pace[a]/hz, pace[a]/(ramp*hz*hz), 0) for a, v in inputs.items()}
    steps = max(math.ceil(axis[3] + axis[5] + axis[6] - 1e-6) for axis in axes.values())
    return needed, dict(axes=axes, start_step=execution.step_count, steps=max(1, steps))


def timed_tcp(service, instance, inputs, within_s):
    """(seconds, profile, hand motion) of a timed TCP target solved as `inputs`. The hand motion is the one the
    `actuators` part of the same action started, or an earlier one; it goes on beside the arm."""
    motion = (service._tcp_goals.get(instance) or {}).get('joint_motion') or {}
    return *timed_inputs(service.execution, instance, inputs, within_s), motion if 'profile' in motion else None


def goals_of(group):
    """Every goal of one robot's `_tcp_goals` entry that may hold a ramp: its default TCP, its joints, its TCP frames,
    and the joint motions of each arm (`motions`, by TCP frame)."""
    return (group, group.get('joint_motion', {}), *group.get('frames', {}).values(), *group.get('motions', {}).values())


def drop_goals(service, instance, values, tcp=None):
    """New actuator inputs `values` end the goals and ramps they replace: those of the whole robot, or, with `tcp` (one
    arm of a robot with several), only that arm's own, so that the other arm goes on to its target."""
    if tcp is None:
        service._tcp_goals.pop(instance, None)
        return
    group = service._tcp_goals.setdefault(instance, {})
    group.get('motions', {}).pop(tcp, None)
    if set(group.get('frames', {}).get(tcp, {}).get('inputs', ())) & set(values):
        del group['frames'][tcp]


def timed_actuators(service, instance, values, within_s, tcp=None):
    """Command joint targets to be reached within `within_s`; the reply says how long the speed limits need."""
    execution = service.execution
    needed, profile = timed_inputs(execution, instance, values, within_s)
    drop_goals(service, instance, values, tcp)
    if profile is None:
        execution.robots.set_actuator_controls(instance, values, generation=execution.generation)
    else:
        motion = dict(generation=execution.generation, inputs=values, profile=profile)
        if tcp is None:
            service._tcp_goals[instance] = dict(joint_motion=motion)
        else:
            service._tcp_goals[instance].setdefault('motions', {})[tcp] = motion
    return dict(needed_s=needed)


def eval_speed(execution, instance, fraction=None):
    """The speeds of timed motions; `fraction` first scales the limits of a robot the control stack drives."""
    previous = None
    if fraction is not None:
        stack = ControlStack.of(execution)
        stack.joints(instance)
        previous = stack.fractions[instance]
        stack.set_speed_fraction(instance, fraction)
    speeds, driven = timed_speeds(execution, instance)
    return dict(previous=previous, speeds=speeds, driven=driven)
