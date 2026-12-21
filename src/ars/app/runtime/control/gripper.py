"""Native actuator effort caps and smooth ramps for gripper and hand controls."""
from ars.app.runtime.control.hand_groups import (
    expand_actuator_values,
    hand_and_gripper_actuators,
    resolve_effort_limits,
)
from ars.world.physics.probes.actuator_effort import EffortCap


def run_gripper(service, command):
    e, p = service.execution, command.payload
    if service.running or service.checkpoints:
        raise ValueError('force-limited gripper/hand requires paused, non-checkpoint physics')
    instance = p['instance']
    target = p.get('target_force')
    ramp_steps = p.get('ramp_steps')
    release_steps = p.get('release_steps')
    if ramp_steps is not None and release_steps is not None:
        raise ValueError('specify either ramp_steps or release_steps, not both')
    steps = ramp_steps if ramp_steps is not None else (release_steps or 0)
    if steps and service.motion_runner is None:
        raise ValueError('gripper/hand ramp requires owner scheduler')
    binding = next((b for b in e.model_bindings if b.instance == instance), None)
    if binding is None:
        raise ValueError('unknown robot instance: ' + instance)
    allowed = hand_and_gripper_actuators(binding)
    values = expand_actuator_values(e, binding, p['values'], allowed=allowed)
    start = next(r['inputs'] for r in e.snapshot()['model_robots'] if r['instance'] == instance)
    force_map = resolve_effort_limits(e, binding, list(values), target)
    caps = {}
    for name, value in values.items():
        bounds = binding.ranges[name]
        if bounds and not bounds[0] <= value <= bounds[1]:
            raise ValueError(f'gripper/hand target outside control range for {name}: {value} not in {bounds}')
        if name in force_map:
            t_force = force_map[name]
            cap = e.robots.actuator_effort_cap(instance, name)
            if cap is None:
                cap = EffortCap(e, instance, name)
            limits = max(cap.original[0], -t_force), min(cap.original[1], t_force)
            if limits[0] > limits[1]:
                raise ValueError('requested force outside actuator range: ' + name)
            caps[name] = cap, limits
    service.interrupt_history('gripper')
    service.history.boundary('gripper')
    service._tcp_goals.pop(instance, None)

    def write(i):
        fraction = (i + 1) / steps if steps else 1.0
        e.robots.set_actuator_controls(
            instance,
            {n: start[n] + fraction * (v - start[n]) for n, v in values.items()},
            generation=command.generation,
            keep_effort=True,
        )
        if i == 0:
            for name, (cap, limits) in caps.items():
                e.robots.set_actuator_effort_cap(instance, name, cap, limits)

    initial_step = e.step_count
    if steps:
        reason = service.motion_runner(steps, before_step=write)
    else:
        write(0)
        reason = None
    applied = {n: limits for n, limits in e.robots.actuator_effort_limits(instance).items() if n in values}
    return dict(
        completed=reason is None,
        reason=reason,
        steps_advanced=e.step_count - initial_step,
        effort_limits=applied,
    )
