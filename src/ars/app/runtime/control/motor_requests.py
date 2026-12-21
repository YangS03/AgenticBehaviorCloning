"""The worker commands `motors` (an unrecorded read) and `enable_motors` of a robot with simulated motors
(base.contracts.robots.motor_state)."""
from dataclasses import asdict

from ars.world.physics.control.stack import ControlStack


COMMANDS = frozenset({'motors', 'enable_motors'})


def run(service, name, **payload):
    if name == 'motors':
        return read(service.execution, **payload)
    service.interrupt_history('motor enable')
    service.history.boundary('motor enable')
    return enable(service.execution, **payload)


def read(execution, instance):
    """{spec: MotorSpec, state: {field: [per joint]}} of the robot, or None without a motor model."""
    stack = ControlStack.of(execution)
    spec = stack.motor_spec(instance)
    return None if spec is None else dict(spec=asdict(spec), state=stack.motor_state(instance))


def enable(execution, instance, joints=None):
    """The device's enable request: {joint: reason}, '' = enabled."""
    return ControlStack.of(execution).enable_motors(instance, joints)
