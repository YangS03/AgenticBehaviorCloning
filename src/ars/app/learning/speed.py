# SPDX-License-Identifier: Apache-2.0
"""The joint speeds of learning simulations (training, reset sets, their experts)."""
from ars.base.contracts.robots.control import RL_SPEED_FRACTION


def learning_speed(execution):
    """Robots whose scene sets no speed_fraction move at RL_SPEED_FRACTION here, whatever the default of other sessions, so
    trained policies and reset sets keep their meaning. Returns the execution."""
    from ars.world.physics.control.stack import control_stack_of
    if (stack := control_stack_of(execution)) is not None:
        stack.set_default_speed(RL_SPEED_FRACTION)
    return execution
