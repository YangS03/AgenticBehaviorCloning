# SPDX-License-Identifier: Apache-2.0
"""Is the state of a single-world execution a valid simulation result?

Not valid: a value that is not finite, or a robot joint speed beyond ``speed_bounds`` (a diverged robot is finite for a
while). A batch of worlds is checked on the device instead, per world (``WorldExecution._check_capacity``).
"""
import numpy as np

from ars.world.physics.core.execution.speed_bounds import bound_of

FIELDS = ('body_q', 'body_qd', 'joint_q', 'joint_qd', 'particle_q', 'particle_qd')


def require_valid_state(execution):
    """Raise FloatingPointError when the state is not valid. Only with ``solver_options.nonfinite = 'fault'``: other scenes
    keep running and their health signal ``nonfinite`` counts the same values."""
    options = execution.config.solver_options
    if options is None or options.nonfinite != 'fault':
        return
    for name in FIELDS:
        value = getattr(execution.state_0, name, None)
        if value is None or not len(value):
            continue
        bad = np.flatnonzero(~np.isfinite(value.numpy().reshape(len(value), -1)).all(axis=1))
        if len(bad):
            index = int(bad[0])
            label = execution.model.body_label[index] if name.startswith('body_') else str(index)
            raise FloatingPointError(f'non-finite {name}[{index}] ({label}) after control step; state is not a valid result')
    if not execution.model_bindings:
        return
    speed, bound = np.abs(execution.state_0.joint_qd.numpy()), bound_of(execution)
    if (speed > bound).any():
        index = int(np.argmax(speed / bound))
        raise FloatingPointError(f'robot joint speed {speed[index]:.3g} at DOF {index} is beyond {bound[index]:.3g}, more than '
                                 'a simulation step resolves; state is not a valid result')
