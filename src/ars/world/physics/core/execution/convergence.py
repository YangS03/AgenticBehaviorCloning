# SPDX-License-Identifier: Apache-2.0
"""One warning per execution when MuJoCo's constraint solver stops at solver_iterations instead of its tolerance."""
import warnings

from ars.base.contracts.physics.seam import MUJOCO_ITERATION_BIT


class IterationLimit:
    """Part of Execution."""
    _iterations_warned = False

    def _check_iteration_flags(self, flags, step):
        # MuJoCo-Warp: the overflow flags stay set until the next capacity check, which has just read them.
        if (flags & MUJOCO_ITERATION_BIT).any():self._warn_iterations(step)

    def _check_c_iterations(self, step):
        # MuJoCo C keeps the count of the last substep only, so every control step reads it.
        if self._iterations_warned:return
        d = self._mujoco_c_data()
        if d is None:return
        options = self.config.solver_options
        noslip = (options.noslip_iterations or 0) if options is not None else 0  # a no-slip pass counts in solver_niter
        if d.solver_niter.max() >= self.config.solver_iterations + noslip:self._warn_iterations(step)

    def _warn_iterations(self, step):
        if self._iterations_warned:return
        self._iterations_warned = True
        warnings.warn(f"MuJoCo stopped at the iteration limit by control step {step} (solver_iterations="
                      f"{self.config.solver_iterations}): contacts are not solved to tolerance and may add energy. "
                      "Raise solver_iterations in the scene.", RuntimeWarning, stacklevel=3)
