# SPDX-License-Identifier: Apache-2.0
"""The Backend seam of the shared RL env (ars.app.learning.tasks.goal.env.RLEnv): what a task's simulation supplies.

The shell owns everything shared (actions, reset rows and their sampler, reward, time limits, faults, statistics); a
backend owns the worlds: stepping, writing reset rows, the device view of the state, health flags and the task's goal.
All tensors stay on the backend's device; nothing here may sync with the host per step.

The default backend is ars.app.learning.tasks.goal.backend.FleetBackend (a compiled ARS scene and its Task.goal). A
backend of a task's own simulation (no ARS scene) has no ``execution``: features that read an ARS world execution
(ee_delta actions, fixed_body_pose, cameras, model randomisation, the capacity probe) refuse it.
"""
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Actuation:
    """What RLEnv drives and reads of the action robot (Backend.actuation). Indices are of one world."""
    setpoints: Any        # ars.world.physics.control.setpoints.JointSetpoints of the robot's actuator channels, all worlds
                          # (names, speed_limits, channels, target, setpoint, set, hold, resume_where)
    arm: tuple            # the TCP frame's arm actuator names, in the order of joints
    joints: tuple         # the arm joint names
    gripper: tuple        # the TCP frame's gripper actuator names (rl-task action.gripper.actuators 'from-robot')
    actuators: dict       # actuator name -> ctrl column
    ranges: dict          # actuator name -> (lower, upper) input range
    coordinates: dict     # robot joint name -> joint_q column
    dofs: dict            # robot joint name -> joint_qd column
    tcp_body: int         # body index of the TCP frame
    tcp_local: tuple      # TCP pose in that body: xyz + xyzw
    substeps: int         # physics substeps per control period
    free_bodies: dict     # body index -> dict(com=(x, y, z) in the body frame), bodies on a free joint
    robot_bodies: frozenset
    velocity_limits: tuple  # declared speed limit per DOF (inf where none)
    binding: Any = None   # FleetBackend: the robot's ModelBinding (model randomisation reads it)
    tcp: Any = None       # FleetBackend: the TCP descriptor (ee_delta reads it)


class Backend(Protocol):
    worlds: int
    device: Any                       # torch.device
    columns: tuple                    # reset-set columns write_rows takes: body_q, body_qd, joint_q, joint_qd, ctrl and
                                      # the backend's own (states.npz arrays of the same name, ResetSet.extra)
    control_hz: float
    execution: Any                    # FleetBackend: the ARS world execution; optional (see the module docstring)
    program: Any                      # the batched goal (errors, centre, subjects: goal observation fields and reach)

    def actuation(self, robot: str, tcp: str, speed_fraction: float | None) -> Actuation:
        """The control-stack channels and frames of ``robot`` with TCP frame ``tcp`` ('default': the robot's first);
        speed_fraction (None: the scene's) scales its channel speed limits."""

    def layout(self) -> Any:
        """base.contracts.learning.reset_set.StateLayout of one world, with its names: a reset set must have the same
        names and widths (its scene_sha256 is provenance only)."""

    def step(self, control_steps: int) -> None:
        """Advance every world by control_steps control periods (captured graphs inside)."""

    def write_rows(self, rows: dict, *, worlds=None, mask=None) -> None:
        """Write reset rows (column -> (n, ...) tensors) into the given worlds (index tensor, rows in its order) or the
        masked worlds (bool (W,), rows for all W); the control stack then holds the rows' inputs."""

    def view(self) -> dict:
        """Device state tensors: body_q, body_qd, joint_q, joint_qd, ctrl (worlds first)."""

    def health(self) -> dict:
        """Device health per world: faults, overflow_bits, nonfinite, max_contact_depth, robot_contact, contact_count,
        solver_iterations, solver_iterations_cap."""

    def goal(self, view: dict, time_s) -> Any:
        """The task goal on view at episode time time_s: an object with success (bool (W,)) and reward."""

    def potential(self, view: dict) -> Any:
        """The goal's interval error (W,), the progress potential (lower is closer)."""

    def reset_goal(self, worlds) -> None:
        """Restart the goal's timers and latches in the given worlds (index tensor or bool mask)."""

    def capacity(self) -> dict | None:
        """Solver buffer capacity (rows view, njmax, nconmax and their bounds), or None when not bounded."""

    def close(self) -> None:
        ...


# Optional on a backend:
# - fields() -> {name: (tag, fn(view) -> (W, n) tensor)}: observation fields of the task's own state (a tie's lock, a
#   screw's engagement) beside RLEnv's shared ones (env.FIELD_TAGS; a clash is refused). tag is the tier tag the rl-task
#   observation sides allow; fn runs inside the captured step graph: device tensors only, no host sync.
# - extra_faults(view) -> (W,) bool, abnormal ends only the backend can detect (for example a cloth
# vertex beyond its speed bound). RLEnv ORs them into its failure mask (deep contact, non-finite, diverged): the episode
# ends abnormal and pays the abnormal term. It runs inside the captured step graph: device tensors only, no host sync.
# - candidates(view) -> (W,) bool and confirm(worlds) -> (k,) bool, with the ints confirm_slots and confirm_every: a
#   deferred success check (a tie's hold test on a twin), both or neither. Every confirm_every policy steps, before the
#   step's reward, RLEnv adds the candidates (graph-safe) to a ConfirmQueue, which picks up to confirm_slots worlds
#   (ending ones first, then the least recently tested), and runs confirm on them eagerly (it may sync). The goal's success
#   counts only in worlds whose check passed on that step; the others stay queued until their episode ends.
