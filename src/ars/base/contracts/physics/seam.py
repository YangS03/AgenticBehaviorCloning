"""Physics seam contracts: what management code (runtime, evaluation, render) may rely on.

Structural types only: no Newton/Warp import and no behaviour. world.physics.core.execution.execution.Execution and
world.physics.core.execution.worlds.WorldExecution implement PhysicsSession without inheriting from it; the
backend internals keep sharing the Newton Model (architecture decision A1).
Rules: docs/architecture/bus-contract.md, section "Frames and physics steps".
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ContextManager, Protocol, runtime_checkable


active_command = ContextVar('physics_active_command', default=None)

CONTACTS_AFTER_RESTORE = 'contacts are invalid after a checkpoint restore until a control step completes'

MUJOCO_CAPACITY_KINDS = {
    1 << 0: 'NEFC', 1 << 1: 'NJMAX_NNZ', 1 << 2: 'BROADPHASE', 1 << 3: 'NARROWPHASE',
    1 << 4: 'CCD', 1 << 5: 'HFIELD', 1 << 6: 'CONTACT_MATCH', 1 << 7: 'NVMAX',
    1 << 8: 'EPA_HORIZON', 1 << 11: 'TACTILE',
}
MUJOCO_CAPACITY_BITS = sum(MUJOCO_CAPACITY_KINDS)
MUJOCO_ITERATION_BIT = 1 << 9  # ITERATIONS: a solve stopped at opt.iterations; a warning, not a capacity fault
# MuJoCo-Warp Data buffers a step reads before it writes them: fwd_position -> make_constraint (the Jdot*qvel term of
# equality constraints, e.g. a 2F-85 linkage connect) uses the previous step's velocity stage before
# fwd_velocity -> com_vel recomputes it (mujoco_warp 3.12 and 3.15; MuJoCo C 3.15 recomputes first). Checkpoints save
# them (world/physics/backends/mujoco/cuda_codec.py); every physical state write clears them in the written worlds
# (native.execution.Execution._state_written), since Newton's SolverMuJoCo.reset leaves them.
MUJOCO_WARP_STEP_CARRY = ('cvel', 'cdof_dot')

# Sleeping (MuJoCo 4, solver_options.sleep): tree_asleep is the per-tree sleep counter the next step advances (asleep
# trees are skipped by the integrator and the solver); the awake sets and counts are what the next step reads before
# it recomputes them (MuJoCo-Warp update_sleep). None of them is in the INTEGRATION vector, so a restore without them
# would continue with the sleep state of the moment of the restore.
MUJOCO_WARP_SLEEP_CARRY = ('tree_asleep', 'tree_awake', 'ntree_awake', 'body_awake', 'body_awake_ind', 'nbody_awake',
                           'dof_awake_ind', 'nv_awake')
# Per-world fault bits of a batched session (world.physics.core.execution.worlds health signals; learning reads them).
# FAULT_NONFINITE: invalid state, non-finite or a robot speed no simulation step resolves. FAULT_CONTROL: a non-finite
# actuator input was refused.
FAULT_OVERFLOW, FAULT_NONFINITE, FAULT_CONTROL = 1, 2, 4
# MuJoCo 4 spring yield (elasto-plastic joints/tendons): the Newton custom attributes the robot importer declares
# (world.robots.adapters.newton) and the MuJoCo solver writes into the MjSpec (world.physics.effects.mujoco.plasticity).
SPRINGYIELD_ATTRIBUTES = ('mujoco:dof_springyield', 'mujoco:tendon_springyield')


class UnsupportedPhysics(ValueError):
    """An imported MJCF feature that Newton SolverMuJoCo cannot run as authored on CPU and CUDA; `features` names them.

    Raised by the robot importer (world.robots.validation) and by solver assembly (cuda-only refusals)."""
    def __init__(self, features):
        self.features = tuple(features)
        super().__init__('unsupported MJCF physics: ' + ', '.join(self.features))


@dataclass(frozen=True)
class PhysicsCaps:
    """Capabilities of one physics session, computed once when it is built and never changed.

    Consumers compare these fields instead of probing the session (hasattr/getattr or
    model reads). The values describe the built scene, not the backend in general,
    except ``devices``.
    """
    backend: str                  # 'newton'
    solver: str                   # SceneConfig.solver: 'mujoco' | 'xpbd' | 'vbd' | 'fba'
    device: str                   # this session's device, e.g. 'cpu' or 'cuda:0'
    devices: frozenset[str]       # device kinds the backend runs on: {'cpu', 'cuda'}
    stages: frozenset[str]        # configured stages among {'one_way', 'host', 'self_contact', 'fba_coupling'}
    multi_world: bool             # replicated worlds (WorldExecution) or a model with world_count > 1
    world_count: int
    particles: bool               # model.particle_count > 0 (cloth, soft, Host rods)
    rods: bool                    # native rod capsule chains
    cuda_graph: bool              # control-step CUDA graph requested
    checkpoints: bool             # scene checkpoints enabled (CheckpointPort present)
    # What the multi-world session supports (all False for a single-world Execution):
    batched_observation: bool = False   # observe_tensors(): zero-copy device views per world
    batched_reset_states: bool = False  # reset(world_ids, initial=rows): caller rows become those worlds' initial state
    batched_controls: bool = False      # set_controls(rows): imported-robot actuator inputs, clamped on the device
    per_world_faults: bool = False      # capacity overflow / non-finite state flag the world (world_faults, health_signals)
    per_world_params: bool = False      # the solver takes per-world model parameters (MuJoCo-Warp notify_model_changed)


@runtime_checkable
class CheckpointPort(Protocol):
    """Scene-checkpoint operations management code may call; owner thread only.

    Every method acts on the session that returned the port and keeps that session's
    checkpoint transaction rules (ready barrier, fault blocking, generation match).
    """
    @property
    def gates_file_scope(self) -> bool:
        """True when begin/restore must first require a complete file-scope capability."""
    def require_action(self, action: dict) -> None:
        """Raise ValueError when ``action`` cannot run under this checkpoint profile."""
    def validate(self, checkpoint: Any) -> None:
        """Structural/identity prevalidation of a SceneCheckpoint against this session (under its lock)."""
    def bind_operation(self, transaction: dict) -> None:
        """Make ``transaction`` the active operation that checkpoint_action() admits."""
    def publication_failed(self, error: Exception) -> None:
        """Fault the session: a checkpoint/branch publication failed, so no further physical step may run."""


@runtime_checkable
class StateView(Protocol):
    """Host-side sketch of one physics step's state (bus slices add the device ring later).

    All data in a view comes from exactly one physics step, labelled by (generation, step);
    data may lag the live session but is never mixed across steps or generations, and a
    consumer must not combine arrays from views with different labels. A view is valid only
    inside the ``with session.read_state()`` block that produced it.
    """
    generation: int
    step: int
    time_s: float
    device: str
    def body_poses(self) -> Any:
        """Body transforms of all worlds (f32x7 per body), the session's own array (no copy)."""
    def deformable_vertices(self, name: str) -> Any | None:
        """Vertex positions of one deformable entity (a view, no copy), or None if it has none."""
    def native(self, kind: str) -> Any:
        """Escape hatch for plugins declaring a native backend, e.g. kind='newton' -> (model, state)."""


@runtime_checkable
class PhysicsSession(Protocol):
    """The physics a management layer sees (implemented structurally by world.physics.core.execution.execution.Execution)."""
    caps: PhysicsCaps
    config: Any                   # base.contracts.scene.config.SceneConfig
    generation: int
    step_count: int
    sim_time: float

    @property
    def checkpoints(self) -> CheckpointPort | None:
        """The checkpoint port, or None when scene checkpoints are disabled."""
    @property
    def checkpoints_enabled(self) -> bool: ...
    @property
    def fault(self) -> dict | None:
        """A copy of the fault that blocks stepping, or None."""
    def read_state(self) -> ContextManager[Any]: ...
    def snapshot(self, *args: Any, **kwargs: Any) -> dict: ...
    def step(self, *args: Any, **kwargs: Any) -> Any: ...
    def reset(self, *args: Any, **kwargs: Any) -> Any: ...
    def close(self) -> None: ...
    def checkpoint_capabilities(self) -> dict: ...
    def capture_checkpoint(self) -> Any: ...
    def restore_checkpoint(self, checkpoint: Any) -> Any: ...
    def checkpoint_action(self, transaction: dict) -> ContextManager[None]: ...
    def release_rigid(self, body: str | None = None, *, internal: bool = False) -> list: ...
    def rigid_drag_state(self) -> list: ...
    def diagnostics(self, *args: Any, **kwargs: Any) -> dict: ...
