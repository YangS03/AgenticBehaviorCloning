# ars.base.sim

Simulation code shared by all engines: health grades, the whole-scene checkpoint composer, readback of fixed models and solver lookup.

The physics loop is not here, but its interface contract is written in the [INTERFACES](INTERFACES.md) of this folder:
- `Execution`/`WorldExecution` are in `world.physics.core.execution` (`execution.py`, `worlds.py`).
- `SimBus` is in `app.runtime.session.bus`.
- `ParticleConstraints` is in `world.physics.effects.common.particle_constraints`.

## Scope

- The package is in the base group (rank 1). It does not import world.scene, world.render, app.runtime or app.evaluation, reads no task files and has no UI.
- `world.scene.compiler.compile_scene(...)` creates the Execution.
- Stepping, readback and control writes must run in the thread that created it, with the device lock held. Other threads go through SimBus or the command service.

## Modules

| Module | Content | Users |
|---|---|---|
| [health.py](health.py) | Run health: grades each world OK, DEGRADED or INVALID from sampled signals (`ars.run-health.v1`); pure functions without an engine | Execution health hook, pipeline, check PHY-09, acceptance |
| [checkpoint/composer.py](checkpoint/composer.py) | `SceneCheckpoints`: captures the whole scene at a control step boundary, restores it with a protection point and freezes on failure. `world.scene.checkpoints` passes in the providers; `world.physics.core.registry.providers_for` sets their order | Execution, app.runtime.session.checkpoint, app.evaluation.checkpoint |
| [readback.py](readback.py) | Bounded host readback for checks of the fixed model | checkpoint.composer, MuJoCo CUDA checkpoint, robots.ik |
| [cohesive.py](cohesive.py) | Bilinear cohesive damage model for films and peeling | Film and peeling effects of world.physics |
| [solvers.py](solvers.py) | Finds SolverMuJoCo inside native, one-way and FBA solvers | world.physics, world.robots.ik |

## Things to know

- `run_health` observes; it does not roll back. INVALID does not freeze a world.
- Exceptions of the grades:
  - PEN_WARN and BOUNCE do not count while a robot is in contact and for `settle_s` after it.
  - JOINT_FAIL does not count while an actuator pushes the joint towards its limit.
  - `particle_penetration_m` of FBA cloth is measured on the contact surface of the last substep; above `penetration_hard_m` it gives PEN_FAIL.
- Published snapshots, topology, host observations and whole-scene checkpoints are four different things. You cannot continue a simulation from a snapshot.
- After a failure only the old, stale frame is published. This is not a physical rollback.
- `solver_options.nonfinite="fault"` checks for non-finite values; the default `continue` does not.
- Checkpoints are off by default. Which combinations can use them is in the [physics contract](../contracts/physics/README.md#checkpoint-data-and-admission).
- Accumulated angle, release state and trigger step of rules belong to the Execution and its checkpoints (see [INTERFACES](INTERFACES.md#rule-state)).
