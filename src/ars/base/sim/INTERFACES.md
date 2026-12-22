# ars.base.sim interface

Contract of the execution (`Execution`/`WorldExecution`, code in `world.physics.core.execution`), bus, coupling order, faults and whole-scene checkpoints. For an overview see the [README](README.md).

## Execution and ownership

`world.scene.compiler.compile_scene(config, *, device, use_cuda_graph, cache, num_worlds=None, progress=None, checkpoints=False, checkpoint_context=None, warmup=True, worlds_mode='batched')` builds an Execution, or a WorldExecution if `num_worlds` is given. The Execution alone owns model, solver, Control, both States, clock, graph and dynamic constraints. The creating thread and the device lock protect it. Access from another thread or after close is refused.

Construction runs a warmup of two real control blocks (the CUDA graph is captured between them), then copies the start state back and clears forces and controls. The warmup does not count in step_count or sim_time. A reset without checkpoints restores the start state and runs the same warmup, so an execution after reset equals a new one.

| Interface | Behavior |
|---|---|
| `step(count=1)` | Advances whole control steps. A capacity, finiteness or health failure latches a fault and publishes nothing new |
| `reset()` | Restores start state, controls, both buffers and contexts; generation rises. With checkpoints on it restores the initial checkpoint |
| `snapshot()`, `topology_snapshot()` | Independent host copies with configuration identity and world/generation/step/time; not a state to restore |
| `read_state()` | Borrows the current state inside the owner and device lock after a device sync. Do not change it or keep an alias |
| `invalidate_graph()`, `captured`, `diagnostics()` | Capture again after invalidation; report the real graph path, range and reason |
| `close()` | Waits for the device and frees this scene; a shared host engine stays open |

Units are m, s, kg, Z up, xyzw; body_qd is the world velocity of the center of mass ([contracts](../contracts/README.md)). If there are bindings, model_bindings or `config.objects`, construction runs an initial FK, so home positions and body_q agree.

Defaults: use_cuda_graph and sleep_steps are required; checkpoint_mode=None means off; bindings, spans, topology and effects are empty; warmup=True. compile_scene passes in the factories `rigid_dragger` and `static_positions` and the FBA effect. generation=None in a control write skips only the comparison of the generation, not the owner and mode checks. `Execution.robots.set_actuator_controls` has world_id=0; the control writes of WorldExecution have world_id=None. SimBus has queue_wait_s=30 and reply_window_s=30, `pump(budget=64)`.

### WorldExecution

Identical worlds with contiguous indices, one `world_id` per world.

- **Reset and generations.** A full or partial reset raises `world_generations` of the chosen worlds and the global generation once. Control writes without world_id act on world 0 and check the global generation; with world_id they check the generation of that world.
- **Batched interface** (all tensors stay on the device):
  - `observe_tensors()`: torch views without a copy: `body_q (W,bodies,7)`, `body_qd (W,bodies,6)`, `joint_q (W,coords)`, `joint_qd (W,dofs)`, `ctrl (W,actuators)`; valid until the next step or reset.
  - `reset(world_ids, initial=...)`: `initial` holds some of the same columns, one row per chosen world, as the new start state; missing columns use the scene's start.
  - `reset_where(mask, initial=None)`: chooses worlds with a bool mask on the device; `initial` has one row per world and rows that are not chosen are ignored.
  - `set_controls(values, world_ids=None)`: writes the actuator inputs (n, actuators) and clips them to ctrlrange. `actuators` is the number per world.
- **No host sync.** `step()`, `reset()` and `reset_where()` do not wait for the device. Do not change `initial` or `mask` in place before the next ordered read. Host reads (`.numpy()`, `snapshots()`, `world_faults`) are ordered after them.
- **Faults per world.** `world_faults` (int32, (W,)) marks only the world concerned; the others continue. Bit 1: capacity overflow. Bit 2: invalid state, either not finite or with a robot speed that one simulation step cannot resolve (`speed_bounds.impossible_speeds`). Bit 4: `set_controls` or a gait policy gave a non-finite input; it was refused and the last input stays. `reset([w])` clears the mark. An error that belongs to no world still latches a global fault, which only a reset of all worlds clears.
- **Health.** `health_signals()` returns the fields documented in [health.py](health.py) in one copy. `health_tensors()` returns the same per-world columns and `faults` as torch views. Peak values are the maximum since the last call or reset; counts and energy are those of the last step. The contact pool of MuJoCo-Warp is shared by all worlds; constraint rows are per world.
- **Model parameters per world** (MuJoCo-Warp on CUDA): `world_params()` returns copies of shape_mu, body_com/mass/inertia/gravcomp, joint_friction/damping/armature and actuator_gainprm/biasprm/forcerange with a world dimension. `set_world_params(**tensors)` writes them back for the next step; `world_param_labels()` gives the column order. `gravity_compensation()` is a view (W, dofs) of the compensation forces of the last step. `set_joint_forces((W, dofs))` sets extra joint forces until the next write or reset.
- MuJoCo-Warp on CUDA is not bitwise repeatable: two equal runs of 60 steps differ by about 2e-5 m. A reset gives the start state bit by bit.

## Commands, bus and boundary conditions

The first pump or publish of SimBus fixes the owner. In the owner thread call runs directly; other requests are queued. A request that times out in the queue is cancelled with outcome=not_executed. A running request reports RUNNING regularly; a second request with the same id joins it. Close raises BusClosed and wakes all waiters. publish takes over the sample; snapshot and wait_for_* return copies; encoded returns shared bytes. Each publish raises `published`. `wait_for_publish(after, timeout)` returns `(number, latest copy)` or None after the timeout; publications in between are skipped. The long-term rules are in the [bus contract](../../../../docs/architecture/bus-contract.md).

`set_joint_targets`, `set_actuator_controls`, `set_joint_positions`, particle boundaries, rigid drags and static positions obey generation and owner.

- `set_joint_positions(instance, values, *, generation=None)` writes physical state: slide and hinge joints of the instance in world 0, within their limits (1e-6 tolerance). It writes both state buffers, sets velocities to zero and runs one FK. It does not change actuator inputs or TCP goals. With checkpoints on it needs a ready transaction. WorldExecution refuses it.
- `apply_carry(...)` writes the state that a scene reload brings along: `coordinates` and `targets` are `(start, values)` slices of joint_q and joint_target_q, `controls` are `(actuator, value)`. It is refused with checkpoints on, except with `rebuild=True` (rigid cutting). Planning is in app/runtime/session/scene_carry.py.
- `static_positions`, `set_static_position` and `environment_version` do not advance physics. Static edits are refused with checkpoints on.

ParticleConstraints holds particle sets: a held particle has zero inverse mass and is set after each solve. A moving boundary is interpolated in world position and xyzw over a number of control steps. Overlapping active sets are refused. release restores the mass, keeps the last velocity and syncs both buffers. A lost connection frees only temporary constraints; reset restores permanent ones. A host ride and other node writes share one exclusive lease. rigid_drag of a native rod uses the published body_index of its middle segment.

## Coupling order, observation and faults

- **Native substep:** clear forces, collide (not for the MuJoCo solver), solve, swap the states, eval_ik (joints without MuJoCo). substeps must be even, so the state at a control boundary is always the same buffer. The BVH of self-contact is rebuilt before each control step outside the graph.
- **OneWay:** MuJoCo rigid bodies first, then VBD with collisions at the new rigid poses. Nothing acts back on the bodies.
- **Host without exchange:** runs after the control step. Mirrored poses are interpolated over the host substeps. Feedback is applied in the next control step, smoothed (rising EMA 0.35, dv_max 0.5). A DIVERGED result is refused at once. `host_snapshot` and `host_contacts` use engine data; host particle_qd is a difference of positions.
- **Host exchange:** the host runs at interval boundaries outside the graph and commits once after a whole control step. A failed graph capture does not fall back to eager here or with checkpoints. A CPU graph, an impulse graph without exchange, and unverified materials or robots are refused.
- **FBA:** checks finiteness and contact capacity every substep. coupling_snapshot returns v4. diagnostics report the outer eager path and the inner FBA graph separately.

A failure in the middle of a step latches a `fault`. Only the old stale sample is published and nothing is retried. Clear it with reset, rebuild or close, as the fault says.

Finiteness is checked only with `config.solver_options.nonfinite == "fault"`: the first non-finite row of body, joint or particle state raises FloatingPointError with field, index and body label. If nothing on the host needs every step (host callbacks, wiping, scene rules, self-contact), the wait for the device and the checks of capacity and finiteness happen at the next boundary (snapshot, read_state, checkpoint, wheel odometry, `settle()` before a command receipt). Overflow bits stay set, so nothing is missed. A MuJoCo-Warp overflow message names the OverflowType and mujoco_njmax/nconmax (declared or auto-sized).

## Whole-scene checkpoints

`capture_checkpoint`/`restore_checkpoint` need the mode to be on and a closed ledger: every field of the state must be covered. At a control step boundary SceneCheckpoints captures both States, dynamic controls, VBD history, drag buffers and TCP goals; for a host also particle buffers, native states and coupling context; for FBA its history, boundaries and MuJoCo state. Each provider has namespace, version, json_fields, identity, check_live, capture, validate and restore; its field names start with the namespace (native., vbd., mujoco., superdex., fba., constraints., world., runtime., evaluation.).

### Transactions and faults

- Restore first saves a protection point, then copies in place and verifies. Success gives a new generation without a physics step. If the copy and the protection restore both fail, the Execution is frozen.
- A failed capture latches the fault `checkpoint_capture`. When a capacity or disk write fails, the CommandService pauses in a controlled way.
- With checkpoints on, control actions go begin, ready, update, end; `checkpoint_action` checks the active transaction, ready and generation. Particle pin/move/ride/release run only through adapted owners inside a ready transaction.
- A native error while a host boundary changes latches `host_boundary_mutation` or `host_boundary_release` and stops stepping. Freezing does not undo a partial write.

### Ledger and identity

`Execution.checkpoints` is the CheckpointPort of [base.contracts.physics.seam](../contracts/physics/seam.py) (None when off): `gates_file_scope`, `require_action(action)`, `validate(checkpoint)`, `bind_operation(transaction)`, `publication_failed(error)`. Runtime and evaluation use only this port.

`Execution.checkpoint_capabilities()` returns the ledger of fields, layout digest, model and asset identity, required and verified guards, the real graph and replay_count, and the scopes (UNQUALIFIED is not STRICT). Before the build it returns the configuration preflight; with a fault it returns BLOCKED. An unknown field, or a changed owner, binding, parameter, address or model, is refused.

- `world.physics.core.registry.providers_for(execution)` gives the providers in a fixed order: native, VBD, particles, constraints, MuJoCo, SuperDex, OneWay, FBA, effects, World, Runtime. A missing provider raises ValueError. Each provider file lists in `PINNED` the backend modules whose meaning it relies on.
- MuJoCo and host checkpoints are bound to their graph; after a new capture, build a new execution. After a restore the Newton state can be published, but quantities derived by MuJoCo are valid only after the next full control step.
- Mesh identity compares real vertices, indices and source faces. The same assets may move to a new path; a restore into another model is refused before any write.
- Fixed model data is read back in bounded batches (at most 4 MiB) each time; there is no cache across transactions.
- `checkpoint_context` (evaluation environments) adds episode, done and goal timers to the same ledger.

### Particles, regions, OneWay and FBA

- Plain VBD particles save positions, velocities and forces of both States; solver scratch data is rebuilt in the next step.
- `BoundaryCheckpoint` saves flags, masses, offsets, targets, poses and progress of ParticleConstraints. Restore fills them in place and does not replay pin, move or release.
- OneWay saves rigid integration, particles, previous state and region boundaries per component and checks them together.
- For `host.permanent_tet_boundaries.v1`, the fixed selection is part of the host identity. A restore with another fixed set is refused.

### All worlds

`compile_scene(..., num_worlds=N, checkpoints=True)` supports only identical XPBD bodies and joints. `WorldCheckpoint` stores `world_steps` with State and Control. Generations are not restored; they rise together after a successful restore. With checkpoints on, reset and restore always cover all worlds. `set_joint_targets(..., world_id=..., generation=...)` needs a ready transaction.

## Python entries

```python
# execution.py
Execution(model, solver, collision, config, *, use_cuda_graph, sleep_steps, bindings=(), particle_spans=(), rod_spans=(), model_bindings=(),
          deformable_topology=(), checkpoint_mode=None, checkpoint_context=None, rigid_dragger=None, static_positions=None,
          checkpoint_providers=None, body_drag=None, effects=(), health_contacts=None, cloth_health=None, base_drives=None,
          render_materials=None, render_srgb=(), render_skins=(), batched_controls=False, warmup=True)
[property] Execution.checkpoints_enabled / checkpoints / captured / sim_time / fault / environment_version
Execution.caps                                                          # base.contracts.physics.seam.PhysicsCaps, computed once at the end of the build
Execution.checkpoint_capabilities(); Execution.capture_checkpoint(); Execution.restore_checkpoint(checkpoint)
Execution.checkpoint_action(transaction); Execution.read_state()          # context managers
Execution.invalidate_graph(); Execution.step(count=1); Execution.settle(); Execution.reset(); Execution.health_signals()
Execution.static_position_capability(); Execution.static_positions(); Execution.set_static_position(entity, position, *, generation=None)
Execution.drag_rigid(body, position, quaternion, *, generation=None); Execution.release_rigid(body=None, *, internal=False); Execution.rigid_drag_state()
Execution.drag_body(body, position, quaternion, *, generation=None); Execution.release_body(); Execution.body_drag_state()   # body_drag owner factory
Execution.particle_boundary(action, entity, name, *, generation=None, **values); Execution.release_transient_particles()
Execution.robots   # RobotControls (execution/controls.py): robot commands; state stays on the Execution
Execution.robots.set_actuator_controls(instance, values, *, generation=None, world_id=0, keep_effort=False)   # ranges compared in the stored ctrl dtype
Execution.robots.set_joint_positions(instance, values, *, generation=None)
Execution.robots.apply_carry(coordinates, *, targets=(), controls=(), zero=None, velocities=(), rebuild=False)   # scene reload carry: (start, values) joint_q / joint_target_q slices, (index, value) ctrl
Execution.robots.set_joint_targets(effector_id, values, *, generation=None)
Execution.robots.actuator_effort_cap(...); .set_actuator_effort_cap(...); .actuator_effort_limits(...); .park_base(key); .wheel_state(key)
Execution.snapshot(); Execution.host_snapshot(); Execution.coupling_snapshot(); Execution.host_contacts(entity)
stored_rounding(array)   # StoredValues: float -> value stored by that Warp array's dtype (read from the buffer); range checks compare through it; .text(v) prints v as that dtype does
Execution.topology_snapshot(); Execution.diagnostics(); Execution.close()
# worlds.py
WorldLayout(count, bodies, shapes, joints, coords, dofs, targets)
WorldLayout.check_world(world); WorldLayout.span(world, field); WorldLayout.validate(model)
WorldExecution(*args, layout, **kwargs); WorldExecution.step(count=1)
WorldExecution.robots.set_joint_targets(effector_id, values, *, world_id=None, generation=None)   # WorldRobotControls
WorldExecution.robots.set_actuator_controls(instance, values, *, world_id=None, generation=None)
WorldExecution.reset(world_ids=None, initial=None); WorldExecution.reset_where(mask, initial=None); WorldExecution.snapshots(); WorldExecution.snapshot(world_id=0)
WorldExecution.observe_tensors(); WorldExecution.set_controls(values, *, world_ids=None); WorldExecution.actuators
WorldExecution.health_signals(); WorldExecution.health_tensors(); WorldExecution.world_faults; WorldExecution.world_steps; WorldExecution.world_generations
# bus.py
QueueExpired(message); BusClosed
SimBus(*, queue_wait_s=30., reply_window_s=30., freeze_check=None); SimBus.pump(*, budget=64); SimBus.progress()
SimBus.call(fn, *args, request_id=None, **kwargs)
SimBus.call_as(command_class, fn, *args, request_id=None, requests=None, request_body=None, wait_for_completion=False, **kwargs)
[property] SimBus.snapshot / closed; SimBus.publish(snapshot, *, readback=True); SimBus.stats()   # COMMAND_CLASSES, HISTOGRAM_BUCKETS
SimBus.wait_for_step(*, after, generation=None, timeout=None); SimBus.published; SimBus.wait_for_publish(*, after, timeout); SimBus.encoded(*, after=None, timeout=0.); SimBus.close(); SimBus.specs(); SimBus.subscribe(needs, *, consumer); Subscription.latest(*, after, timeout); Subscription.close()
# particle_constraints.py
ParticleConstraints(model, bindings, *, substeps, commit)   # Effect PARTICLE_CONSTRAINTS; boundary(action, entity, name, states, **values)
ParticleConstraints.pin(entity, name, states); ParticleConstraints.move(entity, name, position, quaternion, steps, substeps)
ParticleConstraints.release(entity, name, states); ParticleConstraints.release_transient(states); ParticleConstraints.reset(states)
ParticleConstraints.after_substep(state, dt); ParticleConstraints.write_targets(positions, velocities, dt); ParticleConstraints.describe(entity, name)
# checkpoint.py / constraints_checkpoint.py / worlds_checkpoint.py
source_identity()
SceneCheckpoints(execution); SceneCheckpoints.arrays(); SceneCheckpoints.capabilities(); SceneCheckpoints.capture()
SceneCheckpoints.require_action(action); SceneCheckpoints.validate(checkpoint); SceneCheckpoints.restore(checkpoint)
BoundaryCheckpoint(execution)   # arrays/capture/validate/check_live/restore_flags/require_action
WorldCheckpoint(execution)      # check_live/capture/validate/restore/commit/ledger
```

### Results and errors

- step, reset, control writes, invalidate_graph and close return None; snapshot, topology, host, coupling, diagnostics and capability queries return host data. Without a host, host_snapshot, coupling_snapshot and host_contacts raise ValueError. static_position, drag/release and particle_boundary return a description of the control.
- `Execution.step` takes a non-negative int (0 does nothing); the command step.count is 1..10000. A wrong step count, old generation, unknown target or unsupported combination is a ValueError. Wrong thread, access after close and a fault are RuntimeErrors. Device and backend errors pass through.
- WorldExecution.step advances all worlds; if it fails in the middle, the finished steps count. snapshot(world_id=0) returns one world, snapshots a list.
- SimBus.call and call_as return the result or raise the error of the called function; pump returns the number of requests; wait_for_step returns a copy; encoded returns (int, bytes) or None.
- ParticleConstraints is called by the Execution through boundary() and release_transient(). SceneCheckpoints methods must be called inside the owner and device lock.

## Rule state

`Execution.rule_events` is None if the scene has no rules, else `[{rule_id,step}]`; snapshot has the same field only with rules. step is the finished control step in which the rule fired; the release acts from the next substep.

A checkpoint stores `rules.angles` (last and accumulated angle), `rules.fired` (step, -1 if not fired) and eq_active of the solver. reset restores the start; restore brings back the same trigger state.
