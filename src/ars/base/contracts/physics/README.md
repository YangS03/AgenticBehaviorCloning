# ars.base.contracts.physics

Plain data contracts of the physics side: the seam that management code may depend on, the list of physics effects, the coupling description, checkpoint admission and mechanism rules. Execution (world.physics.core.execution), world.scene.compiler and app.runtime use them.

| Module | Content |
|---|---|
| [seam.py](seam.py) | Physics seam: the part of the physics that runtime, evaluation and render code may depend on |
| [effects.py](effects.py) | List of physics effects `EFFECTS` (plain data) and the hook base class `Effect` that Execution calls |
| [coupling.py](coupling.py) | `describe_coupling(config)`: how the coupling is scheduled; `WRENCH_PAIRINGS` and `wrench_pairings(config)`: which backends return forces to each other |
| [contacts.py](contacts.py), [cohesive.py](cohesive.py) | Data and math of contacts and cohesive zones |
| [mechanisms.py](mechanisms.py) | Rules of the mechanisms in a behavior sidecar (detent, ratchet, lock) and their native MuJoCo form |
| [threads.py](threads.py) | Thread engagement of free parts: math, state machine (`ThreadEngageRules`) and the native MuJoCo carrier (`add_behavior_threads`) |
| [../checkpoint.py](../checkpoint.py) | Checkpoint data values, size limits and configuration preflight |

## Physics effects

An effect is a solver, a coupling between two solvers, or a stage that changes physical state (wiping, cutting, dragging). `EFFECTS` is a tuple of `EffectInfo`: name, kind, the SceneConfig field that turns it on, the Newton fields it reads and writes, flags for multi-world, CUDA graph and checkpoints, its capability tree nodes and its agent tools. It does not import Warp, so agent tools can read it.

The live objects derive from `Effect`. `world.physics.core.registry.build_effects` returns them in the order of `EFFECTS`, which is also the call order; there are no priorities. Execution calls only the `HOOKS` that a subclass overrides: before_control, before_forces, before_substep, before_solve, after_substep, exchange, after_control, check, reset, invalidate_graph and close. `checkpoint()` returns a checkpoint provider or None, `render()` returns render data and `snapshot()` returns a small JSON that is merged into `Execution.snapshot()`. `effect(execution, name)` returns a live object. Combined solvers (OneWay, FBACoupler, ParticleCoupler) count as solvers; their coupling runs inside their step.

| Name | Content |
|---|---|
| `particle_constraints` | Particle boundaries |
| `host` | SuperDex host: body forces at the start of a substep, exchange, boundary commands |
| `self_contact` | VBD self-contact |
| `scene_rules` | Release rules and behavior sidecars |
| `fba` | FBA solver, including fba_coupling: node boundaries, coupler clock and graph, finite checks, checkpoint |
| `porous_absorption` | Porous FBA soft bodies take up water from a PBF bath (`porous_bath`) |
| `cutting` | Rigid cutting: done by world.scene.cutting between control steps; the checkpoint holds cut history, open kerfs, blade tracks and cutting force |
| `cable_cutting` | Cuttable cables: rebuilt after a cut |
| `wiping` | Wiping (stain fields); the checkpoint holds the erase mask of each surface |
| `cloth_uipc` | libuipc cloth: MuJoCo bodies are mirrored as libuipc rigid proxies and contact forces return to body_f (see [deformables](../../../../../docs/specs/deformable.md)) |
| `writing` | Writing, wet surfaces and key displays |
| `peeling` | Paring and skin peeling |
| `passive_force` | MuJoCo passive elements (`passive_forces`) |
| `fluid` | Liquid boxes: buoyancy and drag (`SceneConfig.fluid.liquids`) |
| `surface_fluid` | 2D free surface layer in a container |
| `particle_lifecycle` | Particle activation, absorption, evaporation and drainage |
| `thermal` | Lumped temperature and heat transfer |
| `gas` | Tracer gas sources |
| `roller_axes` | Roller axes of mecanum wheels |
| `control_stack` | Robot control stack (interpolation and joint controllers, see [robots](../robots/README.md)), runs before each substep |

## Solvers

[../solvers.py](../solvers.py) has one `SolverInfo` row per backend: the solvers `mujoco`, `vbd`, `xpbd`, `fba` (`SceneConfig.solver`), the couplers `one_way`, `host`, `fba_coupling`, `particles`, the VBD particle iterations `vbd` and `nedo` (`vbd_backend`, in `ITERATIONS`) and the particle solvers `pbf` and `mpm` (`PARTICLE_SOLVERS`). A row states the entity kinds it simulates, the couplers it accepts, its features with the test that proves each, its range rules, the error text of refused features, its options and devices, its checkpoint preflight entries and its effects. The live parts (construction, checkpoint providers, collision) are in `world.physics.core.registry.SOLVER_SPECS`.

`SceneConfig`, `registry.COMBINATIONS` and `assess_configuration` all read these rows. To allow a new combination, add the feature and its test to the row.

## Coupling description

`describe_coupling(config)` is a pure function, used by Execution.diagnostics and the manifest. It describes mode, direction, the one owner of collision, integration and exchange periods, feedback reference point and graph_scope. It does not predict checkpoint admission.

- `host.feedback="contact_points"` needs torque_max (N m). Point forces already include the integration weight, so do not multiply by area. The rigid-side point pos_b is approximate (`contact_points_pos_b_approx`). The torque limit also covers a pure couple. Point feedback does not accept imported robots.
- `contact_impulse` accepts only one tetrahedral body and neutral rigid bodies. Point forces are summed over each host substep about a fixed world origin and applied in the next period at the current center of mass. `exchange_substeps` is only valid with it and needs N/m and H/(N/m) to divide evenly and alpha=1.
- FBA is described as `fba` or `mujoco_fba`: graph_scope is outer_eager and the FBA graph is separate.
- Measurement versions and graph ranges are in the [physics interface](../../../world/physics/INTERFACES.md) and the [base.sim interface](../../sim/INTERFACES.md). A measurement is not a state you can restore and not an exact continuous impulse.

## Checkpoint data and admission

`CheckpointMode.enabled` is a bool, false by default. `Field` holds name, shape, dtype and immutable bytes. `SceneCheckpoint` holds an identity, a step and fields with unique names. Limits: `MAX_METADATA_BYTES` 1 MiB, `MAX_CHECKPOINT_BYTES` 64 MiB, `MAX_RETAINED_BYTES` 256 MiB, `MAX_DISK_BYTES` 1 GiB.

`assess_configuration(config, *, device, use_cuda_graph, num_worlds)` returns the preflight `ars.checkpoint-capabilities.v1`: state BLOCKED or REQUIRES_BUILT_LEDGER, issues, required_guards and limits. It checks only the form of the device name (`cpu`, `cuda`, `cuda:N`). `validate_profile(...)` raises ValueError if there is an issue.

Combinations with VBD history (plain VBD particles, OneWay) are refused after the preflight, because no checkpoint adapter is validated for the installed Newton ([known gap](../../../../../docs/known-gaps/vbd-checkpoints-newton19.md)).

| Combination | Preflight result |
|---|---|
| Plain VBD particles (no rigid bodies, robots, rods, host or OneWay) | `vbd.particles_stateless.v1`; self-contact adds `vbd.self_contact_rebuilt.v1` |
| OneWay (MuJoCo bodies + VBD cloth/soft, no host, rods or self-contact) | `one_way.control_boundary.v1` + `vbd.external_rigid_particles.v1`; full-surface/SDF also needs resource and capacity guards |
| Host (MuJoCo + one tetrahedral body, threads=1) | `host.native_tet_control_boundary.v1`; contact_points, contact_impulse and exchange add `host.contact_exchange_control_boundary.v1`; soft fixed_sets add `host.permanent_tet_boundaries.v1`; contact_impulse with a CUDA graph needs exchange_substeps |
| MuJoCo on CUDA (eager or graph) | `mujoco_warp.integration_velocity_history.v1`; the CPU has no graph |
| FBA | `fba.complete_control_boundary.v1`; graph and multiple worlds are refused |
| Particles (PBF, MPM) | `particles.control_boundary.v1` |
| Multiple worlds | Only identical XPBD bodies and joints, `xpbd.whole_world_clocks.v1` |
| VBD on CUDA with a rod that is not straight at the start | `BLOCKED_BASELINE_NONDETERMINISM` |

The preflight only names guards. The built owner then checks fields, sources, layout, addresses and capacity. The v2 command `checkpoint_capabilities` reports the implementation (complete, scopes) and the separate qualifications (continuation, qualification, performance, deployment); none implies another.

## Mechanism rules

`MechanismRules(mechanisms, joints, array=list)` runs the detent, ratchet and lock rules of a behavior sidecar. `update(q, states)` is called once per control step and returns only the drive targets, joint limits and friction that change. `add_behavior_constraints`, `add_behavior_drives` and `NativeMechanisms` build the same sidecar in native MuJoCo. Fields and values are in the [physics interface](../../../world/physics/INTERFACES.md#object-behavior-sidecar).

## Interface

```text
# checkpoint.py
[property] SceneCheckpoint.nbytes
assess_configuration(config, *, device, use_cuda_graph, num_worlds)
validate_profile(config, *, device, use_cuda_graph, num_worlds)
# coupling.py
describe_coupling(config); wrench_pairings(config)
# effects.py
EffectInfo(name, kind, config_field, pair=(), direction='', reads=(), writes=(), multi_world=False, cuda_graph=True, checkpoint=False, checkpoint_evidence=(), captree=(), tools=(),
           render_channel='', devices=('cpu', 'cuda'), restore=None, determinism='spread', render_support=(), invariants=())
Effect.start(states) / before_control(state) / before_forces(state, dt) / before_substep(state, dt) / before_solve(state)
Effect.after_substep(state, dt) / exchange(state, dt, index, count) / after_control(state, dt)
Effect.check() / reset(states) / invalidate_graph() / close() / boundary(action, entity, name, states, **values) / release_transient(states)
Effect.checkpoint(execution, providers) / render() / snapshot() / diagnostics()
Effect.checks_every_step / checkpoint_particles / boundary_transactional / exchange_substeps
effect(execution, name)
# mechanisms.py
detent_gains(m)
MechanismRules(mechanisms, joints, array=list)
add_behavior_constraints(world, behavior, joint=str, body=str)
add_behavior_drives(m, d, behavior, joint=str)
NativeMechanisms(m, d, behavior, springs, joint=str)
# threads.py
ThreadEngageRules(threads, array=list)
add_behavior_threads(world, behavior, body=str)
```

Tests: [`test_physics_contracts.py`](../../../../../tests/unit/test_physics_contracts.py), [`test_physics_effects.py`](../../../../../tests/unit/test_physics_effects.py), [`test_mechanisms.py`](../../../../../tests/unit/test_mechanisms.py), [`test_thread_engage.py`](../../../../../tests/unit/test_thread_engage.py)
