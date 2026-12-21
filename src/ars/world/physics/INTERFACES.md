# ars.world.physics interface

Contracts and limits of the physics package. Config types are defined in [contracts/scene](../../base/contracts/scene/README.md). For the list of capabilities see the [README](README.md).

## Assembly and ownership

- `core.assembly.make_solver(model, config, *, checkpoints=False, fba_options=None, particle_spans=(), pieces=None)` builds the solver. `world.scene.compiler` calls it. A coupling (`one_way`, `fba_coupling`) wraps the main solver. An unknown solver raises ValueError.
- `core.registry.build_effects` builds the effects in the order of `EFFECTS` and gives them to the one Execution.
- `core.registry.check_combination(config, num_worlds, mode, use_cuda_graph, *, device, worlds_mode='batched')` runs at the start of `compile_scene`. With `worlds_mode='process'`, `PROCESS_COMBINATIONS` is checked first. If you call make_solver or Execution directly, this check does not run.
- Physics owns the state inside solvers and Host. Execution owns the Newton state, buffers, control period, device lock and life cycle.
- SuperDex is imported only with `host`; without it an ImportError names the extra `[superdex]`. It starts once per process, and the first thread count stays.

## Current source defaults

Values in the scene come first. `ars run` needs `--device` and `--candidate`; `--eager` and `--checkpoints` are off by default. Checkpoints on CPU need `--eager`.

| Config | Defaults |
|---|---|
| SceneConfig | solver=xpbd; control_hz=50 Hz; substeps=4; solver_iterations=None: the solver gives the number (100 for MuJoCo, 4 for XPBD, VBD and FBA; `SolverInfo.iterations`), and an execution warns once when MuJoCo reaches it; host, one_way, self_contact, fba, fba_coupling, solver_options = None |
| Environment and contact | gravity=-9.81 m/s^2; ground_height=0 m; ground_friction=0.5; contact_gap=0.01 m; SoftContact ke=1000, kd=10, friction=0.3 |
| OneWayConfig | full_surface=true; soft_contact_margin=0.01 m; soft_iterations=8 |
| SelfContactConfig | distance=0.002 m; gap=0 m; topological_filter=2; rest_exclusion=0 m; vertex_capacity=32; edge_capacity=64 |
| HostConfig | substeps=4; feedback=auto; threads=1; alpha=0.35; dv_max=0.5 m/s; torque_max, exchange_substeps = None |
| Host material and contact | young=None; poisson=0.3; thickness=0.002 m; stiffness_damping=0.001; contact_penalty=8e7; friction=0.9; contact_padding=0.002 m; friction_falloff, stress_free = None |

### MuJoCo

- **Integrator** implicitfast; `use_mujoco_contacts=true`, `update_data_interval=1`.
- **Capacity:** `mujoco_njmax` and `mujoco_nconmax` are estimated from the scene unless you set values other than 1024 and 256. An overflow is reported as an error.
- **Contact of free objects:** condim=6, torsional friction 0.005 m, rolling friction 0.0004 m, unless the MJCF says otherwise. Robots do not get this default.
- **Friction cone** elliptic and impratio 10, so grasped objects do not creep. If a TCP target is pressed deep into a stack of light objects, the hand may shake by about 1 mm.
- **Contact stiffness:** geoms with MuJoCo's default solref and solimp get solref (2 x substep, 1) and solimp (0.95, 0.99, 0.001). Declared values stay. Values that equal MuJoCo's defaults count as not declared.
- **Multi-point contact** of convex shapes is on; `solver_options.multiccd=false` turns it off.

`solver_options` (MuJoCo only):

| Field | Meaning |
|---|---|
| `cone`, `impratio`, `tolerance`, `ls_tolerance`, `ls_iterations`, `jacobian` | Passed to SolverMuJoCo |
| `noslip_iterations`, `noslip_tolerance` | CPU only |
| `constraint_solver` | `newton` (default) or `cg`. `cg` is much faster on CUDA with hundreds of free simple bodies, but does not converge well with mesh clutter; on CPU it can drop grasped objects |
| `disable` | Any of eulerdamp, filterparent, midphase, nativeccd, refsafe, warmstart. MuJoCo-Warp raises ValueError for flags it does not have |
| `boxbox_ccd` | On CUDA, box pairs use MuJoCo's box function by default; `true` uses the convex path |
| `nonfinite` | `continue` or `fault` |
| `speculative` | Speculative contacts, so that fast objects do not pass through thin plates; CPU only ([example](../../../../examples/mechanics/mujoco4-speculative/README.md)) |
| `sleep`, `sleep_tolerance` | Resting objects are not integrated; CUDA only, not with `cg` or `rk4` ([example](../../../../examples/mechanics/mujoco4-sleeping/README.md)) |
| `deterministic` | CUDA: `off` (default), `run_to_run` or `gpu_to_gpu` |
| `density`, `viscosity`, `wind` | Medium, see [fluids](README.md#fluids) |

`speculative` or `sleep` on the wrong device raises `UnsupportedSolverOption`.

**Restitution:** `restitution` (0..1) of a Box or an entry of `objects` sets how much it bounces, by a direct solref (-k, -b) for all its collision geoms. In a contact of two such objects the lower value counts. It also works on supports with high priority, such as the standard tabletop. In a drop test, e = 0.3/0.6/0.9 gave 0.28/0.58/0.88, with a scatter of 0.05 to 0.1. Other solvers refuse it.

Suction cups that were converted to a sphere keep the CCD settings of the scene. Suction with a box or mesh and a margin turns native and multi CCD off.

## Native contact and one-way coupling

- `scene.soft_contact` sets ke, kd and friction for all soft contacts of the scene.
- **Mass:** a ClothGrid has areal_density x length x width/((nx+1)(ny+1)) per node. A SoftGrid follows Newton's `add_soft_grid`: its total mass is (nx+1)(ny+1)(nz+1)/(nx ny nz) times volume x density (27/8 for 2x2x2 cells).
- **Rods** are chains of capsules in one articulation. A start anchor fixes the root, an end anchor closes the loop.
- **SelfContact** is for VBD cloth. More contacts than the capacity raise RuntimeError, also if it happened in an earlier substep.
- **OneWay**, each substep: step MuJoCo, collide the cloth with the new rigid poses, solve VBD. The rigid bodies do not feel the cloth. Free bodies, imported robots and objects can move cloth, soft bodies or both (both only with `vbd_backend: "vbd"`). v1 robots and rods are refused. `soft_contact_margin` is the detection distance beyond the particle radius.

## Host actors and boundary commands

- One world with one shell, tetrahedral body or rod, together with free MuJoCo bodies or imported robots. Not with OneWay, self_contact or v1 robots.
- The Host sees all colliding shapes of the scene: planes, spheres and boxes exactly, others as signed distance fields.
- Published particle velocity is the difference of two published positions divided by dt, not the velocity inside the engine.
- `Host.boundary(action, entity, name, state, **values)` pins, moves, releases a node set or lets it ride on a body. Moves are interpolated in Host substeps. Fixed sets cannot be changed.
- With feedback `auto`, the contact force is measured at the end of a control period and applied in the next one, filtered with alpha and limited by dv_max. It is a net force at the shape origin, not a force per contact point.
- Values that are not finite and the state DIVERGED raise RuntimeError. Reset restores the start state of the Host.
- Not every material field is used by every actor. Tetrahedral bodies take their material from SoftGrid.

## Explicit feedback and exchange

| Config | Measured and applied | Limits |
|---|---|---|
| `contact_points` | Per contact point in the last Host substep; applied in the next control period; torque limited by torque_max | torque_max (N*m) is required; no imported robots |
| `contact_impulse` | Summed over all Host substeps; applied in the next control period | One tetrahedral body and free rigid bodies, no CUDA graph |
| `contact_impulse` with `exchange_substeps=m` | Exchanged every m native substeps, applied in the next interval | As above, with alpha=1; CUDA substep graph allowed |

N is the number of native substeps per control period, H the number of Host substeps. K = N/m must be an integer and divide H. The delay is always one exchange interval. Impulses are in N*s and N*m*s.

Several effects can exchange within a control period (`core.execution.exchange.ExchangePlan`). Each `exchange_substeps` must divide N. At one boundary, effects that project rigid states run first, then the others. Two projecting effects on the same body are refused.

## Observation and failure

- `Execution.coupling_snapshot()` returns `ars.coupling-measurement`: v1 end values, v2 substep impulses, v3 exchange intervals, v4 FBA reactions per substep. Readers are in [records](../../base/records/INTERFACES.md).
- `host_state/host_contacts` return the data of the engine. `Host.contact_points` is refused if it is unsupported, after divergence, or before the first step after a restore.
- A failed control step is not counted and publishes no healthy frame. Earlier control steps of the same command stay. After a fault, no automatic retry takes place; use reset, rebuild or a checkpoint.

## Diagnostics, static editing and dragging

`probes.inspection.penetration(model, state, collision=None)` returns `ars.penetration.v1`: depth in mm, sorted by depth. It needs the owner lock and one world without particles. It raises RuntimeError if the contact capacity is reached. `read_penetration(execution, state, collision=None)` adds `collision_enabled` per row.

`probes.inspection.body_geometry` and `geometry_extent` read the collision geometry of a body. `probes.kinematics.TCPJacobian` gives the TCP Jacobian in the world frame.

`StaticPositions(execution)` moves declared static shapes without a rebuild and keeps their orientation. It is refused with rods, self_contact, Host scenes without cloth, and checkpoints. A failure restores the old pose.

`manipulation.body_drag.BodyDrag(model, *, dragger=ObjectDragger)`: `resolve(label)`, `movable(index)`, `subtree_mass(index)`, `attach(body, position, quat_xyzw) -> bool`, `release() -> bool`, `apply(state, dt)`, `state()`. It holds one body at a time.

`manipulation.dragging.ObjectDragger(model, *, lin_stiffness=400 N/m, ang_stiffness=8 N*m/rad, damping_ratio=1, max_accel=20 g)` pulls a body to its target with a limited PD force. The body stays fully dynamic.

`core.render_export.export_render_scene(execution, key=())` reads the static data for rendering (`ars.render-scene.v1`) from the Newton model: shapes that are visible or collide, without sites.

## Joint torque readings

`probes.joint_torques.read_joint_torques(execution, state)` (command `joint_torques{}`) works in one MuJoCo world; other solvers return `available: false`. The values belong to the last substep, one substep before the published pose. The result is `ars.joint-torques.v1`:

```text
robots{instance: joints{name: q, qd, tau, unit, limits},
                 actuators{name: ctrl, force, length, joints, forcerange, force_saturated,
                                 ctrlrange, ctrl_at_limit, setpoint, error}}
```

`tau` includes gravity compensation (N*m or N). `setpoint` is given for position servos. Motor current is not given here; if the robot entry has `motor_model`, the command `motors` and the watch class `motor` report it.

## Checkpoint support

`base.sim.checkpoint.composer` selects the providers for the parts of a scene. Capture and restore happen at control step boundaries.

| Provider | Supports |
|---|---|
| MuJoCo (`mujoco`) | CPU and CUDA, one world. Refused: MuJoCo plugins, sensors, user data, sleeping on CPU, `update_data_interval` other than 1, installed versions other than the [declared ones](../../../../README.md#dependency-versions) |
| SuperDex (`superdex`) | One tetrahedral body with one thread; not shells or rods, and not `contact_impulse` with a CUDA graph and without exchange |
| FBA (`fba`) | See [FBA](backends/fba/INTERFACES.md#dynamic-boundaries-and-restore) |
| VBD and OneWay | Refused with the current Newton version |
| Particles (`particle_solver`) | See [particles](core/particles/README.md) |
| Wiping, cutting, behavior, cloth_uipc | Stored by each effect |

- The provider refuses to restore if the model, materials, versions or source hashes differ, or if unknown fields appear.
- Contact queries are invalid after a restore until the next successful step.
- Exact restore and exact continuation are different: prebend on CUDA has no repeatable baseline.
- An effect that changes model values while running asks for them with `execution.model_writes.model_writer(execution, field, rows)` (now `shape_material_mu`) and declares them in `model_writes()` of its provider. `declare_rows(execution, "actuator_force_range", rows)` declares torque ranges of MuJoCo actuators (`ACTUATOR_WRITES`); the effect then writes them into the solver model itself (`effects/mujoco/motors.py`).
- Host node sets that can be pinned exist from the start (`HostConstraintPool`), so a checkpoint can be restored. Fixed node sets of a tetrahedral body are checked by `HostPermanentBoundary`.

## FBA backend

`fba_options` of `make_solver` come from `backends.fba.integration.assembly.resolve_options`. Timing, reactions, materials and boundaries are in the [FBA interface](backends/fba/INTERFACES.md).

## Releasable axis constraints

`build_constraints(builder, constraints)` holds a free body on an axis with two CONNECT constraints 0.1 m apart. `SceneRules.step(state, step)` measures the angle about the axis and turns the constraints off when the release rule holds.

## Object behavior sidecar

A sidecar file (`ars.object-behavior.v1`, scene field `behavior`) gives objects states, constraints, mechanisms and scripts. It is a JSON file in the scene folder, loaded by `effects/common/scene_rules/behavior.py`. It needs MuJoCo and one world, without host, one_way, FBA or v1 robots. It cannot constrain, drive or push robot links.

- **`state [{name, initial, lower?, upper?}]`**: scalar states, limited to [lower, upper]. Snapshots show them in `object_states`; checkpoints store them.
- **`constraints [{id, type: weld|connect|joint|screw|gear, body1 (default world), body2, joint1, joint2, anchor, relpose?, polycoef?, torquescale?, solref?, active}]`**: connect joins the anchor in body1 with the same point of body2. joint keeps `q1 = c0 + c1*q2 + ... + c4*q2^4`. Use solref to make an equality stiffer.
- **`type: screw {id, driver, driven, lead, self_locking?, hold_force?, solref?, active}`**: one turn of the hinge `driver` moves the slide `driven` by `lead` m. `self_locking` (default true) holds the slide with `hold_force` (default 50 N). Set it to false for a rack that can be pushed back.
- **`type: gear {id, driver, driven, ratio, self_locking?, hold_force?, solref?, active}`**: `driven = ratio * driver`. For a rack the ratio is the pitch radius in m/rad. No backlash.
- **`mechanisms [{id, type, joint, ...}]`** on one joint:

  | type | Fields | Use |
  |---|---|---|
  | `detent` | `hold_force, pitch + origin? \| positions, damping?` | Knob positions, catches of drawers and doors |
  | `ratchet` | `pitch, direction, origin?, when?` | One-way clutch, cable tie, jack; turns back while `when` is false |
  | `lock` | `hold_force, when` | Clamp lever, door lock |
  | `friction_hold` | `hold_force` | Laptop hinge, lamp arm |

  `when` is `{"joint" | "state": name, "above" | "below": value}`.
- **`drives [{joint, ke, kd}]`**: position drive on a hinge or slide. Speed drive: `{joint, mode: "velocity", speed, kv, force_limit, when?}`; it brakes while `when` is false.
- **`fits [{id, constraint, state, axis, insert_force, pull_force, position_tolerance?, angle_tolerance?}]`**: parts that snap together, such as a pen cap. The weld closes when body2 is within 2 mm and 0.1 rad (defaults) and is pressed in with insert_force (N); it opens when pulled with pull_force. Counts and measured forces appear in `object_states`, events in `rule_events`. Example: [pen-cap](../../../../examples/articulated/special-objects/pen-cap/README.md).
- **`script {path, params}`**: a Python file in the scene folder with `API_VERSION = 1` and `step(ctx)`, called once per control step. The SHA256 of the file is fixed when it is loaded. Keep lasting values only in `state`; checkpoints do not store module variables.
- **`look [{state, levels: [t1 < t2 ...], shapes, materials | visible | light + intensity}]`**: changes material, visibility or a light with the value of a state. Only Nyx and OVRTX draw it.
- **`threads`**: see below.

`ctx` reads `time`, `step`, `dt`, `params`, `state`, `q(joint)`, `qd(joint)`, `pose(body)`, `distance` and `contact`. It writes `state[...]`, `set_active(constraint, on)`, `set_target(joint, q)`, `set_speed(joint, v)`, `apply_force(body, force, point=None, torque=0)` (world frame, N and N*m) and `open_release(particle group)`. Writes act from the next step.

A scene with a script runs only in a worker started with `--allow-ik-objectives`, because the script runs with the user's rights. The run folder keeps a copy. Agents write scripts as described in [behaviour scripts](../../agent_workflows_verified/refs/scene.md#collision-joints-and-deformables). For parts of a few mm use contact_gap 0 and more substeps.

### Threads between free parts

`threads` connects two separate bodies with a screw thread, such as a bulb and socket, a cap and bottle, or a nut and bolt.

`{id, part, counterpart, lead?, handedness?, turns?, length?, self_locking?, hold_force?, turn_torque?, seat_torque?, capture_angle?, capture_radial?, capture_axial?, capture_turn?, disengage_turns?, initial_turns?, solref?, radius?}`

- `part` and `counterpart` are `{body, anchor?, axis?, lead?, handedness?}` in the frame of each body. `part` must be a free body, not a robot link. Lead and handedness of both must agree.
- `lead` is in m per turn. Give the length of the thread by `turns` or `length`. `hold_force` and `self_locking` work as for `screw`.
- Before it catches, the part cannot be pushed into the thread: an invisible contact at the mouth stops it. `radius` is the thread radius for this contact (default 2 x `capture_radial`). If `radius` is given without `capture_angle`, the allowed tilt is `atan(lead / (4 * radius))`, the angle at which a thread starts on the wrong turn; without both it is 0.26 rad. The contact is not drawn and does not appear in contact readings or Goals.
- The thread catches when the part is within the capture tolerances and turns in the right direction. It is seated at the end stop, or when `seat_torque` is reached. It lets go after turning back by more than `disengage_turns`. Cross-threading is not modelled.
- Published states: `<id>.engaged`, `<id>.turns`, `<id>.seated`, `<id>.unscrewed`, and `<id>.torque` (N*m) with `seat_torque`. The Goal `object_state` can use them.

## Read-only rigid contact forces

`probes.contact_forces.read_contact_forces(execution, state, *, max_contacts=256, substep=None)` works only inside `execution.read_state()`. The worker command `contact_forces` takes `{"max_contacts": 256}` (1-4096). The agent tool is `ars_contact_forces(max_contacts=256)` for build and privileged agents; policies cannot use it. The call does not step or change anything.

The result `ars.contact-forces.v1` holds the contacts of the solver:

- `contacts[].shapes`: the pair in solver order. Points in m, world frame. The normal points from shape 0 to shape 1. Forces (N) and torques (N*m) act on shape 1; shape 0 gets the opposite.
- `constraint_active=false`: the shapes are close, but no force acts.
- `step/time_s/generation` is the time of reading. `sample.control_step/substep` and `sample.time_s` tell when the forces were computed, one substep before the published pose.
- `contact_count` is the number of contacts, `returned_count` the number returned; `truncated` and `complete` tell whether some are missing.
- `supported=false` with a reason: RK4, checkpoint mode, solvers other than MuJoCo, several worlds.
- At step 0 `sample_valid=false` and there are no contacts. An overflow also makes the sample invalid.

`probes.contact_slip` gives the relative velocity at the same contacts; soft contacts raise `UnsupportedSlip`. Inside a step, use `probes.contact_forces.body_contact_forces(rigid, model)` and `probes.constraint_forces.weld_force(rigid, eq)`.

## MuJoCo adapter and pinned sources

- Checkpoints accept only reviewed versions of Newton's SolverMuJoCo and of the effect classes on top of it, by the hash of the source file (`SOURCE_PINS` in `backends/mujoco/checkpoint.py`, `effects/mujoco/pins.py`). An error shows the file and both hashes. If you change a pinned file, check whether it adds solver state, then update the pin; `tests/unit/test_mujoco_checkpoint_sources.py` finds missing updates.
- `probes.contact_kernels` uses private functions of `mujoco_warp`. Check it when you upgrade MuJoCo.
- On CUDA the Newton contact buffer has the size of the solver's `naconmax`; on CPU it is empty.

## NeDO learned VBD iteration (experimental)

`vbd_backend: "nedo"` replaces the VBD step of cloth and tetrahedral particles by a small neural network from newton-neural. It works with `solver: "vbd"` without rods and with `one_way`.

- It needs Linux, newton-neural, torch and `ARS_NEDO_CHECKPOINT`, the path of the NeDO weights. The weights are for research use only and are not part of ARS.
- `particle_body_dat`: `"all"` (default), `"bodies"` or `"off"` selects which contacts limit a particle step.
- `nedo_iterations` sets the number of iterations; the default is in [solver.json](backends/nedo/solver.json). `solver_iterations` and `one_way.soft_iterations` are ignored.
- It is not deterministic. Checkpoints and rigid bodies integrated by NeDO are refused.

## Wrench feed between backends

Soft bodies and particles return contact loads to rigid bodies only through `coupling/wrench_feed.WrenchFeed`. The table `WRENCH_PAIRINGS` in `base.contracts.physics.coupling` lists the pairs; `wrench_pairings(config)` gives those of a scene.

| Pairing | From, to | Mode | Delay |
|---|---|---|---|
| `particles_mujoco` | PBF or MPM, MuJoCo | same_step | None |
| `particles_uipc` | PBF, libuipc shell | next_step | One control step |
| `uipc_mujoco` | libuipc cloth, MuJoCo | held | None |
| `superdex_mujoco` | SuperDex, MuJoCo | held | One exchange interval |
| `fba_mujoco` | FBA, MuJoCo | held | One substep |
| `one_way_mujoco` | VBD or NeDO cloth (`net_force`), MuJoCo | held | One substep, damped; not repeatable bit by bit |
| `peeling_mujoco` | Peeler, MuJoCo | held | None |

- A row is force (N) and torque (N*m) in world axes about the center of mass. With `origin_mode` the torque is about the world origin.
- `held`: `assign()` sets a load, and each `stage(state, dt)` applies it until the next assign. `same_step`: `add` contact impulses, then `stage` applies them before the rigid solve. `next_step`: impulses of step k act in step k+1.
- `add(body, linear, angular, count)` sums in a fixed order, so repeated runs are equal. `state_arrays()` is all the state it keeps between steps.

A new effect adds a pairing and uses the same feed.

## Net force of cloth on bodies

`cloth_coupling: "net_force"` needs `one_way` (VBD or NeDO); the default is `"one_way"`. ARS computes the total contact force from the momentum of the cloth, divides it among the bodies by their normal load, and applies it in the next substep, scaled by `cloth_coupling_relax` (default 0.05). `Execution.diagnostics()['cloth_coupling']` shows the loads.

Limits: one world; no fixed node sets; no checkpoints. Only the net force acts, not the squeeze between two fingers. A light free body on the cloth is not carried along.

## Liquid particles

The material selects PBF or MPM, see [particles](core/particles/README.md). Volumes and fill levels count active particles.

## Surface stains

Each entry of `contaminated_surfaces` has name, shape label, tools, and optional region, regions, mask and color (linear RGB). A region is a box [min, max] in the frame of the shape, m. A mask is a number 0-1 or a 2D gray image; row 0 is the lowest V. The texture has a spacing of at most 5 mm and at most 512x512 texels.

A shape mask `flat` covers the visible surface facing `side` (+ or -). The default `surface` spreads from the anchor along the surface and stops where the normal has turned by 120 degrees.

A tool has a body, a class and a `source` for its values (measured, inferred, assumed). Default values, with a contact radius of 0.012 m:

| class | min_load (N) | reference_load (N) | rate (1/m) |
|---|---:|---:|---:|
| sponge | 0.2 | 2 | 40 |
| cloth | 0.1 | 1 | 35 |
| brush | 0.5 | 3 | 25 |
| polisher | 0.5 | 5 | 4 |

- **Wiping:** above min_load, the stain under the tool shrinks with sliding distance x rate x min(1, load/reference_load).
- **`liquids`:** `mode: "deposit"` stains by film thickness and time, in the color of the liquid. `mode: "rinse"` washes the stain away where the liquid flows faster than `min_speed`. Not for polished surfaces.
- **Polish:** the mask goes from 1 (matte) to 0 (shiny); gloss = 1 - roughness. Friction follows the average of the whole surface every 10 control steps. The snapshot `surface_state.<name>.polish` gives `polished` and `gloss_at_least` (101 values: share of area with gloss >= k/100).
- **Rendering:** Nyx and newton_warp draw stains; only Nyx draws polish. OVRTX is refused (`STAINS_UNSUPPORTED`). A stain on hidden collision geometry is drawn on the visible shape at the same place.
- One world. Checkpoints store the mask.

## Cloth observation and gripper resolution

`probes.cloth.resolution` checks whether the cloth mesh is fine enough for the fingers of a pack. `probes.cloth.observation` reads the contact rows, loads and penetration of FBA cloth in the last substep.
