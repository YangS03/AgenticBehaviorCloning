# FBA interface

## Configuration and materials

The fields are declared in `ars.base.contracts.scene.fba.FBAConfig` and `FBACouplingConfig` (`direction` is required: one_way or two_way; `soft_iterations=10`). Unknown fields are refused. The native FBA solver uses `solver_iterations`; with MuJoCo that field belongs to MuJoCo, and FBA uses `fba_coupling.soft_iterations`.

**Allowed combinations**
- A scene needs cloth or a soft body.
- `solver="fba"` accepts no fba_coupling and no model_robots. With free rigid bodies it needs friction and the full Schur solver.
- Coupling needs `solver="mujoco"`, a rigid entity, the full Schur solver and no `lambda_cap`; `two_way` also needs `substeps>=4`. With fewer substeps the delayed feedback is unstable.
- `host`, `one_way`, VBD self_contact, native rods and v1 robots are refused.

`shape_particle_radius` maps entity names (ground, static, body, model robot) to a radius in m, at most the smallest particle radius. Self contact groups use the names of flexible entities; others are in a default group.

| Input | Meaning in FBA |
|---|---|
| `tri_ke`, `tri_ka`, Young and Poisson of tetrahedra | Element materials. ARAP uses only the stretch weight; corotational and neohookean use Lame parameters |
| `edge_ke`, rest angle | Isometric bending energy with rest curvature. The same number is not the same stiffness as in VBD |
| `tri_kd`, `edge_kd`, tetrahedra `stiffness_damping`, slab `core_damping` | Not used; must be 0 |
| `fba.rayleigh_alpha`, `rayleigh_beta` | Damping by mass (1/s) and by stiffness (s) |
| Friction of shapes | sqrt(`soft_contact.friction` x `shape_material_mu`), as in Newton VBD |
| `fba.contact_stiffness` (default None) | Normal stiffness k of particle-shape contact, N/m. None is hard contact. Needs friction and the full Schur solver |
| `fba.self_contact_friction` (default 0.5) | Friction of cloth against itself |
| `contact_capacity` (default 16384), `memory_budget_bytes` (default 256 MiB) | Limits checked before allocation; not a limit of the whole process |
| `fba.contact_partition_radius` (default 0.01 m) | Contacts near a robot contact within this distance are solved exactly, others with a cheaper correction |

**Grasping cloth.** Only real contact holds the cloth.
- Set `contact_stiffness`, for example to 1000.
- Use a mesh size of at most 5 mm, so that at least 9 particles lie under each finger pad.
- Close the gripper until each contact is pressed in by about 0.3-1 mm. Do not crush the cloth: the particles then stick in the pads and move with one finger.
- Close perpendicular to the cloth, and keep its edge below the top of the pads.
- `friction_anchors` act on static shapes and self contact only, not on fingers.

## Schedule and reaction

Each substep of `FBACoupler.step`:
1. Clear forces and apply external ones.
2. Apply the reaction of the last substep through the WrenchFeed (`world/physics/coupling/wrench_feed.py`, pairing `fba_mujoco`). With one_way it is zero.
3. Detect contacts. More than `soft_contact_max` raises RuntimeError.
4. Step MuJoCo once.
5. Solve FBA against the new rigid poses (`SolverFBA.set_external_boundary(state_out.body_q)`).
6. Read the final contact rows for the next substep.

MuJoCo alone writes rigid bodies, FBA alone writes particles. Nothing is filtered, limited or attached.

- `SolverFBA.prepare(dt)` builds factors and buffers without stepping.
- `set_external_boundary(body_target)` sets the target pose of the rigid bodies for the substep. Contact normals stay those of the start of the substep.
- `contact_reactions(*, dt, sample_time)` returns `ContactReactions`: shape and body indices, world contact points, force on the shape (N), torque about the world origin (N*m), sample time and validity. `body_impulses(body_count)` sums N*s and N*m*s per body. After start, reset or restore the result is invalid until the next step; it is not reported as zero.
- Measurements per substep use `ars.coupling-measurement.v4`; the delay is one substep.
- **Overlapping shapes** of one body (`contact/compound`): surfaces buried inside a sibling shape are replaced by the outer surface of their union. Robot models are not changed. This is an approximation with a limited number of search directions.
- FBA captures its own inner CUDA graphs. A graph of the whole control step is refused. The MuJoCo substep is captured on CUDA with update_data_interval=1, built-in collision and no sleeping.

## Dynamic boundaries and restore

ParticleConstraints owns the node sets, targets and progress. `FBABoundaries` advances the targets before the solve and writes exact positions and velocities after it. A released node keeps its velocity.

`FBAHistory` is the FBA part of a checkpoint. It stores contact anchors, warm start data and the coupling state as `fba.meta` and `fba.history.<ref>`; everything else is rebuilt. After a restore, derived queries are invalid until the next successful control step. Unknown fields or foreign constraint rows are refused, and a failed restore is rolled back.
