# ars.world.physics.core.particles

Liquids, grains and doughs made of particles. Use `solver: "mujoco"` with `particles: [...]`. The material name selects the solver:

| Material | Solver | Example |
|---|---|---|
| `water`, `milk` | PBF liquid | [liquid-pour](../../../../../../examples/fluids-granular/liquid-pour/README.md) |
| `sand`, `rice`, `beans`, `sugar`, `cereal` | MPM grains, friction fitted to the angle of repose; variants with `_repose` | [granular-pour](../../../../../../examples/fluids-granular/granular-pour/README.md), [free-heap](../../../../../../examples/fluids-granular/free-heap/README.md) |
| `shampoo`, `honey` | MPM viscous liquid | |
| `butter`, `chocolate` | MPM, gets soft with temperature; use with `thermal` | |
| `dough` (experimental) | MPM viscoplastic soft body that keeps dents | [dough-press](../../../../../../examples/fluids-granular/dough-press/README.md) |
| `filled_shell` | Closed libuipc shell filled with MPM grains | [beanbag](../../../../../../examples/fluids-granular/beanbag/README.md) |

Several PBF and MPM materials can be in one scene.

## Combinations and limits

- One world with MuJoCo only. Not with `cloths`, `softs`, `rods`, Host, FBA or OneWay.
- `cloth_uipc` is allowed, except with `filled_shell`. Particles collide with the moving cloth, but the cloth does not feel them. For both directions with a PBF liquid, name the shell in `cloth_uipc.liquid_shell`.
- `particle_options.coupling`: `one_way` (default) means that bodies push particles only. With `two_way` the contact forces also act on the bodies within the same rigid step.
- Each PBF particle counts contacts with at most two bodies per substep.
- Containers can be any mesh, with several openings and handles. Substeps are chosen from the wall thickness, so thin walls cost more time.

## Readings

| Where | Content |
|---|---|
| `particle_regions` in snapshots (`liquids` in `ars_state`) | Share and volume (mL) per container, `in_flight`, `spilled`, fill level (P90), `heap_angle_deg` |
| `particle_loads` | Force on each body, N, world frame; Goal `particle_load` |
| `particle_regions[<name>].lifecycle` | Volumes: `emitted_ml`, `active_ml`, `absorbed_stain_ml`, `absorbed_by`, `absorbed_sinks_ml`, `evaporated_ml`, `drained_ml` |
| `vessel.py`: `OpeningExitTracker` | Share of particles per opening, leaks through walls, liquid running down the outside |

The Goal `liquid_volume` uses these volumes. Agents write `particles` with `ars_scene_set_liquids`.

**Fast containers.** Newton's MPM can push grains through a wall that moves more than its thickness in one substep. `backends/mpm/sweep.py` traces the path of each grain and stops it at the first surface. Deforming meshes and cloth do not get this check.

**Checkpoints** need `checkpoints='boundaries'`. Water continues bit by bit after a restore; a beanbag on CUDA may differ.

## Emitters

`fill.emitter` releases particles from a nozzle at a given flow; it cannot be combined with a container or region fill. `@emitted` counts all released particles, also those absorbed later. See the [emitter example](../../../../../../examples/fluids-granular/emitters/README.md).

## Surface layer in a cup (`surface_fluids`)

`particle_options.surface_fluids` replaces the liquid in an upright cup by a 2D layer on its surface, for example for latte art.
- Particles that fall into the layer become part of it; the volume is kept. An empty cup (`initial_ml=0`) is allowed.
- `base_materials` sink and color the liquid, `surface_materials` float. `v_crit_mps` and `v_width_mps` set the pouring speed that separates sinking from floating.
- For a tilted or moving round cup, name a parked liquid in `spill_pool`; liquid over the rim becomes particles again. See [tilted-film](../../../../../../examples/fluids-granular/tilted-film/README.md).
- Readings for the Goal `surface_pattern`: `volume_ml`, `base_absorbed_ml`, `surface_absorbed_ml`, `fill_fraction`, `coverage`, `symmetry`, `heart_iou`, `tulip_iou`, `lobe_count`, `centroid_offset_m`, `edge_width_mm`.
- Only Nyx draws this layer.

## Where particles go

Particles can be soaked up by stained surfaces (`contaminated_surfaces[*].liquids`), evaporate after `ParticleEntity.max_age_s`, or leave through `particle_options.sinks` (a region, a body shape, cloth or a soft body, with optional `capacity_ml`). Inactive particles are parked at z = -50 m and are neither drawn nor counted. Volumes are kept exactly in integers. The Goal `liquid_volume` accepts `@active`, `@emitted`, `@absorbed`, `@absorbed_stain`, `@absorbed:<body>`, `@drained` and `@evaporated`.

Tests: `tests/unit/test_particles.py`, `tests/unit/test_surface_fluid.py`, `tests/integration/test_particles_*.py`, `tests/integration/test_soft_plasticity.py`.
