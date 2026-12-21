# ars.base.contracts.scene

The contract of the scene file (scene.json): fields, defaults, checks of combinations, fingerprint and file references. The package does not compile scenes (`world.scene.compiler` does) and imports no engine.

## Usage

[config.py](config.py) is the entry. `load_config(path, profile=..., overrides=...)` merges defaults, profile, scene and command-line overrides, in this order. `SceneConfig.from_dict` checks fields and combinations; `to_dict` and `sha256` define the serialized form and the fingerprint. Units are meters, seconds and kilograms, Z up, xyzw quaternions. Optional extensions that a scene does not declare are not serialized.

## Modules

| Module | Content |
|---|---|
| [geometry.py](geometry.py) | `Box`, `MeshSource`, `StaticShape`; bodies and statics |
| [robots.py](robots.py) | Simple jointed robots, `ModelRobotInstance`/`ModelAttachment`, `ik_config`, `EffectorBinding`; model_robots and objects. Which `controller_mode` to write: [recommended controller settings](../../../../../content/robots/README.md#recommended-controller-settings) |
| [deformables.py](deformables.py) | Cloth, soft bodies, rods, particle sets, `SoftContact`, `SelfContactConfig` |
| [cushions.py](cushions.py) | Filling presets of cushions. `plasticity.cycle_rate` is the decay rate of compaction per unit of recovered relative volume; it is not negative and zero turns fluffing off. The general `SoftPlasticity` is off by default |
| [cloth_uipc.py](cloth_uipc.py) | libuipc cloth (`SceneConfig.cloth_uipc`): IPC shells and the rigid bodies they touch; contact only, no attachment |
| [elastic_loop.py](elastic_loop.py) | Closed rubber bands, mounting fixtures and axial force; [scene parameters](../../../../../examples/soft-goods/elastic-loop/README.md) |
| [stitches.py](stitches.py) | Stitch evidence: `STITCH_METRICS`, the snapshot key `embroidery` and `stitch_value` for the `stitch` goal |
| [fluid.py](fluid.py) | Fluid (`SceneConfig.fluid`): bodies with the ellipsoid drag model and still liquid boxes (buoyancy); the medium is in `solver_options` |
| [particles.py](particles.py) | Granular material, liquids and beanbags, fills and `particle_options` |
| [paper.py](paper.py) | Paper-like libuipc shells: plastic bending (`PlasticBending`), scored creases (`ScoredCrease`) and presets for paper, card and foil |
| [solver.py](solver.py) | `SolverOptions`, `PhysicsStep`, `HostConfig`, `OneWayConfig`, MuJoCo defaults and capacity; checks of solver combinations |
| [fba.py](fba.py) | FBA solver and coupling settings |
| [surfaces.py](surfaces.py) | Stained surfaces that can be wiped, cleaning tools (`CLEANING_PARAMETERS`, for rigid bodies, soft bodies and `cloth_uipc`), liquid deposit and rinse rules (`liquids`, `LIQUID_DEFAULTS`), polished surfaces (`polish`) |
| [surface_materials.py](surface_materials.py) | Surface materials (`SceneConfig.surface_materials`): one entry gives the look (roughness, metalness, normal map) and the contact friction. `friction` overrides it; `regions` cuts a shape along a local axis into slices of different material, such as a handle with a rubber sleeve |
| [stains.py](stains.py) | Mask shapes of stains (disc, ellipse, rect, ring, streak, polygon, blob, scatter), projection and anchors |
| [cutting.py](cutting.py) | Cuttable rigid bodies and blades in the frame of the knife |
| [behavior.py](behavior.py) | Object behavior sidecar: named states, switchable equality constraints, joint drives, behavior scripts, mechanisms (detent, ratchet, lock) |
| [layer_clutch.py](layer_clutch.py) | 3x3 layer clutch (puzzle cubes) |
| [cables.py](cables.py) | MuJoCo one-dimensional flex cables and the tools that cut them |
| [bags.py](bags.py), [rebond.py](rebond.py) | Panels and materials of libuipc film bags; patches of pressure-sensitive adhesive that bond again |
| [peeling.py](peeling.py), [writing.py](writing.py) | Paring and skin peeling; writing, wet surfaces and key displays |
| [thermal.py](thermal.py), [gas.py](gas.py), [porous.py](porous.py), [passive.py](passive.py) | Lumped temperature; tracer gas sources; water bath of porous soft bodies; MuJoCo passive elements |
| [start_state.py](start_state.py) | Random start states of a task (`task.start_state`), drawn from the episode seed |
| [goal.py](goal.py) | Goal of a task: data form, parsing and checks of scene references |
| [threads.py](threads.py) | Thread engagement of free parts (`ThreadEnd`, `ThreadedEngagement`, `SCREW_HOLD_FORCE`, `HOLD_SOLIMP`), used by `threads` in the behavior sidecar |
| [rules.py](rules.py) | Axis constraints and one-time release rules: `constraints` declares joint, parent, anchor and axis; `rules` triggers a release at an accumulated angle |
| [initial_state.py](initial_state.py) | `initial_keyframe`: applies named initial joint positions to the MJCF home keyframe and aligns the position actuators |
| [reload.py](reload.py) | `validate_carry`: state that a worker hands to the next scene revision (`ars.scene-carry.v1`) |
| [repo.py](repo.py) | Files a scene refers to, and the rules that make a scene revision reproducible |

Common field checks (`object_fields`, `number`, `vector`, `identifier`, `json_params`, `read_json`) are in [validate.py](../validate.py).

`target_devices` lists the devices that check ARS-03 uses, for example `["cuda:0"]`. Without it, the check uses the device of the worker that loaded the scene, then the device list of the rubric.

The `role` of a scene primitive is `collision` or `visual+collision`. By default, a kinematic box with heating power or a fixed temperature takes part in physics and heat transfer but is not drawn; other boxes and static primitives are drawn.

## Scene repository and references (repo.py)

- `scene_references` lists the files a scene refers to. `reference_errors` checks that the scene can be rebuilt from the repository revision, including behavior scripts.
- `package_errors` checks the paths of the stored files when a scene is sealed. `package_refusal` runs the same check for every scene edit.
- `git_executable` selects the Git program (`ARS_GIT` overrides it).
- `${ARS_CATALOGUE_ROOT}/...` may only point into the catalogue root or a submodule listed in its .gitmodules.

## Fluid physics fields

Rigid-body medium drag and liquid buoyancy (`solver: "mujoco"`; bodies/objects only, no legacy robots, deformables, cables, particles, or couplers). Units: kg, m, s, Z up.

- `solver_options` (`density`, `viscosity`, `wind`): default `None` (off). Typical air values: `{"density": 1.204, "viscosity": 1.8e-5, "wind": [0, 0, 0]}` (kg/m^3, Pa s, world m/s); applies MuJoCo inertia-box drag and lift to every body, no buoyancy.
- `fluid` (omit unless declaring `ellipsoids` or `liquids`):
  - `ellipsoids`: `[{entity, coefficients?}]` — sets MuJoCo `fluidshape="ellipsoid"` on a body or object; `coefficients` defaults to `[0.5, 0.25, 1.5, 1.0, 1.0]` (blunt/slender/angular drag >= 0, Kutta/Magnus lift).
  - `liquids`: `[{name, density, region: [[x0,y0,z0],[x1,y1,z1]]}]` (`density > 0`, `low < high`) — still box with flat surface `z1`; adds Archimedes buoyancy and quadratic drag on bodies/objects (not robot links) via 4^3 inertia-box cells.

## Cloth VBD, OneWay and NeDO fields

Newton VBD cloth/soft fields (default `solver`: `"xpbd"`):

- `solver: "vbd"`: standalone `cloths`/`softs`/`rods`/`statics` (no robots); free `bodies` only with `cloths`/`softs`, no `rods`/`statics`/`self_contact`, and `vbd_backend: "vbd"`.
- `solver: "mujoco"` + `one_way: {}`: rigid `bodies`/`model_robots`/`objects` drive VBD `cloths`/`softs` (mixed needs `vbd_backend: "vbd"`; no legacy `robots`/`rods`). Defaults: `full_surface: true`, `soft_contact_margin: 0.01`, `soft_iterations: 8`.
- `self_contact: {}` (default `None`): VBD cloths only (`vbd` or `one_way`, no `softs`/`rods`).
- `cloth_coupling`: `"one_way"` (default) or `"net_force"` (`one_way`, single world, no `fixed_sets`); lagged net contact force with `cloth_coupling_relax` (default `0.05`, `(0, 1]`).
- `vbd_backend`: `"vbd"` (default) or `"nedo"` (experimental; `vbd` without `rods` or `one_way`; weights in `ARS_NEDO_CHECKPOINT`). NeDO-only: `particle_body_dat` (`"all"` default, `"bodies"`, `"off"`), `nedo_iterations` (`None` -> `60`).

## Embroidery

Needle-and-thread work on libuipc cloth (`solver: "mujoco"`, `cloth_uipc`, CUDA only). Units m, N, kg.

- Fabric: a `cloths[]` entry that is a grid (`size`, `cells`) or a disk (`radius`, `edge`). `fabric`: `cotton`, `linen` or `felt` (fills stretch/shear/bending/areal density/thickness; `FABRICS` lists the typical `pierce_force` 0.25 / 0.35 / 0.5 N). `hoop`: a body (or static, or `world`) that clamps the open rim; the rim follows it and the clamp load (`clamp_stiffness` N/m per rim vertex) goes back to it. `pretension` (< 0.2) is the strain the hoop holds. `pierce_force` makes the cloth punctureable; a puncture parts the fibres along local X into a slit that stays. It is `slit_gap` wide (default 1.08 c, where c is the widest thread or needle plus the contact distance, cloth thickness + `d_hat`, on both sides) and max(2.65 c, 1.9 `slit_gap`) long, shorter close to another slit or an open edge. Slits never join; full-size slits need holes farther apart than one slit length. Within `reuse_radius` (1.5 mm) of a hole the needle goes through that hole. `pattern`: the drawn line, >= 2 points in the cloth's local XY [m] from `position`, `pattern_tolerance` (1 mm), `pattern_color`. Local +Z is the front.
- `needles[]`: `name`, `position` (eye), `quaternion` (local +Z points eye to tip), `length` (0.04), `diameter` (0.64 mm), `density`, `friction` (with the cloth). A needle is a libuipc rigid body: hands hold it only by contact, so list the finger bodies in `colliders`.
- `threads[]`: `name`, `needle` (one thread per needle, tied to its eye), `length` (0.15), `diameter` (0.76 mm), `segments` (default length / 2 mm), `young`, `bending`, `density`, `friction` (thread-cloth 0.14), `self_friction` (0.3), `knot` (end-knot diameter, default 3 mm, 0 for none, > 2 x diameter), `direction` (from the eye, default back along the needle), `color`.
- Puncture: after each control step, a needle tip within reach of a punctureable cloth whose holders (collider shapes within 1.5 mm of the shaft) push it along its axis with at least `pierce_force` opens a hole. The libuipc world is then rebuilt, which takes about 0.1-0.4 s per new hole; crossings through an existing hole cost nothing extra. `tolerance` defaults to `stitch` in these scenes.
- Evidence: the state snapshot key `embroidery` holds needle poses and tips, holes per cloth, and per thread the stitch metrics (`stitches.STITCH_METRICS`, backend-neutral), `stitches` (face, start/end hole, design points, length, taut) and `events` (each puncture: needle, cloth, hole, side `down` front-to-back / `up`, design point, new, force, step, time). A front stitch comes `up` and next goes `down`. Stitches are read from where the thread runs through the slits at that moment: a thread that slipped out of a hole ends its stitch. `punctures`, `off_line` and `events` keep the history of the needle.
- Goal leaf `stitch`: `{"kind": "stitch", "subject": "<thread>/<metric>", "lower": a, "upper": b}`, e.g. `floss/count` in [3, 3], `floss/length_min` >= 0.003, `floss/off_line` = 0, `floss/taut_min` >= 0.9, `floss/shared_holes` >= 2 (back stitch) or = 0 (running stitch).
- Checkpoints and reset: the one `cloth_uipc` provider saves the effect's rebuild state (refined, slit mesh and holes; proxy and needle/knot transforms; threads; puncture events and crossing state) instead of a libuipc dump, which only recovers into the world it was dumped from, and restore rebuilds the world.

Tests: [test_contracts](../../../../../tests/unit/test_contracts.py), [test_scene_rules](../../../../../tests/unit/test_scene_rules.py), [test_cloth_uipc_config](../../../../../tests/unit/test_cloth_uipc_config.py), [test_embroidery](../../../../../tests/unit/test_embroidery.py), [test_fluid_config](../../../../../tests/unit/test_fluid_config.py)
