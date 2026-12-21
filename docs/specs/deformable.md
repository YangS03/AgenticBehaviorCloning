# Deformable objects and coupling

<a id="deformable-extension"></a>
This page describes cloth, paper and films with libuipc, and the rules for grasping soft things. For the list of all solvers, their combinations and limits see [physics](../../src/ars/world/physics/README.md). Solvers for ropes, soft bodies and particles are described there too.

<a id="robot-deformable-coupling"></a>
<a id="coupling-improvement"></a>
A robot moves soft objects only through contact and friction. ARS never fixes a point of a cloth to a finger. If a grasp slips, the scene is wrong, the grip is too light, or the solver has a [known gap](../known-gaps.md).

## Cloth with libuipc

`cloth_uipc` is the default way to simulate cloth. It needs CUDA and `solver: "mujoco"`. Rigid bodies and robots stay in MuJoCo; the forces between them and the cloth act in both directions.

| Topic | Rule |
|---|---|
| Shape | A grid (`position` of the corner, `size`, `cells`) or a triangle mesh (`surface`), rotated by `quaternion` |
| Default material | Woven cloth: 0.3 kg/m², membrane stiffness 1100 N/m. Contact half-thickness is 1 mm or 0.15 times the mean edge length, whichever is smaller |
| Contact distance | `d_hat` is 2 mm or 0.25 times the mean edge length, whichever is smaller |
| Friction | `cloth_friction` between cloths, `ground_friction` of the scene for the floor, `friction` for each collider |
| Accuracy | `tolerance: "tight"` (default) gives correct forces. `"fast"` is 2–4 times faster, but its forces can have the wrong sign. Use it for pictures only |
| Combines with | particles (PBF liquids, MPM materials, surface fluids) |
| Does not combine with | `filled_shell`, and Newton cloth, soft bodies, ropes, SuperDex or FBA in the same scene |

**Colliders.** `auto_colliders` is on by default: every rigid body, robot link and static plane that can be copied becomes a collider for the cloth. Use `colliders` to change the friction or the shapes of single bodies. If you leave shapes out, the compiler prints a warning with their names. Non-flat shapes are replaced by their convex hull, so split concave objects into convex pieces.

**Time steps.** libuipc advances once or a few times for each control step and the average force is applied to the rigid bodies during that control step. The defaults, 120 Hz control and 4 substeps, are stable with common grippers.

**Checkpoints and rendering.** Checkpoints, reset, replay and all renderers work. `newton_warp` has no transparency and refuses scenes with transparent films.

### Paper and folding

`preset` selects `paper`, `paper_80gsm`, `paper_90gsm`, `cardstock` or `foil`; `gsm` computes the stiffness from the weight. Folds stay because the bending is plastic (`plastic_bending`, `yield_angle` in rad, `hardening`). `creases` adds scored lines that fold more easily. `triangulation` chooses the mesh pattern, and `back_color` gives the back another colour.

`ars_cloth_state` reports the folds that ARS finds: valley or mountain, end points, straightness, angle, alignment of the edges, number of layers, flatness and outline. The Goals `crease_angle`, `fold_line_error`, `fold_alignment`, `sheet_layers`, `sheet_flatness` and `sheet_outline` use these values. See the [origami example](../../examples/soft-goods/origami/README.md).

### Cloth together with particles

- Every `cloth_uipc` surface stops particles. By default this is one-way: a bag holds water or grains, but does not feel their weight.
- `cloth_uipc.liquid_shell` names one cloth that also feels the liquid, for example a milk pouch. This works for one mesh with fixed topology and PBF liquids, and enables the Goal `liquid_volume`.

## Films and peeling

`cloth_uipc.films`, or the tool `ars_scene_set_films`, puts a thin film on a rigid object or a soft surface. An adhesive holds each vertex and breaks when it is opened far enough, so the peeling force depends on the angle, as with real tape. The object feels the opposite force.

| Preset | Behaviour |
|---|---|
| `foil` | Sealing foil; stays curled; can tear along a `tear_line` |
| `pe_cling` | Soft cling film; `adhesion_zone: "rim"` glues only the rim; `anchor_edge` keeps one edge fixed |
| `pet_protector` | Stiff protective film; springs back flat; can stick again with `readhesion_ratio` above 0 |

`tab` leaves a free pull tab. The robot must pinch it; it cannot be attached to the hand. The Goal `film_state` reads `peeled_fraction`, `film_detached`, `film_torn`, `torn_fraction`, `readhered_area` and `readhered_fraction`.

## MuJoCo-Warp shell bending

Before the first MuJoCo-Warp step of a scene with a thin 2D flex, call `ars.world.physics.backends.mujoco.mjwarp_flex_bending.install()`. It replaces the bending kernel by one that uses relative coordinates. Without it, light strips drift sideways; see [KG-PHY-010](../known-gaps/mjwarp-flex-bending-float32.md). The installed package is not changed.

## Low-friction grasps

Do not trust a grasp with a friction below 0.1. Cloth contacts have a small extra friction from the unevenness of the mesh; see [KG-CLOTH-008](../known-gaps/cloth-uipc-cogging.md). If you want to show that slippery fingers cannot hold a cloth, use a light grip (for example 2.9 N) and state the force.

## Net-force coupling

`cloth_coupling: "net_force"` is for Newton cloth. It returns only the total force of the cloth to each rigid body. Use it for position-controlled arms and grippers that lift or drag cloth, together with `vbd_backend: "vbd"`. Its limits are in [KG-CLOTH-010](../known-gaps/cloth-net-force-limits.md).
