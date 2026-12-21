# ars.world.physics.core.builders

Writes ground, static obstacles, free boxes, cloth, soft bodies, rods and cables into a Newton ModelBuilder. It also provides topology, materials and named node sets. It holds no run state.

- It imports only contracts and assets. [world.scene.compiler](../../../scene/compiler.py) calls it. Robots and MJCF objects are built in `world.robots`.
- Newton, Warp and numpy are imported inside the functions.
- The build order fixes all indices and is part of the model identity. The functions only append. If one fails, throw the builder away.

Try it with `ars run tests/fixtures/cloth.json --steps 100 --device cpu --output-root <output> --cache-root <cache>`. Complete scenes are in the [deformable examples](../../../../../../examples/soft-goods/deformables/README.md).

## Interface

| Function | Result |
|---|---|
| `rigid.build_ground(builder, config)` | `{'ground': (0,)}`, or `{}` if `implicit_ground=false`; must be the first shape |
| `rigid.filter_tangent_planes(builder)` | Drops contact pairs between a plane and a shape that can only slide along it or turn about its normal |
| `rigid.build_statics(builder, statics, gap)` | `{name: shape indices}`: box, sphere, cylinder fixed to the world |
| `rigid.build_bodies(builder, bodies, gap, thermal=None)` | `{name: shape indices}`: one free body with one box each |
| `cloth.build_cloths(builder, cloths)` | `(name, particle_start, particle_end)` per cloth: grid, mesh or thick slab |
| `soft.build_softs(builder, softs)` | The same for soft bodies. A grid is placed by the center of its bottom, a volume by its own origin |
| `rope.build_rods(builder, rods)` | `(name, body_start, body_end)`: chain of capsules with fixed ends |
| `rope.build_host_rods(builder, rods)` | Particle ranges of center lines for the Host |
| `cable.build_cables(builder, cables, cuts=None)` | Particle ranges; each cable is a 1D MuJoCo flex |
| `particles.build_particles(builder, config, cable_cuts=None)` | Ranges of cloth, soft bodies, particles and cables, in this order |
| `particles.apply_particle_materials(model, config, spans)` | Sets the rest angle of cloth with `zero_rest_angle=True` to 0 |
| `particles.resolve_particle_sets(model, entities, spans)` | List of `{entity, name, indices, fixed}` with global node indices |
| `cloth.cloth_topology(model, cloths, spans)`, `soft.soft_topology(model, softs, spans)`, `particles.deformable_topology(model, config, spans, particle_sets, *, backend=None)` | Static topology for display and records |
| `surface_materials.apply_surface_materials(builder, config, shape_entities)` | `{shape index: material}`; sets sliding friction and splits shapes with `regions` into slices |

Mesh helpers such as `prism_slab` are in [assets/shapes](../../../assets/shapes/README.md).

## Fields and units

The fields are declared in [contracts/scene](../../../../base/contracts/scene/README.md). Units: m, kg/m^3, kg/m^2 for cloth, Pa. Z is up, quaternions are xyzw.

- **ClothGrid:** either `surface` or `size` and `cells`. `zero_rest_angle` defaults to True without a surface and False with one.
- **SoftGrid:** either `volume` or `size` and `cells`; poisson in (-1, 0.5). mu = E/[2(1+nu)], lambda = E nu/[(1+nu)(1-2nu)].
- **Rod:** at least 2 segments. With `nodes` (at least 3 points) start, direction, length and segments follow from them. Anchors at start and end fix position, direction and twist.
- **MeshSource:** `scale` changes vertices, not slab thickness. In a slab, bottom nodes come first, then top nodes.
- **Node sets** are chosen once in the rest pose of the entity, by indices or by a range along an axis. Empty sets, wrong indices and overlapping fixed sets raise ValueError.

Mass is not rescaled between grid, mesh and slab. A soft grid follows Newton's `add_soft_grid`, so a coarse grid is heavier than its volume times density (see [INTERFACES](../../INTERFACES.md#native-contact-and-one-way-coupling)).
