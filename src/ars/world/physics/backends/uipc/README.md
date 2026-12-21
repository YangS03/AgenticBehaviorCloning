# ars.world.physics.backends.uipc

Cloth engine based on libuipc. `ClothUipc` (effect and scene field `cloth_uipc`) owns the libuipc world, the cloth shells, the proxies of rigid bodies and the hoops. Effects that only run with libuipc (embroidery, creases, film bags, adhesive films, peel, liquid in bags) are in [effects/uipc/](../../effects/uipc/__init__.py) and join through the extension points below. This package imports no effect.

## Usage

Use `solver: "mujoco"` with `cloth_uipc: {...}` ([fields](../../../../base/contracts/scene/cloth_uipc.py)). It needs CUDA and the `uipc` package. Read an extension with `ClothUipc.extension(name)`, for example `extension('films').metrics(name)`, `extension('embroidery').state()` or `extension('crease').sheet_state(name)`.

With `auto_colliders` off, only the listed colliders take part. A cuttable object in the list includes its pieces after a cut.

| File | Role |
|---|---|
| `cloth.py` | `ClothUipc`: libuipc steps per control step, proxies and reaction forces, hoops, rebuild, reset |
| `extension.py` | Extension points `POINTS`, base class `UipcExtension`, dispatcher `Extensions` |
| `fabric.py` | Mesh state of each cloth (`Fabric`), including holes |
| `proxies.py` | Rigid collision shapes as libuipc bodies |
| `checkpoint.py` | Checkpoint `cloth_uipc`: a libuipc dump, or the rebuild state if the topology changes |
| `readout.py` | Render topology, snapshots, contacts and forces on rigid bodies |
| `shell_load.py` | External forces on cloth |

## Interface

An extension is a class with a `name`, optional `applies(effect)`, optional `tolerances` (named solver presets), and the points it implements. `core/registry.py` passes the classes in a fixed order: Crease, Bags, ElasticLoops, Liquid, Rind, Films, UipcEmbroidery. Each point calls them in that order, and the order affects the result. Results are combined with `first` (first value that is not None), `fold` (each one transforms the value), `concat` (lists) or `merge` (dicts). To add a point, add a line to `POINTS` and one call.

| Group | Extension points |
|---|---|
| Geometry and rest state | `cloth_mesh(cloth)` first; `contact_gap_fixed()` first; `contact_gap(d_hat)`, `contact_gap_cap(d_hat)` fold; `rest_layout(cloth)` first; `extra_cloths()` concat; `fabric_rest(cloth, fabric)` first; `fabrics_ready()` |
| Building the world | `build_begin(scene_config)`; `shell_material(i, cloth, mesh, fabric)`; `shell_constraints(i, cloth, mesh, fabric)`; `shell_object(i, cloth, scene, slot, cloth_element)`; `build_scene(scene, tabular, cloth_element, rigid, colliders, ground)`; `build_bodies(scene, tabular, cloth_element, colliders, ground)`; `world_ready(world)`; `bind_slots(scene)`; `driven_bodies()` concat |
| Forces and steps | `shell_load(i, cloth, fabric)` concat; `shell_force(i)` first; `shell_animator(i, cloth, scene, item)`; `begin_control()`; `before_step(body_q, body_qd, t, wrench)` adds reaction forces to `wrench`; `after_advance()`; `after_retrieve(j)`; `control_done()` |
| Changing topology | attribute `changes_topology`; `read_state()`; `topology_change(load)` concat; `save_state()` concat; `load_state(arrays, meta)`; `checkpoint_identity()` merge |
| Shells for other engines | `collider_meshes(meshes)` fold |
| Own state, reset, render, readout | `extra_surfaces()`; `checkpoint_arrays()`; `before_reset()`; `after_recover(states)`; `after_reset(states)`; `display_vertices(positions)`; `render_blocks()`; `render_layout(layout)`; `render(dict)`; `snapshot_replace()` first; `snapshot(dict)`; `states()`; `outside_contacts()` first; `contact_radii()` concat |

## Runs are not repeatable

libuipc on CUDA does not give the same result in every run. The first differences are tiny, but contact and stick-slip can turn them into millimeters or centimeters. After 100 steps, repeated runs of a towel scene differed by 1-3 cm. Restoring a checkpoint is exact, but the steps after it may differ. So do not compare a direct run and a restored run value by value over many steps.
