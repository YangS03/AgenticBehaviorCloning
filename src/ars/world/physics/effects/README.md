# ars.world.physics.effects

Physics effects, grouped by the engine that can run them.

| Folder | Content | How it joins |
|---|---|---|
| `uipc/` | On libuipc cloth: embroidery, creases, film bags, adhesive films, pressure-sensitive rebonding, peel, liquid in bags, elastic loops, cavity squeeze | [libuipc extension points](../backends/uipc/README.md#interface) |
| `mujoco/` | Suction, plastic springs, cables, spools and damped cables, fluid, surface contact, cut meshes, passive fasteners | [SpecMutator](../backends/mujoco/README.md#interface); `surface_contact` is called when the model is built |
| `fba/` | Compaction of stuffing: after strong compression a dent remains | [FbaExtension](../backends/fba/README.md#interface) |
| `common/` | For any engine: wiping, cutting and peeling, scene rules (thermal, gas, porous bath, threads, layer clutch), [writing](common/writing/README.md), particle constraints, liquid surface layer, liquid forces, roller axes | Effects of `base.contracts.physics.effects`, built by `core/registry.build_effects` in the order of `EFFECTS` |

Import rules:
- `effects/<engine>/` imports only its engine, its own group, `core/` and `coupling/*.py`.
- `effects/common/` imports no engine.
- Engines never import effects.

For a new effect, find the extension point it needs. If there is none, add one to `extension.py` of the engine; do not import the effect in the engine.
