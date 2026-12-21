# ars.world.assets.shapes

Parametric generators: solid primitives, shells and slabs of cloth, bags and cushions. They use numpy only; `primitives` also uses trimesh.

| Module | Content | Used for |
|---|---|---|
| [primitives](primitives.py) | Cone, ring, cup and other shapes | `geoms[]` of kind `primitives`, see [generated primitives](../build/README.md#generated-primitives) |
| [shell](shell.py) | Regular grids, vertex normals, slab tetrahedra of cloth | Cloth building, FBA, UIPC, render export |
| [bags](bags.py) | Bag tubes with a sealed bottom, handles, hems | Cloth building, `effects/uipc/bags`, cloth tools |
| [cushion](cushion.py) | Tetrahedral meshes of filled cushions and pillows | Soft body building |

Overview is in [world/assets](../README.md).
