# ars.world.assets.geometry

Mesh basics for every engine. The package imports no engine; only `winding` uses Warp.

| Module | Content | Used for |
|---|---|---|
| [mesh](mesh.py) | Reads triangle or tetrahedron meshes from NPZ and checks their topology | surface/volume of a `MeshSource` |
| [normals](normals.py) | Vertex normals that respect creases | Importer, render scene |
| [winding](winding.py) | Finds the outward winding by ray votes | Check of robot visual meshes, `tools/robots/orient_visual_meshes.py` |
| [tessellate](tessellate.py) | Triangles of Newton primitives in the shape frame | Rendering, geometry checks, wiping |

Overview and interface table are in [world/assets](../README.md).
