# ars.world.assets

Asset input: explicit resource roots with content hashes, mesh reading and checks, offline import (glTF, OBJ, Blender), object packing with convex decomposition, and search in your own asset library. The package finds no tasks and holds no simulation state.

| Subpackage | Content |
|---|---|
| [geometry](geometry/README.md) | Mesh basics: reading, normals, winding, tessellation |
| [shapes](shapes/README.md) | Parametric generators |
| [collision](collision/README.md) | Collision fitting and colliders for cavities |
| [mjcf](mjcf/README.md) | Tools for MJCF models |
| [build](build/README.md) | Import and packing |
| [library](library/README.md) | Your own asset library |
| [sources.py](sources.py), [limits.py](limits.py) | Resource roots and hashes; limits of the asset contract |

## Scope

- World layer (rank 1). Users: robots, `world.physics.core.builders` (cloth and soft meshes), world.render, app.evaluation.assets (contract checks), app.runtime.session and the agent's build tools.
- Packing, convex decomposition and checks need trimesh, coacd and mujoco and run in the worker interpreter. `sources`, `mesh`, `shell`, `normals` and `tessellate` import no engine.
- Mesh generators for one effect only live beside that effect, for example `world/physics/effects/uipc/film_mesh.py`.

## Usage

| Entry | Effect |
|---|---|
| `ars assets check <root> <entry> [--pack <manifest>] [--no-load] [--initial-joints JSON]` | Checks an object against the asset contract (AC-01 to AC-13) |
| `ars assets pack <spec.json> --name <name> --out <empty folder> [--check]` | Packs one object, see [build mode](build/README.md#build-mode-asset-contract-and-packing) |
| `ars assets drop-check <folder> [--device cpu\|cuda] [--drops N] [--seed N] [--no-timing]` | Drops the object on a flat floor and checks that it comes to rest |
| `ars assets drop-probe <entry> --radius R --point X Y START_Z INNER_Z` | Drops a ball on the mesh |
| `python -m ars.world.assets.build.blender model.py loaf` | Runs a bpy script and writes `loaf/asset.glb`. Pack it with `{"kind":"import","dir":"loaf"}` |
| `python -m ars.world.assets.build.gltf_import <src> --out <dir> --name <name>` | Offline import, see [INTERFACES](INTERFACES.md#gltf-and-mesh-import) |
| `python -m ars.world.assets.library.retrieve <query>` | Searches the asset library |

Robot packs use `ars robots prepare` (see [robots](../robots/README.md)). Edit the source files and explicit overrides, never the caches.

## Environment variables

| Variable | Effect |
|---|---|
| `ARS_BLENDER` | Blender executable; default is `blender` in `ars-env.json` of the environment |
| `ARS_CACHE_ROOT` / `ARS_ASSET_CACHE_ROOT` | Root of the convex decomposition cache (default `<artifact root>/cache`) |
| `ARS_SHARED_ASSET_CACHE_ROOT` | Optional read-only shared caches, joined by the path separator |
| `ARS_FIT_CONCURRENCY` | Number of parallel background fits; default `max(1, min(4, (cores+2)//3))` |
| `ARS_FIT_LOCK_DIR` | Optional folder with fit slots shared by several sessions |
| `ARS_ASSET_LIBRARY` | JSON with the location of the asset library, see [asset library](library/README.md#asset-library) |

## Python interface

| Entry | Result | Refused |
|---|---|---|
| `sources.contained(root, relative)` | Resolved Path; does not read the file | Empty, absolute or outside the root |
| `sources.digest(path)` | SHA256 of a file | Read errors pass through |
| `sources.source_revision(root)` | HEAD of a clean Git checkout | Relative root, no `.git`, any local change |
| `sources.inventory(root, directory)` | Dict of relative path to SHA256 | Missing or empty folder, symlinks |
| `mesh.read_surface(source)` | `(vertices float64[n,3], faces int64[m,3])`, scale applied | Wrong SHA, bad arrays, degenerate or repeated faces, inconsistent winding, non-manifold, not connected, unused vertices |
| `mesh.read_volume(source)` | `(vertices float64[n,3], tets int64[m,4])` | Non-positive, degenerate or repeated tets, unused nodes, non-manifold or not connected |
| `normals.crease_normals(vertices, faces, angle_deg=30, *, weld=True, normals=None)` | `(source, faces, normals)`: vertices split at creases | None |
| `normals.derived_normals(vertices, faces, normals)`, `normals.crease_lean(...)` | Tells whether normals are only a loader's average; a cheap pre-check | None |
| `shell.grid_surface(size, cells)` | Regular triangle grid at z=0; vertex index `y*(nx+1)+x`, front is +Z | Less than one cell |
| `shell.surface_normals(vertices, faces)` | Unit vertex normals weighted by area | None |
| `shell.prism_slab(vertices, faces, thickness, *, normals=None)` | Slab of `[2n,3]` vertices (bottom first) and `[3m,4]` tets around the middle surface | Thickness not positive, non-manifold edges, tets without volume |
| `shell.cloth_surface(cloth)` | Imported surface of a ClothGrid, or the regular grid | As above |
| `winding.face_votes(...)`, `winding.back_share(front, back)`, `winding.orient_outward(vertices, faces, **votes)` | Shoots parallel rays from outside, counts first hits on front and back, and flips faces seen mostly from behind | None |
| `gltf_import.import_asset(src, out_dir, *, name, ...)` | MJCF, OBJ, textures, look file and report, see [INTERFACES](INTERFACES.md#gltf-and-mesh-import) | Compressed extensions, broken files, output folder not empty (`AssetImportError`) |

A `MeshSource` needs root (absolute), path (relative), sha256 and license; `scale=1`, `unit="m"`. The NPZ holds only `vertices.npy` and `faces.npy` or `tets.npy`; file and data are at most 64 MiB each and pickle is refused. A broken topology is not repaired, and self-intersection is not checked.

Tests are in `tests/unit/test_asset_*.py`, `test_gltf_import.py`, `test_render_normals.py`, `test_convex_merge.py`, `test_collision_fidelity.py` and `test_cloth_mesh.py`.

## Asset library retrieval

Find a library object by shape, size and joints, then import it into a build scene.

Search from any working directory:

```sh
"$ARS_PYTHON" -I -m ars.world.assets.library.retrieve "rigid mug" --limit 3
```

The command prints a JSON list, best match first. Each item has `asset_id`, `name`, `dimensions_m`, `joints`, `license`, `attribution`, `six_view_sheet` and `outputs` (paths to `glb` and `mjcf`). An empty list means nothing fits. The default limit is 10.

`--filters` takes a JSON object. Use `source`, `category`, `tags` (list), `format` (`glb` or `mjcf`), `joints` (list of types such as `hinge` or `slide`), `articulated` and `gated` (booleans), `license` (`open`, `attribution` or `gated`), or `renderers` (list of names). Use `dimensions_m` for sizes, e.g. `{"height":0.1}`. Each dimension matches within 20% unless you set `tolerance_m` in metres. Example: `--filters '{"source":"simready","license":"open"}'`. Query text also understands `rigid`, `hinged` and `12 cm tall`.

Each hit has `six_view_sheet`, a path to a PNG with front, back, left, right, top and three-quarter views, or null. Open the sheets of the top three hits in your image viewer before importing and drop shape mismatches. If a sheet is null, judge by `dimensions_m` and `name`.

The `asset_library` setting names the library: a local copy, or a remote host from which the search copies the index and the six-view sheets of the hits. `--index PATH` searches another copy. If the command prints an `error` (host unreachable), search online instead.

Check the chosen hit with `ars_asset_check` and `spec={"kind":"library","id":<asset_id>}`; its `stats.bbox_m` gives the lowest point for placement. Then call `ars_scene_add_object` with the same spec. The server copies the record into `.agent/library/<name>/`, imports the GLB or the record's MJCF pack (articulated records and others the library keeps as a pack), and writes `asset_source` with the library id and path, sha256, `format`, licence and attribution. `scale` applies to GLB imports only; MJCF packs keep their authored size. `format` `mjcf` asks for the pack; `glb` is refused for a record that imports only as its pack. Success returns a `RELOADED` receipt with `library`. If nothing fits, search online and stage the download with `ars_asset_stage`.
