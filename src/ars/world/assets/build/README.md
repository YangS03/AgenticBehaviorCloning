# ars.world.assets.build

Imports one object (glTF, mesh, Blender) and packs it for a scene. Packing and checks need trimesh, coacd and mujoco and run in the worker interpreter.

| Module | Content | How to use it |
|---|---|---|
| [pack](pack.py) | Packs one object (primitives, mesh folder, MJCF, import) | `ars assets pack`, see [below](#build-mode-asset-contract-and-packing) |
| [gltf_import](gltf_import.py) | glTF/GLB/OBJ/PLY/STL/OFF to MJCF, OBJ, textures and look v2 | `python -m ars.world.assets.build.gltf_import`; contract in [INTERFACES](../INTERFACES.md#gltf-and-mesh-import) |
| [blender](blender.py) | Runs a bpy script in a separate Blender 4.5 LTS and exports GLB | `python -m ars.world.assets.build.blender <script.py> <new folder>` |

Overview, environment variables and interface table are in [world/assets](../README.md).

## Build mode: asset contract and packing

`ars.app.evaluation.assets.contract.check(root, entry, *, pack=None, load=True)` ([source](../../../app/evaluation/assets/contract.py), limits in [limits.py](../limits.py)) returns `ars.asset-check.v1` with `ok`, `errors`, `warnings` (`{code, message}`) and `stats`. CLI: `ars assets check <root> <entry> [--pack <manifest>] [--no-load]`. `root` has the layout of a scene root.

| Code | Rule |
|---|---|
| AC-01 | The model folder is inside the root and holds only regular files with suffix `.xml .obj .stl .mtl .png .jpg .jpeg .json`; at most 256 files and 256 MiB; entry = `<model folder>/<file>.xml` |
| AC-02 | Files used by the MJCF are relative, without `..`, inside the model folder, and exist; no `<include>` |
| AC-03 | Meshes are OBJ or STL. Convert other formats with the glTF importer |
| AC-04 | Bodies, joints and geoms have unique names `[A-Za-z][A-Za-z0-9_]*` |
| AC-05 | Joints are hinge, slide or free; hinge and slide have a range (warning without axis or without `angle="radian"`) |
| AC-06 | If the MJCF has any visual-only geom (contype 0 and conaffinity 0), Newton hides all its colliders. So every body with colliders needs a visual twin, or there is no visual-only geom at all |
| AC-07 | Visual geoms have rgba or MTL `Kd` (else a warning). An OBJ with a texture (`map_Kd`) must not have rgba, which would hide the texture |
| AC-08 | At most 64 collision geoms (COL-05); a warning without colliders |
| AC-09 | MuJoCo can compile it; movable bodies have a mass > 0 |
| AC-10 | Warning if the largest size is outside 0.01-5 m (units should be meters) |
| AC-11 | A passive object has no actuator, tendon or equality |
| AC-12 | With `load=True` (default): `RobotManager.prepare(passive=True)` in a clean temporary copy, then `ars.world.robots.adapters.newton.add_model`; every import warning is an error |
| AC-13 | The pack manifest is readable, names the same entry, and its semantics hold only `home` |

`pack.build(out, name, spec)` returns `ars.asset-pack-report.v1`. CLI: `ars assets pack <spec.json> --name <name> --out <empty folder> [--check]`. It writes in the layout of a scene root:
- `<name>/<name>.xml` (body `<name>`, optional `<freejoint name="<name>_free"/>`) and `meshes/`
- `packs/<name>/{manifest,semantics}.json`
- `evidence/<name>.json` (parameters marked `assumed`) and `evidence/look/<name>.json` from the importer
- the report `<name>.pack-report.json`, which is not part of the scene

| `spec.kind` | Input | Result |
|---|---|---|
| `primitives` | `geoms[]`: box, sphere, cylinder, capsule, ellipsoid (MuJoCo half sizes) or [generated primitives](#generated-primitives); `pos`, `quat` (xyzw), `rgba`, `density`, `friction`, `name`; plus `free`, `density` | Geoms that collide and are visible. With a non-convex generated primitive, visual twins are used |
| `mesh` | `dir` with OBJ/STL (optional MTL/PNG); `collision` = `coacd` (default), `hull` or `none`; `density`, `rgba`, `scale`; CoACD options (defaults in `pack.COACD`: `threshold` 0.05, `max_pieces` 16 (at most 64), `resolution` 1000, `preprocess_resolution` 30, `mcts_iterations` 60, `mcts_nodes` 10, `mcts_max_depth` 3) | One visual geom per mesh (group 1, density 0) and convex collision geoms (group 3) in the same body |
| `mjcf` | `dir` + `entry`: a finished model folder; optional `blender`: the Blender export folder of its meshes | Copied as it is and checked. Meshes without a `blender` source give warning PACK-01 |
| `import` | Either `file` (`.glb/.gltf/.obj/.stl/.ply/.off`) or `dir` (a Blender export with `asset.glb`); `scale`, `up`, `max_texture`, `mass`, `friction` and collision options | Runs the importer, then adds freejoint and convex colliders inside body `<name>` |

### Generated primitives

MuJoCo has only box, sphere, cylinder, capsule and ellipsoid. [`primitives.py`](../shapes/primitives.py) generates other common shapes. Write them in `geoms[]` like the built-in types. Sizes are meters, the shape axis is +Z and the origin is the center of the bounding box.

| `type` | Parameters | Collision |
|---|---|---|
| `cone` | `radius`, `height` (base down) | One convex mesh |
| `frustum` | `radius_bottom`, `radius_top`, `height` | One convex mesh |
| `hemisphere` | `radius` (flat side down) | One convex mesh |
| `wedge` | `half_extents` (rises along +x) | One convex mesh |
| `rounded_box` | `half_extents`, `radius` (edge radius, at most the smallest half size) | One convex mesh |
| `prism` | `sides` (3-64), `radius` (outer circle), `height`; one corner at +x | One convex mesh |
| `torus` | `radius` (axis to tube center), `tube_radius` | Equal convex sectors around the axis |
| `tube` | `radius`, `inner_radius`, `height` (open at both ends; a short one is a ring) | Equal convex sectors |
| `cup` | `radius`, `height`, `wall`, `bottom` (opening up) | One convex bottom and convex wall sectors |

`segments` around the axis is optional (default 48, 8-128). Non-convex shapes accept `pieces` (8-32 sectors); the default is the smallest number that fills less than 15 % of the wall thickness on the inner side.

- The visual mesh is a closed solid in `meshes/<geom>.obj`. Mass follows from mesh volume and `density`. Sector densities are scaled, so the mass equals that of the solid.
- If an object has one non-convex primitive, all collision geoms go to group 3, each geom gets a visual copy `<geom>_vis` in group 1, sectors are named `<geom>_c<k>`, and the body has an explicit `<inertial>` computed from the solids.
- Primitives have a color but no texture. For textures or labels, model the shape in Blender and pack it with kind `import` (see [usage](../README.md#usage)).
- The report has `collision: {mode: "generated", pieces, visual_twins, shapes}`; the limit of 64 collision geoms still holds.

Example with video: [generated-primitives](../../../../../examples/sensing-render/generated-primitives/README.md).
