# ars.world.assets interface

For the Python entries (`sources`, `mesh` and so on) see the [README](README.md). This file defines the output of the asset importer, the continuous skin of articulated parts and the segmented flexible strip.

## glTF and mesh import

`ars.world.assets.build.gltf_import` (importer `ars.gltf-import.v1`) turns one glTF 2.0 file (`.glb`/`.gltf`) or OBJ/PLY/STL/OFF file into a visual model that ARS can load and a look file. It works offline and needs only the main environment.

```text
import_asset(src, out_dir, *, name, scale=1.0, up=None, max_texture=2048) -> report
python -m ars.world.assets.build.gltf_import <src> --out <dir> --name <name> [--scale S] [--up +Z] [--max-texture 2048]
```

`out_dir` must not exist or must be empty. `name` starts with a letter and has at most 40 letters, digits, `_` or `-`. Output, laid out like a scene root:

| Path in `out_dir` | Content | Identity |
|---|---|---|
| `<name>/<name>.xml` | Minimal MJCF: one body `<name>`, one `geom type="mesh"` per material (`contype=0 conaffinity=0 density=0 group=1`, no rgba, no joint), `mesh inertia="shell"` | Physics |
| `<name>/meshes/<name>_<k>_<material>.obj` | One OBJ per material in meters, Z up, with node transforms and `scale` applied; UVs if there is a texture. Normals of the source are kept; missing ones are made with a crease angle of 30 degrees | Physics |
| `<name>/meshes/<name>_<k>_<material>.mtl` | `Kd` = base color x mean of its texture; `map_Kd` if there is a base color texture | Look |
| `<name>/textures/<material>_<slot>.png` | Slots `base_color` and `emission` (sRGB), `orm`, `occlusion`, `normal` (linear). An image used twice is stored once. The longest side is at most `max_texture` (0 = no scaling) | Look |
| `evidence/look/<name>.json` | `scene-recon.look.v2` with all glTF material data ([contract](../../base/contracts/render/README.md#look-files-look-v2)) | Look |
| `<name>.import-report.json` | `ars.asset-import-report.v1`: source file and SHA-256, options, outputs, counts, bounding box (m), origin of normals and textures, warnings | Record |

- **Identity and reload:** the physical identity is the MJCF and its OBJ files. MTL, textures and look can change without resetting joints. The same source, options and environment give the same bytes.
- **Placing it in a scene:** the importer writes no colliders and no joints. A scene adds freejoint, collision geoms and inertia inside body `<name>`; the imported files stay as they are.
- **Transparent materials** (`transmission>0`) need a closed mesh with outward faces: `thickness>0` for solid glass, `thickness=0` for a thin shell (see [render appearance](../../base/contracts/render/README.md#render-appearance)).
- **Material names** become safe file names of at most 40 characters and are made unique without regard to case. No name gives `material_<i>`, no material gives `default`.
- **glTF mapping:** base color, metallic, roughness, alpha mode, cutoff and double sided are copied. emissiveFactor becomes emission_color; `KHR_materials_emissive_strength` becomes emission_strength (default 1). The metallic-roughness texture becomes `orm_texture`; an occlusion image of its own becomes `occlusion_texture`. `KHR_materials_transmission/ior/volume/clearcoat/sheen/specular/anisotropy` map to the fields of the same name. `extensions` and `extras` are kept (at most 64 KiB); others are recorded with a warning.
- **Emission** keeps the W-based strength of glTF and Blender (strength 1 is 683 nit in Nyx). This is overexposed at the default exposure, so the report gives a warning.
- **Refused** (`AssetImportError`, exit code 2): Draco, meshopt, KTX2/Basis, other required extensions, glTF versions other than 2.x, broken files, indices out of range, remote URIs, an output folder that is not empty, invalid name, scale or up axis.
- **Warnings only:** skins, animations and morph targets (the bind pose is used), points and lines, vertex colors, samplers other than REPEAT, different UV sets or transforms per slot (the first is used), normal maps on mirrored UVs, fewer than 4 vertices, more than 1.5 GB of texture memory.
- **OBJ/PLY/STL/OFF** are read with trimesh. `up` is the up axis of the source (default `+Z`). Without a material the look is gray 0.8, roughness 0.6, metallic 0. glTF is always +Y up in meters.


## Continuous skin over articulated parts

When rigid links stand in for flexible material or a physically continuous exterior, give that exterior **one
connected skin**. This includes insoles, belts, straps, watch bands, flexible book covers, shoe tongues, hoses,
cables, linked sausages in a common casing, pet toys, caterpillar track covers, plush limbs and garments modelled
with plates. Keep real seams between separate pieces such as doors, drawers, lids, box hinges, scissors, pliers,
laptop lids and individual track shoes. Judge the actual surface, even when all pieces use the same material.

Use `segmented_strip` below for straight strips. For a curved chain or a branching object, author the passive
MJCF first. Keep its contact proxies hidden (group 3), remove the split visual geoms, and build a connected
triangle mesh in the object rest frame in metres. Share vertex indices across joints. Give each vertex a mapping
from MJCF body name to nonnegative weight. Use one body away from a bend and blend across the seam, including
all supporting branches at a junction. Weights are normalized per vertex.

```python
from xml.etree import ElementTree as ET
import mujoco
from ars.world.assets.mjcf.skin import add_skin

# vertices (N, 3), triangles (F, 3), weights (N mappings) from the rest mesh.
# A junction row could be {"hub": .5, "left": .3, "right": .2}.
tree = ET.parse("model.xml")
m = mujoco.MjModel.from_xml_path("model.xml")
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
bind = {m.body(i).name: (d.xpos[i], d.xquat[i]) for i in range(1, m.nbody)}
add_skin(tree.getroot(), vertices, triangles, weights, bind, rgb=(.1, .6, .5))
tree.write("model.xml", encoding="utf-8")
```

Use body poses (position and wxyz quaternion) in the mesh frame. Pack as authored MJCF. Inspect both joint limits
in Nyx or OVRTX. The model checker reports sampled visual openings in ART-06 without affecting its verdict.
For unclear material boundaries add `<custom><text name="ars_surface" data="one-piece"/></custom>` to the MJCF.
`flexible` also opts in. Use `separate` for intentional seams.

### Skin limits

Linear blending costs one transform per nonzero weight per frame. It can narrow tight bends. Skinning changes
only rendering. Contacts, goals, reset and checkpoints use the rigid links. Use articulated skins for small
bends, libuipc for large shell folds, FBA for compressible volumes and rods or cables for distributed bending.
Single-world Nyx and OVRTX support one inline, solid-colour skin per passive object. Rebuild after editing weights.

The check samples up to 256 child vertices near each limited hinge. It looks for matching surfaces within
0.25 mm at rest and reports increases of at least 0.5 mm at a limit. Different tessellations, open meshes,
occlusion, one-sided sections and intermediate poses can cause misses or false alarms.

## Segmented flexible strip

For an articulated insole, belt, tape, strap or book cover, generate the passive MJCF in the model folder before
`ars_asset_check`. Use the normal `kind: "mjcf"` path with that folder and `entry: "model.xml"`.

```python
from pathlib import Path
from ars.world.assets.mjcf.strip import segmented_strip

xml = segmented_strip(
    [.033, .035, .035, .035, .035, .035, .038],
    [.035, .058, .052, .053, .066, .080, .078, .030], .0048,
    mass=.038, stiffness=.034, damping=.00048, limit=1.05, rgb=(.9, .864, .794),
    names=['heel', 'flex1', 'flex2', 'flex3', 'flex4', 'flex5', 'toe'])
Path('model.xml').write_text(xml, encoding='utf-8')
```

The free root starts at the first end on the midplane. Lengths run along +Y, full widths along X at each
boundary (repeat a width for a strap), thickness along Z, all in metres. Mass is total kg, distributed by length.
Each +X hinge uses the same stiffness (N m/rad), damping (N m s/rad) and symmetric limit (rad).
Use `initial_joints` and `object_joint` with e.g. `sole/bend1` for object `sole`. Default bodies are link0, link1, …
Read the angle in radians. Reset, checkpoint and replay use ordinary rigid poses.

### Strip limits

Keep the generated `ars_skin` skin and its bone bindings intact. Nyx and OVRTX blend shared rings, using one
sRGB colour. Rigid-only geometry diagnostics see only the hidden proxies and may flag them as invisible. Contacts use hidden overlapping boxes of mean segment width
with adjacent pairs excluded. Use gradual tapers and links long compared with thickness. Tight folds compress the
skin and can self-intersect. This model bends about one axis and has no stretch or twist.
