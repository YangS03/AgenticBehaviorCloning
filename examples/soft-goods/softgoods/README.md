# Soft goods from Blender

`softgoods.py` makes household textiles as GLB files with UVs and a fabric material. They are static or rigid objects for a scene. Use it when the asset library has nothing that fits.

| `item` | What it is | Method | Default `size` (m) |
|---|---|---|---|
| `pillow` | Pillow, seat or sofa cushion | Generated surface | `[0.45, 0.45, 0.14]` (w, l, h) |
| `folded` | Folded towel, cloth or napkins | Generated layers | `[0.3, 0.25]`, optional height |
| `drape` | Blanket or throw over a support | Blender cloth | `[1.3, 0.9]` (x, y) |
| `hung` | Towel over a rail | Blender cloth | `[0.5, 0.7]` (along the rail, over it) |

![Pillow, folded towel, blanket on a box and towel on a rail, with a UV checker](templates.jpg)

## Use

Copy the script into the scene workspace, edit `PARAMS` at its top and export:

```sh
<directory of the checkout>/../venv-ars/bin/python -m ars.world.assets.build.blender softgoods.py export/cushion
```

From Python, call `blender.export(workspace, "softgoods.py", "export/cushion")` from `ars.world.assets.build`. Then add the object:

```json
{"kind": "import", "dir": "export/cushion", "collision": "hull", "mass": 0.48}
```

- **`pillow` and `folded`** are rigid. Take `mass` from `mass_kg` in `softgoods.json`. Without it the default density makes a pillow weigh 8 kg.
- **`drape` and `hung`** are only visual: use `"collision": "none", "free": false`. Nothing can rest on them. `sim_surface: true` also writes `sim_surface.obj` for a simulated cloth.
- **Origin:** the bottom centre for pillow, folded and a drape on a box; the origin of the mesh file for a drape on a mesh; the rail axis for `hung`.

### On a scene object

Name an object of the scene to put a throw on a sofa or a towel on a rack:

```python
PARAMS.update(item="drape", size=[0.9, 1.1], fabric="fleece", support={"object": "grey_sofa", "part": "back2"},
              offset=[0.0, -0.15, 0.0])
PARAMS.update(item="hung", size=[0.45, 0.44], fabric="terry", rail={"object": "drying_rack", "part": "rod5"},
              offset=[-0.1, 0.0, 0.0])
```

- The script reads the collision shapes from the nearest `scene.json` above the export folder, or from `PARAMS["scene"]`. Set `$ARS_PYTHON` to the ARS interpreter.
- `part` is the name of a geom or body and may contain wildcards. The sheet starts centred above it, moved by `offset` (`[dx, dy, yaw]`, m and rad).
- Nearby objects collide too. A side of the sheet that would hit a wall starts folded down.
- Add the result at the pose of the support, given as `place` in `softgoods.json`. Bake again when the support changes its shape.

### Parameters

| Parameter | Meaning |
|---|---|
| `fabric` | `terry`, `microfiber`, `jersey`, `fleece` or `woven_cotton` |
| `color`, `seed` | Linear RGB from 0 to 1; random seed |
| `texture`, `texture_tile` | Image file; metres per repeat, or `None` to stretch it once |
| `pinch`, `edge`, `top_share` | Shape of a pillow |
| `layers` | Layers of a folded item |
| `support` | `{"object": ..., "part": ...}`, `{"box": [w, l, h]}` or `{"mesh": "<.obj>"}` |
| `drop` | Start height of a drape above its support |
| `rail`, `rail_radius`, `front` | Rail; share of the length in front of it |
| `frames`, `rest_mm`, `rest_frames` | The bake ends when no vertex moves more than `rest_mm` × `rest_frames` in `rest_frames` frames |

`softgoods.json` reports the size, the mass, the triangles and whether the cloth came to rest. A bake that does not settle, or slides off its support, writes `error` and no GLB.

## Fabrics

| Fabric | kg/m² | Thickness (mm) | Tension | Bending |
|---|---|---|---|---|
| terry | 0.475 | 4.5 | 75 | 10 |
| microfiber | 0.275 | 2.25 | 75 | 2.5 |
| jersey | 0.17 | 0.85 | 25 | 0.25 |
| fleece | 0.325 | 2.25 | 75 | 5 |
| woven_cotton | 0.175 | 0.55 | 75 | 2.5 |

Tension and bending are Blender settings, not SI units. The script scales mass and stiffness with the cell size, so a fabric behaves the same at every resolution. A bake takes between a few seconds and a minute on the CPU.

## Limits

- There is no template for bags, garments or crumpled cloth.
- A sheet that hangs much further on one side of a round support slides off. Balance the two sides or use a smaller sheet.
- A large sheet over a thin rail is refused; the error gives the largest size that works.
- In a corner between two obstacles, a corner of the sheet can start inside one of them.
