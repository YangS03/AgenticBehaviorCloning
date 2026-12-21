# Small deformable scenes

Thirteen small scenes for cloth, garments, soft bodies and rope. Run them from the repository root.

```powershell
.\tools\scripts_win\Invoke-Ars.ps1 run examples/soft-goods/deformables/skirt/scene.json --steps 100 --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 commands examples/soft-goods/deformables/towel/fold.json examples/soft-goods/deformables/towel/fold-commands.json --device cpu --output-root <output> --cache-root <cache>
.\tools\scripts_win\Invoke-Ars.ps1 read <output>/state.json
```

On Linux use `tools/scripts_linux/ars.sh` with the same arguments, and `--device cuda:0` for the GPU. Both paths must be outside the checkout.

| Scene | Content |
|---|---|
| [tablecloth](tablecloth/README.md) | Thin cloth that falls, or drapes over a sphere |
| [towel](towel/README.md) | Thick towel, folded by commands |
| [skirt](skirt/README.md), [tshirt](tshirt/README.md) | Garments as thin or thick cloth |
| [sponge](sponge/README.md), [seal](seal/README.md), [pad](pad/README.md) | Soft bodies that fall or are pressed |
| [cantilever](cantilever/README.md), [span](span/README.md), [prebend](prebend/README.md) | Ropes that sag or wrap around a post |
| [press](press/README.md) | A plate presses cloth or a soft body |
| [host](host/README.md) | Shell, soft body and rod with SuperDex |
| [fba](fba/README.md) | Cloth and soft bodies with FBA |

## Conventions

- Units are m, kg, s and N. Z is up, and quaternions are xyzw.
- `reset` returns to the declared start. Nothing settles in advance.
- `state.json` and `topology.json` are for reading only, not for restoring a run. `read` needs no physics engine.
- When you copy a scene, copy its NPZ files too.

## Rods

For cantilever, span and prebend.

- The solver is VBD with 8 substeps at 50 Hz. The density is 350 kg/m³.
- `stretch_ke`, `stretch_kd`, `bend_ke` and `bend_kd` are solver penalties, not Young's moduli. `shear_*` defaults to the stretch values and `twist_*` to the bend values. A positive `twist_kd` makes the static twist too large.
- `Rod.nodes` replaces start, direction, length and segments. It needs at least three points. The start shape is also the rest shape.

## Soft bodies

For sponge, seal and pad.

- `scene.json` drops the body from 0.22 m. `compression.json` with `commands.json` presses its top to 80% of the height, holds and lets go. The boundary moves the nodes directly; no plate is involved.
- A grid body is placed by the centre of its bottom, an imported one by the origin of its file. An imported NPZ contains only `vertices` and `tets`.
- The materials are examples, not measured.

## Cloth

For tablecloth, towel, skirt and tshirt.

- Scenes with self-contact set `distance` 2 mm, `gap` 2 mm and `topological_filter` 2.
- Named sets of vertices are chosen once in the rest shape. Commands can pin, move and release them; the vertices keep their last speed when released.
