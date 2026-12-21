# Peeling

<img src="images/rgb.jpg" width="49%" alt="Apple peel coming off in a spiral"> <img src="images/rgb-hand.jpg" width="49%" alt="Jaws pulling down a banana peel">

Four demos: peel a banana or an orange by hand, peel an apple with a blade, or tear a weak rind. They need CUDA.

```sh
../venv-ars/bin/python examples/mechanics/peeling/demo.py <output>/banana banana --seed 14 --clip
../venv-ars/bin/python examples/mechanics/peeling/demo.py <output>/orange orange --seed 3 --clip
../venv-ars/bin/python examples/mechanics/peeling/demo.py <output>/tool tool --seed 14 --clip
../venv-ars/bin/python examples/mechanics/peeling/demo.py <output>/weak weak --seed 14 --clip
```

Use a new absolute directory for each run. `--clip` writes `peeling.mp4`.

## Hand

```json
{"cloth_uipc":{"rind":{"name":"orange","position":[0,0,0.135],"radius":0.04,"height":0.08,"roundness":1,"cell_size":0.012,"seed":14,"nails":[{"body":"rig/left","tip":[0,0,-0.008],"radius":0.017,"release_body":"rig/right","release_gap":0.013}]}}}
```

- **Size:** `position` is the bottom centre, all lengths are in metres. `stem_height` adds a free tip, and `collar` fixes a fraction of the height for good.
- **Nails:** each nail is a point on a body with a grip radius. A press above `puncture_force` (N) opens the rind and grips it. With `release_body`, closing the jaws below `release_gap` pinches; opening lets go. A nail that enters the flesh counts as a gouge.
- **Tearing:** the seed sets the cell pattern of size `cell_size`. `fibre` (`axis`, `meridian` or `field`) and `anisotropy` set the grain. `toughness_along` and `toughness_across` (J/m²) and `tensile_strength` (Pa) set the seams, `adhesion` and `strength` the bond to the flesh.

The flesh is a fixed core without a rigid-body collision shape.

## Blade

```json
{"peeling":{"name":"apple","body":"rig/fruit","radii":[0.042,0.042,0.04],"tool":"peeler","blade":{"body":"rig/blade","edge":[[0,0,-0.01],[0,0,0.01]],"feed":[-0.44394810697,-0.8960524975,0],"half_thickness":0.0003}}}
```

- The fruit must be an ellipsoid with half axes `radii` (m). Its rigid collision shape stays inside the flesh and does not change.
- `edge` and the unit vector `feed` are in the blade frame. Tilt `feed` into the fruit and move along the surface. One step must stay below a quarter of the smallest radius.
- The `peeler` limits the depth to 1.35 times the skin; `knife` has no guard. A cut that is too deep or too steep stalls and counts as a gouge.

Use one world and one of the two modes at a time.

## Goals

Use `object_state` with the object name as prefix, for example `orange_removed` of at least 0.8 and `orange_gouges` equal to 0.

| Mode | States |
|---|---|
| Hand | `removed`, `pieces`, `smallest`, `median`, `largest`, `punctures`, `gouges` |
| Blade | `removed`, `strips`, `longest_m`, `depth_m`, `gouges` |

One continuous strip without a gouge:

```json
{"kind":"all","of":[{"kind":"object_state","subject":"apple_strips","lower":1,"upper":1},{"kind":"object_state","subject":"apple_longest_m","lower":0.2,"upper":1},{"kind":"object_state","subject":"apple_gouges","lower":0,"upper":0}]}
```
