# Stain shapes

![Panda wiping stains of several shapes with a sponge](images/rgb.jpg)

A stain can cover a whole surface or be a list of shapes: discs, blobs, streaks, rings, polygons or scattered dots. This example draws them on the panel of panda-wipe and can let the Panda wipe one.

```sh
CUDA_VISIBLE_DEVICES=<gpu> ../venv-ars/bin/python examples/cleaning/stain-shapes/stains.py --out <dir> --video <dir>/stain-shapes.mp4
```

The output is one directory per shape (scene and still image) and `stains.json` with each mask and its area.

- `--draw N --seed S` draws N random shapes instead of all.
- `--wipe 3.1.1.3.2` also records the Panda wiping that shape.
- `--third-party <dir>` loads the robot models from another checkout.

## Shapes

Write `contaminated_surfaces[].mask` as `{shapes: [...], plane?, projection?, side?, anchor?, background?}`. A number or a 2D array also works.

- Coordinates are local to the shape that carries the surface, in metres. `plane` is `xy` (default), `xz` or `yz`; `side` is + (default) or −.
- `projection: "surface"` (default) measures along the surface from `anchor`, also around edges. `"flat"` sprays from one side onto the faces it can see.
- `level` is the dirt at the start (0 to 1, default 1), `edge` the width of a soft rim in metres, `background` the dirt outside the shapes. Where shapes overlap, the larger value counts.

| Kind | Fields |
|---|---|
| `disc` | `center`, `radius` |
| `ellipse` | `center`, `radii [a, b]`, `angle?` |
| `rect` | `center`, `size [w, h]`, `angle?` |
| `ring` | `center`, `radius`, `width` |
| `streak` | `points` (two or more), `width` |
| `polygon` | `points` (three or more) |
| `blob` | `center`, `radius`, `roughness?`, `lobes?`, `seed?` |
| `scatter` | `bounds`, `count`, `radius`, `seed?` |

The texture adapts to the shapes: its cells are at most 5 mm wide and finer for narrow shapes. Only dirty cells cost time while wiping.

## Test points and parameters

The shapes of this example are the test points of capability 3.1.1 in `content/capabilities/tree/3.1.1.jsonl`. Each one has `params`: `kind`, an optional `count`, and a value or a `[lo, hi]` range for every field. Extra keys are `length` and `bends` for streaks, `sides` for polygons and `spread` for scattered dots.

`stain_shapes.sample(params, bounds, seed)` (in `src/ars/world/physics/effects/common/wiping/`) turns them into a mask at a random place. The same seed gives the same mask. To add a shape, add a test point with `params`; no code change is needed.
