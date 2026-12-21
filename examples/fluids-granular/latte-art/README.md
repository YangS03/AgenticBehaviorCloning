# Latte art

![Milk pattern on the coffee in a cup](images/rgb.jpg)

A pitcher pours 135 mL of steamed milk into 60 mL of espresso and draws a heart or a tulip. Milk poured from high up sinks below the crema; milk poured from close to the surface floats and draws.

```bash
../venv-ars/bin/python examples/fluids-granular/latte-art/pour.py --pattern heart --device cuda:0 --cache /tmp/latte-cache --out /tmp/latte-out
```

- `--pattern` is `heart`, `tulip` or `high_only` (all milk sinks, no pattern).
- `--render --views hero,top,side --spp 32` adds Nyx videos.

The falling milk is a 3D PBF liquid. The surface in the cup is a 2D layer declared in `particle_options.surface_fluids`. Only Nyx draws it.

## Task and goal

[task.json](task.json) asks for all of these at once, held for 0.25 s:

- `surface_pattern` on `latte`: `heart_iou` of at least 0.60, `symmetry` of at least 0.85 and `volume_ml` between 180 and 200;
- `liquid_volume` of `milk` in `spilled`: at most 2 mL.

The scripted heart reaches an IoU of about 0.82 and spills nothing.

## Assets

`build_assets.py` makes the cup, saucer, pitcher and counter in Blender. The pitcher's collision shape comes from `ars.world.assets.collision.vessel`, which builds a watertight cavity from the visible mesh. The textures are CC0 1.0: ambientCG `WoodFloor051`, `Metal009` and `Tiles107`, and Poly Haven `blinds`.
