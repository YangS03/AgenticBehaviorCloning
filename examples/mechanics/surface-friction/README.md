# Surface materials and friction

![Four inclines with blocks of different materials](images/rgb.jpg)

Four slopes of 30° with one box each. `surface_materials` sets the look and the friction together, also for a part of an object.

```sh
../venv-ars/bin/python examples/mechanics/surface-friction/incline.py --cache <cache> [--device cuda:0] [--samples incline-samples.npz]
```

The script prints how far each box moved, in metres.

| Slope | Materials | Result |
|---|---|---|
| `rubber_floor` | Rubber slope, box without a material | Stays |
| `ice_floor` | Ice slope, box without a material | Slides; the declared material decides |
| `band_bottom` | Wood slope, metal box with a rubber strip at the bottom | Stays on the rubber |
| `band_top` | The same box with the strip on top | Slides on the metal |

The strip is a `regions` entry. Change the material lines in [scene.json](scene.json) and run again. Only regions of visible primitive shapes get their own colour.
