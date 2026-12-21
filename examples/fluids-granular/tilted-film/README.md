# Tilted cup

![A tilted cup with a heart pattern on the liquid](images/rgb.jpg)

A cup with a latte pattern tilts from upright to 40°. Its surface stays level, and the liquid that crosses the rim falls as particles.

```sh
../venv-ars/bin/python examples/fluids-granular/tilted-film/run.py <output>
```

Nyx writes a half-speed MP4 and a picture with three frames.

Point `particle_options.surface_fluids[].spill_pool` to a PBF entity with `fill.parked: true` that can hold `initial_ml`. Spilled particles come from this pool. The volume is counted in whole nanolitres, so none is lost.

The surface follows the first sideways slosh mode of a cylinder ([NASA SP-106, chapter 2](https://ntrs.nasa.gov/citations/19670006557)). This holds for round cups while the liquid still covers the whole bottom.

Read `rim_rise_m` and `spilled_nl` through `surface_pattern`. If liquid flows back, `spilled_nl` still counts it.
