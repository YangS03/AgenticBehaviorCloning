# Fill a cup, then draw on it

![Milk pouring from a jug into a cup](images/rgb.jpg)

An emitter fills an empty cup with 60 mL of espresso, and a pitcher then pours milk and draws a heart. Both steps run in one scene.

```bash
../venv-ars/bin/python examples/fluids-granular/surface-fluid-phases/run.py --device cuda:0 [--render --out /tmp/surface-fluid-phases]
```

The run prints the measures of both steps and the volume balance.

## The two steps

1. **Fill.** `initial_ml` is 0 and `base_materials` is `["espresso"]`. The espresso particles that reach the bottom become the 2D surface layer. No volume is lost (`base_absorbed_ml`).
2. **Draw.** `surface_materials` is `["milk"]`. Milk faster than `v_crit_mps` sinks, and slower milk floats, as in [latte-art](../latte-art/README.md).
