# Press dough

![A dough block with the dent left by the press](images/rgb.jpg)

A steel plate (2 × 2 cm) presses 15 mm into a dough block (4 × 4 × 3 cm, material `dough`), holds and lifts again. The dough keeps a print of about 8 mm.

```sh
../venv-ars/bin/python examples/fluids-granular/dough-press/press.py --cache <cache> --device cpu
```

The cache must be an absolute path outside the checkout.

## Limits

- The coupling is one-way: the dough does not push back on the plate. Set `particle_options.coupling: "two_way"` to change this.
- The dough does not harden, and the scene runs in one world.
- Elastic recovery is weak in this solver. Even a purely elastic block keeps a print of 2–3 mm.
