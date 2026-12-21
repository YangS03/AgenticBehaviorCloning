# Cushions and pillows

![Panda at a table with a seat cushion, a box and a neck pillow](images/rgb.jpg)

A Panda puts a 1 kg box on a cotton-filled cushion, which keeps a dent. It then pinches a neck pillow and lifts it by 20 cm.

```sh
../venv-ars/bin/python examples/soft-goods/cushions/run.py --device cuda:0 --video cushions.mp4
../venv-ars/bin/python examples/soft-goods/cushions/run.py --demo fluff --video cotton-fluff.mp4   # press a pillow, then pat it back
../venv-ars/bin/python examples/soft-goods/cushions/run.py --demo stack --video cotton-stack.mp4   # drop one pillow on another
```

`--menagerie` selects another checkout of the MuJoCo Menagerie. Each run prints its measurements as one JSON line: how deep the box sinks, the thickness of the cushion before and after, and how far the pillow rises.

A cushion is one row in the scene: `{kind, name, position, size, fill}`.

| `fill` | Behaviour |
|---|---|
| `cotton` | Sinks fast and recovers only partly; pat it to fluff it up |
| `memory_foam` | Sinks and recovers slowly, but fully |
| `latex` | Fast, springy, recovers fully |

Cotton recovers when it is squeezed and released after a short wait. Light pats and shaking do nothing. `"plasticity": {"cycle_rate": 24}` sets how much each cycle recovers.

## Goals

Take the target values from the parameters of the task.

- **Press to a depth:** `indentation` on the top surface (index 2, `max`) within `depth_m ± tol_m`, inside `hold_for`.
- **Recover:** `particle_set_axis` (index 2, `extent`) above a fraction of the thickness at rest.
- **Stack:** enough particles of the upper pillow lie in a region above the lower one, for `hold_s`.

## Limits

- All soft bodies of a scene share one Rayleigh damping, so do not mix fills in one scene unless you set `rayleigh_alpha` and `rayleigh_beta` yourself.
- The cover is only drawn. It has no wrinkles or seams of its own.
- Keep the mesh spacing below a quarter of the narrowest contact. The neck pillow uses 0.025 m.
