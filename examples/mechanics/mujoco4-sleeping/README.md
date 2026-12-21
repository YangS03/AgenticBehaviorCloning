# Sleeping bodies

![A tray of 288 blocks](images/rgb.jpg)

288 blocks lie on a table, and a large block falls on them. With `solver_options.sleep: true`, resting blocks sleep and cost no solver time. A hit wakes them, and they fall asleep again.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-sleeping/run.py --out <directory outside the checkout> [--no-graph] [--render cuda:0]
../venv-ars/bin/python examples/mechanics/mujoco4-sleeping/cafe.py   # a CR5A sweeps a café counter
```

`run.py` simulates the scene with and without sleeping. In the last second, when most blocks rest, a step is about 13 times as fast with sleeping.

## Support

| Setting | `sleep: true` |
|---|---|
| CUDA (MuJoCo-Warp) | Supported; `sleep_tolerance` defaults to 1e-3 |
| CPU (MuJoCo C) | Refused with `UnsupportedSolverOption` |
| `constraint_solver: cg` or `integrator: rk4` | Refused |

- Checkpoints include the sleep state. For an identical replay also set `deterministic: run_to_run`.
- A sleeping block does not creep, so final positions differ from a run without sleeping by a few millimetres.
