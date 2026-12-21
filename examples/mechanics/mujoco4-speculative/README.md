# Speculative contacts

![Speculative contact off and on](images/rgb.jpg)

Five aluminium plates, 4 mm thick, fall on a shelf that is 1 mm thick. Without speculative contacts, plates dropped from 0.5 m or more pass through the shelf between two substeps. With `solver_options.speculative: true`, all five stay on it.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-speculative/run.py --out <directory outside the checkout> [--render cuda:0]
```

## Support

| Device | `speculative: true` |
|---|---|
| CPU (MuJoCo C) | Supported |
| CUDA (MuJoCo-Warp) | Refused with `UnsupportedSolverOption`; MuJoCo-Warp does not have this feature |

On CUDA, use more substeps instead, so that a body moves less than the thickness of the obstacle in one substep.
