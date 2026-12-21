# MPM experiment

A Franka holds a free cup of grains by contact and tips it, with two-way coupling between Newton MPM and the robot. The experiment does not solve the task: the cup slips out of the fingers while it turns. For pouring that works, see [granular-pour](../../fluids-granular/granular-pour/README.md).

```sh
../venv-ars/bin/python -B examples/dev/mpm-spike/sweep.py --suite granular --out <absolute output> --assets <mujoco_menagerie> --gpu 0
../venv-ars/bin/python -B examples/dev/mpm-spike/water.py --out <absolute output>/water-baseline.json
../venv-ars/bin/python -B examples/dev/mpm-spike/summarize.py --input <absolute output> --out <absolute output>/evidence.json
```

The other suites are `profile` and `render`. The scripts write metrics as JSON and states as NPZ.

What the experiment shows:

- Grid-based contact leaks through thin walls. Particle-based contact (`pic27`) does not.
- Fewer substeps and larger voxels are faster but leak more.
- MPM does not keep the volume of water at cup scale. Use PBF for water.
- A graph run and an eager run give different results, and so do two runs on CUDA.

The code uses the API of the coupled MPM examples in Newton (Apache-2.0).
