# Many worlds on the CPU

![Levers in four worlds at different target angles](images/rgb.jpg)

N copies of the [PID lever](../mujoco4-pid/README.md) lift their loads to different angles. The script runs them one by one and then all together, and compares the results bit by bit.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-cpu-worlds/run.py --out <directory outside the checkout> [--worlds 64] [--render cuda:0]
```

In your own code, call `compile_scene(..., device='cpu', num_worlds=N)`. One `step()` then advances all worlds on the available CPU threads with `mujoco.batch`.

The states are identical to single runs. With 64 small worlds and 8 threads this is about 49 times as fast, because the fixed cost of a step is shared. For larger scenes the gain approaches the number of threads.

## Limits

- Several CPU worlds do not support particles, cloth, soft bodies, one-way or FBA coupling, sleeping, solver observables or kinematic roots. ARS raises `CpuWorldsUnsupported`.
- Model parameters per world (`set_world_params`) need CUDA.
- Checkpoints of several worlds are not supported.
