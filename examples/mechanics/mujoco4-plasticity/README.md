# Plastic springs

![A permanently bent wire next to an elastic one](images/rgb.jpg)

Two equal wires are pressed down by 0.2 m and released. The left one has a yield angle (`springyield="5"`, in degrees) and stays bent. The right one springs back.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-plasticity/run.py --out <directory outside the checkout> [--device cuda:0] [--render cuda:0]
```

Yield is ideal plastic: the rest angle follows once the joint bends beyond the yield angle. The permanent bend is the peak angle minus the yield angle, here 19.5° − 5° = 14.5°.

## Support

- `springyield` works for joints and tendons, on CPU and CUDA.
- Checkpoints save and restore the plastic state. `reset` returns to the first shape.
- Flex bodies and their `stressyield` are not supported; the importer refuses them.
