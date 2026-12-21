# Generated shapes

![A set of generated shapes](images/rgb.jpg)

One of each generated shape falls on a table: cone, truncated cone, hemisphere, wedge, rounded box, prism, torus, tube and cup. The run checks that the visible and the collision shape agree.

```bash
../venv-ars/bin/python examples/sensing-render/generated-primitives/primitives.py --out <new directory outside the checkout> --device cuda:0
```

The output has the scene, the object packs, the samples, a video and a picture of the collision shapes. The script prints the final tilt, height and speed of each object. `--tilt`, `--seed` and `--seconds` change the drop, and `--no-video` runs only the physics.

Convex shapes collide as one convex mesh. Torus, tube and cup collide as convex segments, so their holes stay open. For the parameters see [building assets](../../../src/ars/world/assets/build/README.md).
