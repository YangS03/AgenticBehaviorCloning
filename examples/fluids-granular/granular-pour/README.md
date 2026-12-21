# Pour rice from a hinged cup

![Rice pouring from a tilted cup into a box](images/rgb.jpg)

The cup from the [water example](../liquid-pour/README.md) holds 120 mL of rice (7,680 particles). It tilts from 0 to 1.95 rad in two seconds, and the rice falls into a receiver.

## Usage

```sh
../venv-ars/bin/python examples/fluids-granular/granular-pour/pour.py --cache <cache> --samples <output>/pour-samples.npz
```

The script prints the share of rice in each container and checks for leaks.

In a scene, add one `particles` row with `material` set to `sand`, `rice`, `beans`, `sugar` or `cereal`, and `fill.container` set to the container. List further containers to measure in `particle_options.containers`.

## Limits

- **Coupling:** one-way by default, so the rice does not push on the cup. `particle_options.coupling: "two_way"` turns the reaction on.
- **Thin walls:** a wall thinner than two voxels can leak. The example uses 5 mm walls and particle-based contact. Use at least four substeps.
- **Wall friction:** granular materials carry their own `wall_friction` (0.14 for rice, see [free-heap](../free-heap/README.md)). With the default rigid-body friction, rice sticks to the tilted wall.
