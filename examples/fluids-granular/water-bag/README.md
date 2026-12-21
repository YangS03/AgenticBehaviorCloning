# Water bag

![A gripper holding a bag of water](images/rgb.jpg)

A gripper lifts, squeezes or pours a plastic bag of water. It needs CUDA, `pyuipc` and the MuJoCo Menagerie.

```sh
../venv-ars/bin/python examples/fluids-granular/water-bag/demo.py "$ARS_ARTIFACT_ROOT/carry" carry
```

The other modes are `grasp`, `squeeze` and `pour`; give each its own directory. `--renderer ovrtx_fast` uses OVRTX.

## Set up your own bag

- Declare the bag in `cloth_uipc.cloths` and the liquid (`water` or `milk`) in `particles`. Set `cloth_uipc.liquid_shell` to the name of the bag. This couples both ways.
- The bag mesh is an NPZ in metres with consistent winding. `zip_ldpe` is a 40 µm plastic film; `silicone_bladder` is 1 mm silicone. The `thickness` field is half the real thickness.
- List both finger pads in `cloth_uipc.colliders`. Start with open jaws clear of the film, then close them around the rim.
- Place the water inside with one particle radius of clearance, or pour it in from a cup.

Read `particle_regions.water.volumes_ml.bag`, or use a `liquid_volume` goal with container `bag`. Near an open mouth the volume is approximate.

## Limits

- The bag cannot puncture or tear.
- The film is drawn opaque.
- The cost grows with particles × triangles.
