# Gear meshing

![UR5e holding a gear over its shaft](images/rgb.jpg)

A UR5e with a Robotiq 2F-85 picks up a gear that lies upside down, turns it over, puts it on a free shaft and meshes it with two other gears. It uses contact only. The task follows a real-robot video of the [SGS paper](https://arxiv.org/abs/2610.12465); the video is not included.

```
../venv-ars/bin/python examples/playground/sgs-gear/build.py  --out <new directory outside the checkout>
../venv-ars/bin/python examples/playground/sgs-gear/run.py    --out <same directory> --first 0 --trials 12 [--trace]
../venv-ars/bin/python examples/playground/sgs-gear/render.py --root <same directory> --trial 0 --device cuda:0
```

`build.py` writes the scene and the task. `run.py` runs a scripted expert from changed start positions (up to 15 mm, any yaw) and writes a trajectory for each success. `render.py` writes a video; `--clip <video>` puts another video next to it. For training see [rl](rl/README.md).

## Scene and goal

- Module 1, pressure angle 20°, 20, 40 and 60 teeth, face width 10 mm. The shaft has a radial clearance of 0.4 mm.
- MuJoCo at 100 Hz with 4 substeps.
- **Goal:** for 0.2 s, the gear is within 2.5 mm of its shaft, at most 1.5 mm above the board and tilted by at most 5°. It reaches this depth only when the teeth mesh.

## Expert

1. Grip the ring of the gear, lift it, lean it on the board and release it.
2. Grip the hub from the side, lift, turn the hub up and move the bore over the shaft.
3. Release, press down with nearly closed fingers and twist by one tooth to each side.

## Limits

- The gear slips in the pads when the wrist turns fast. The expert takes 1.8 s for the turn.
- Do not close the gripper completely (255): the pads collide and the IK fails. The expert presses with 215.
- The joints lag by about 0.2 s, so the expert sends its targets earlier.
