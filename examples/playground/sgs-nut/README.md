# Nut on a stud

![UR5e placing a nut on a stud](images/rgb.jpg)

A UR5e with a Robotiq 2F-85 puts an M16 nut on a stud, starts the thread and then spins the nut down with one finger. The thread is real helical geometry: there is no screw joint and no constraint. The task follows a real-robot video of the [SGS paper](https://arxiv.org/abs/2610.12465); the video is not included.

```
../venv-ars/bin/python examples/playground/sgs-nut/build.py  --out <new directory outside the checkout>
../venv-ars/bin/python examples/playground/sgs-nut/run.py    --out <same directory> --first 0 --trials 16 [--device cuda:0] [--trace]
../venv-ars/bin/python examples/playground/sgs-nut/render.py --root <same directory> --trial 0 --device cuda:0
```

`run.py` runs a scripted expert from changed start positions (up to 15 mm, any yaw) and writes a trajectory for each success. `render.py --clip <video>` puts another video next to the render. For training see [rl](rl/README.md).

## Scene and goal

- **Nut:** M16×2, 24 mm across the flats, 13 mm high, 30 g. The stud has 10 mm of thread below a 4 mm plain lead-in.
- **Goal:** for 0.2 s, the nut is within 2.5 mm of the axis of the stud, at most 0.5 mm above the board and tilted by at most 5°. This takes about 3.6 turns.

## Thread model

[nutbolt.py](nutbolt.py) builds the thread from convex pieces. To make a similar thread:

- Use 24 pieces per turn on the stud and let neighbours overlap by a third, or the nut catches on the joints between them.
- Cut the thread of the nut into short lugs, 8 per turn. Two continuous polygon helices lock on their edges.
- Use a clearance of 0.1 mm radially and 0.075 mm per flank, and a contact `solref` of 0.005. With the default 0.02 the nut falls through the thread.
- On the GPU, set `mujoco_nconmax`. The scene uses 640 per world. MuJoCo-Warp stores broad-phase pairs in the same pool, and with a pool that is too small the nut falls through.

## Limits

- After only a quarter turn, a fast push knocks the nut off or tilts it. The expert therefore pushes slowly, at 0.09 m/s.
- The pads are wider than the narrow fingertips of the real robot, so the finger moves on an arc.
- The joints lag by about 0.2 s, so the expert sends its targets earlier.
