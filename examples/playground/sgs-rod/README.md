# Rod in a hole

![UR5e holding a rod over a hole](images/rgb.jpg)

A UR5e with a Robotiq 2F-85 stands a steel rod up with one finger, grips it from above and inserts it into a hole. It uses contact only. The task follows a real-robot video of the [SGS paper](https://arxiv.org/abs/2610.12465); the video is not included.

```
../venv-ars/bin/python examples/playground/sgs-rod/build.py  --out <new directory outside the checkout>
../venv-ars/bin/python examples/playground/sgs-rod/run.py    --out <same directory> --first 0 --trials 12 [--device cuda:0] [--trace]
../venv-ars/bin/python examples/playground/sgs-rod/render.py --root <same directory> --trial 0 --device cuda:0
```

`run.py` runs a scripted expert from changed start positions (up to 15 mm and 30° yaw) and writes a trajectory for each success. `render.py --clip <video>` puts another video next to the render. For training see [rl](rl/README.md).

## Scene and goal

- **Rod:** 16 mm diameter, 50 mm long, 78.5 g. The hole has a radial clearance of 0.25 mm and is 22 mm deep.
- **Goal:** for 0.2 s, the rod stands in the hole within 2.5 mm of its axis, at the seated height (−1 to +1.5 mm) and tilted by at most 5°. Either end can point up.

## Stand the rod up with one finger

The finger presses on the top of the rod near one end and moves on a quarter circle around the lower edge. Only friction lifts the rod, and the fingers of the gripper bend when they press harder. This needs a pad friction of 1.0 or more. The library pad has 0.65 and fails, so this scene sets 2.0, as in the paper.

## Limits

- Press 3 to 5 mm deep. With less the rod does not stand up, and with more it is kicked away.
- After 60° of rotation the finger must let go. The expert tries up to three times.
- The IK does not avoid obstacles. The expert picks the end of the rod where no finger hits a bolt.
- The joints lag by about 0.2 s, so the expert sends its targets earlier.
