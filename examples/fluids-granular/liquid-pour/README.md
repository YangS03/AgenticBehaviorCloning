# Pour water from a hinged cup

![Water pouring from a tilted cup into a box](images/rgb.jpg)

A servo tilts a cup with 120 mL of water (7,680 particles) from 0 to 1.95 rad in two seconds. The water flows into a receiver.

```sh
../venv-ars/bin/python examples/fluids-granular/liquid-pour/pour.py --cache <cache> --samples <output>/pour-samples.npz
ars video <output>/pour-samples.npz --scene examples/fluids-granular/liquid-pour/scene.json --camera pour --renderer nyx_reference --height 720 --width 1280 --out <output>/liquid-pour.mp4
```

Use absolute paths outside the checkout. The water is drawn as single particles, so it looks grainy from close up.

## Task and measurements

The `liquid_volume` goals in [task.json](task.json) ask for at least 96 mL in the receiver (`rig/receiver`) and at most 6 mL left in the cup (`rig/cup`), held for 0.5 s.

`pour.py` checks the Goal in every frame. It prints the volume in each container, in the air and outside, the liquid level, the leaks through walls and the time of the first success.
