# PID and position servo

![Levers driven by PID and by PD](images/rgb.jpg)

Two equal levers lift 4 kg to 90°. The left one uses a `<pid>` actuator, the right one a `<position>` servo with the same kp and kv.

The servo jumps to the target and stays 2.4° too low, because it needs an error to hold the weight. The PID moves at a limited speed, and its integral term removes the error.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-pid/run.py --out <directory outside the checkout> [--device cuda:0] [--render cuda:0]
```

The settings are in `rig/model.xml`: kp 400, kv 40, ki 800, integral force limit `imax` 25 N·m and set-point speed limit `slewmax` 1.2 rad/s. The PID overshoots by about 5°. A smaller `ki` or `imax` reduces this but removes the error more slowly.

See the [robot interfaces](../../../src/ars/world/robots/INTERFACES.md) for the supported options.
