# Winch and cable

![A winch spool lifting a load](images/rgb.jpg)

A winch winds up a cable, lifts a 2 kg weight, holds it and lets it down again. The slack cable never pushes the weight.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-tendon-spool/run.py --out <directory outside the checkout> [--render cuda:0]
```

Physics runs on the CPU. `--render` writes `winch.mp4` with Nyx on the left and the MuJoCo renderer on the right; only the right one shows the cable.

In `rig/model.xml`:

- **Spool:** `<geom geom="drum" turns="3"/>` in the cable path. The drum winds or releases as much cable as it turns, here 3 cm per radian, without a limit on the turns.
- **Cable:** `springlength="0 1.808"` with stiffness and damping. The tension is zero when the cable is slack.

## Device support

| | CPU | CUDA |
|---|---|---|
| Spool | Yes | Refused (`tendon_spool_cuda`) |
| Cable with damping | Yes | Refused (`damped_cable_cuda`) |
| Cable without damping | Yes | Yes |
