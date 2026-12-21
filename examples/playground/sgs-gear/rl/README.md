# RL for gear meshing

Data for the training described in [sgs-rl](../../sgs-rl/README.md).

| File | Content |
|---|---|
| [profile.json](profile.json) | Hull of the gear and the names of the phases |
| [rl-spec.json](rl-spec.json) | RL spec: 2,048 worlds, 2,000 steps, action std up to 1.0 |
| [resets-spec.json](resets-spec.json) | Start states: one for each 0.05 s of expert trial 0 |

Create the scene and the trajectory first, with `build.py` and `run.py --first 0 --trials 1` from the [example](../README.md).

With `state: rest`, few states pass the checks while the gripper closes on the ring and while the gear leans on the board. Set `state: dynamic` to cover these phases.
