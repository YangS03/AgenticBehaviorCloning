# RL for the nut

Data for the training described in [sgs-rl](../../sgs-rl/README.md).

| File | Content |
|---|---|
| [profile.json](profile.json) | Hull of the nut and the names of the phases |
| [rl-spec.json](rl-spec.json) | RL spec: 2,048 worlds, 3,000 steps, action std up to 0.5 |
| [resets-spec.json](resets-spec.json) | Start states: one for each 0.05 s of expert trial 0 |

Create the scene and the trajectory first, with `build.py` and `run.py --first 0 --trials 1` from the [example](../README.md).

With `state: rest`, a small change of the joints pushes the nut into the stud, and few states remain. Set `state: dynamic`.
