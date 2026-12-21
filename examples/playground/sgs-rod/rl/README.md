# RL for the rod

Data for the training described in [sgs-rl](../../sgs-rl/README.md).

| File | Content |
|---|---|
| [profile.json](profile.json) | Hull of the rod and the names of the phases |
| [rl-spec.json](rl-spec.json) | RL spec: 2,048 worlds, 2,000 steps, action std up to 0.5 |
| [rl-spec-std2.json](rl-spec-std2.json) | The same with an action std up to 2.0 |
| [resets-spec.json](resets-spec.json) | Start states: one for each 0.05 s of expert trial 0 |

Create the scene and the trajectory first, with `build.py` and `run.py --first 0 --trials 1` from the [example](../README.md).

With `state: rest`, the rod falls over while it is being stood up, and a small change of the joints pushes it into the board in the hole. Few states remain in these phases. Set `state: dynamic`.
