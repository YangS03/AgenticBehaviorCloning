# RL for the SGS tasks

PPO training for [sgs-gear](../sgs-gear/rl/README.md), [sgs-rod](../sgs-rod/rl/README.md), [sgs-nut](../sgs-nut/rl/README.md) and [sgs-yam](../sgs-yam/README.md). The start states come from an expert trajectory, and the sampler prefers states that the policy can almost solve.

## Train

Run in the repository root on Linux with CUDA. `<ex>` is `gear`, `rod` or `nut`. `<out>` is the output of `build.py` and `run.py` of that example.

```
E=examples/playground; C=$(git rev-parse HEAD)
cp $E/sgs-<ex>/rl/resets-spec.json <out>/      # its trajectory path is relative to the spec
../venv-ars/bin/python -m ars resets build <out>/task.json --spec <out>/resets-spec.json --device cpu --candidate $C \
    --output-root <runs> --cache-root <cache> --workers 16
../venv-ars/bin/python -m ars train <out>/task.json --spec $E/sgs-<ex>/rl/rl-spec.json --reset-set <set>/reset_set.json \
    --device cuda:0 --candidate $C --seed 0 --output-root <runs> --cache-root <cache>
# In another process: evaluate the checkpoints, and stop at 95% success
../venv-ars/bin/python -m ars.app.learning.ppo.evaluate <run> --task <out>/task.json --reset-set <set>/reset_set.json \
    --cache <cache> --rows nearest --per 50 --every 50 --parent <training PID>
../venv-ars/bin/python $E/sgs-rl/stoprule.py <run> --pid <training PID> --tau-max 0.1 --sr 0.95
```

`<run>` is the `artifact_path` that the training prints. In the start-state spec, `state: dynamic` keeps the speed of the expert, and `state: rest` lets each state settle first. Prefer `dynamic`: some phases, such as standing the rod up, cannot be at rest.

## Scripts

| File | What it does |
|---|---|
| [resume_train.py](resume_train.py) | Continues a training: `resume_train.py <run>/rsl_rl/model_<it>.pt <run>/rsl_rl train ...` with a new `--seed` |
| [stoprule.py](stoprule.py) | Stops the training when the evaluation reaches a success rate; `--select` picks the best checkpoint |
| [speed_probe.py](speed_probe.py) | Measures steps per second, memory and contacts |
| [distill.py](distill.py) | Trains a policy on camera images from a trained teacher |
| [merge_board_rows.py](merge_board_rows.py) | Joins start-state sets built for different board poses |

## What the training does

- An episode fails only on a timeout or a simulation error. After a dropped part it continues. With the reward `kind: sgs`, leaving the workspace also ends the episode, with a reward of −1.
- The time limit of an episode is 1.5 times the remaining time of the expert plus 100 steps.
- A world is reset when a robot joint exceeds 50 rad/s, an object joint 200 rad/s or a body 20 m/s. Its last step does not count.
- `train/dropped_rate` is the fraction of episodes in which the part was dropped after lifting.
- The action std is clipped to `[min_action_std, max_action_std]`.
- The contact capacity on the GPU is measured at the start and grows when needed.

## Distill to images

```
../venv-ars/bin/python $E/sgs-rl/distill.py <out>/task.json <set>/reset_set.json <cache> --spec $E/sgs-<ex>/rl/rl-spec.json \
    --teacher <run>/rsl_rl/model_<it>.pt --config $E/sgs-<ex>/rl/distill-spec.json --mode bc --worlds 512 \
    --device cuda:0 --out <dir> [--reference]
```

`--mode` is `bc`, `dagger` or `opd`. The student sees the robot state and images. The output is `student.pt`, `config.json` and `curve.jsonl` with the success rate, also after ten random actions. `--reference` evaluates the teacher first.
