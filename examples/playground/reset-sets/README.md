# Start states from a recording

Builds a set of start states for RL from a scene and a replayed recording: a Franka with a Robotiq 2F-85 puts an orange can into a black bowl. The scene and the replay come from the DROID dataset and are not included, so use the files here as a template.

The input directory needs a sealed scene (`scene.arsscene`), a replay report (`episode-*-replay.json`) and the task of the replay (`episode-*-task.json`).

```bash
../venv-ars/bin/python examples/playground/reset-sets/prepare.py $DATA $OUT [<spec>]
../venv-ars/bin/python -m ars resets build $OUT/task.json --spec $OUT/spec.json --device cpu --candidate $(git rev-parse HEAD) --output-root $OUT/runs --cache-root $OUT/cache
../venv-ars/bin/python -m ars train $OUT/task.json --spec examples/playground/reset-sets/rl-spec.json --reset-set <run>/reset_set.json
```

`prepare.py` unpacks the scene and writes `task.json` and `spec.json`. `$OUT` must be outside the checkout.

| Spec | Start states |
|---|---|
| `spec.json` | States along the replay and four generated families |
| `trajectory-spec.json` | One state for each 0.05 s of the replay |
| `trajectory-grasp-spec.json` | The same, plus 2,000 grasps with the TCP moved by up to 2 cm and 11° |

- The scene must belong to the replay. With an outcome file for the replay, set `require_success` to true.
- The same seed gives the same set on the CPU. On CUDA there are small differences.
- `rl-spec.json` uses absolute joint targets, episodes of 16 s and a success reward of 100.

See [learning](../../../src/ars/app/learning/README.md) for the format of the specs.
