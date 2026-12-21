# RL reach

![Panda and a block on the floor](images/rgb.jpg)

A Franka Panda learns to move its `hand` into a small box in the air: x 0.43 to 0.47, y 0.18 to 0.22, z 0.38 to 0.42 m. This is the smallest complete RL example.

```bash
OUT=<directory outside the checkout>
../venv-ars/bin/python -m ars resets build examples/playground/rl-reach/task.json --spec examples/playground/rl-reach/resets.json --device cpu --candidate $(git rev-parse HEAD) --output-root $OUT/resets --cache-root $OUT/cache
../venv-ars/bin/python -m ars train examples/playground/rl-reach/task.json --spec examples/playground/rl-reach/spec.json --reset-set $OUT/resets/<run>/reset_set.json --device cuda:0 --candidate $(git rev-parse HEAD) --worlds 4096 --iterations 300 --output-root $OUT/train --cache-root $OUT/cache
```

| File | Content |
|---|---|
| `scene.json` | A Panda, a free box and the floor |
| `task.json` | The goal: three limits on the position of the hand. The episode ends on success |
| `resets.json` | 2,000 start states with random arm, gripper and box positions |
| `spec.json` | Observations, actions, reward and budget of the training |

The policy runs at 25 Hz and sets joint targets within 25% of the joint range around the start pose. It observes the joints, the TCP pose, the goal error and its last action. Training needs CUDA and `rsl-rl-lib`.
