# Study desk

| Task | What to do |
| --- | --- |
| [Bulb](bulb/README.md) | Screw a light bulb into a lamp |
| [Lipstick](lipstick/README.md) | Take the cap off a lipstick with one hand |
| [Laptop](laptop/README.md) | Type ABC on a keyboard |
| [Card](card/README.md) | Pick up a flat card |
| [Coin](coin/README.md) | Pick up a flat coin |

All tasks use a Franka arm. Bulb and lipstick use a gloved Wuji Hand 2; laptop, card and coin use a Sharpa Wave hand. The agent sees a fixed view and a D405 on the palm side of the wrist. Each `task.json` gives the start ranges and the reference seed.

Play an expert from the repository root.

```sh
../venv-ars/bin/python examples/benchmark/study/run.py <bulb|lipstick|laptop|card|coin> --out result.json
```

It runs on the CPU, where a run is repeatable. With `--device cuda:0` two runs are not bit-identical by default, and the bulb expert misses the socket in about one run in eight.
