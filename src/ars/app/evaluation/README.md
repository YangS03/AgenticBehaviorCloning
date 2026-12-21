# ars.app.evaluation

This package runs episodes of a task and decides whether they reached the Goal. It contains the environments, the rollouts with simple action providers, the replay of episodes, and the physics checks of assets and robot packs.

- Only `GoalEvaluator` ([base.tasks](../../base/tasks/README.md)) decides about success. An action provider proposes actions or asks to stop; it cannot report success.
- Reward and end of episode are separate values.
- Physics runs in `Execution` (`ars.world.physics.core.execution`); this package never changes it.
- To evaluate an LLM agent, use `ars eval run`; see [the CLI](../../front/cli/README.md#sequential-evaluation-suites).

For signatures, errors and files see [INTERFACES](INTERFACES.md). For a single environment in Python start with [`ars.env`](../../env/README.md).

## Commands

| Command | What it does |
|---|---|
| `ars eval <task.json> --actions <provider.json> --device D [--episodes N] [--workers N \| --worlds N]` | Runs N episodes. `--workers` uses CPU processes, `--worlds` uses one batched simulation; choose one |
| `ars video --scene <scene\|task> --actions <actions> --out x.mp4 [--renderer R]` | Runs an action file, records every step and renders a video |
| `ars exec replay RUN_DIR [--episode N] [--device cpu\|cuda] [--strict] [--from-worker DIR]` | Repeats an episode of an agent run and reports the Goal and the differences |
| `ars assets check \| drop-check \| drop-probe` | Checks an asset pack, drops an object, samples a surface with a falling ball |
| `ars robots playtest <manifest>` | Tests the physics of a robot pack |
| `ars robots parts verify-timestep <pack>` | Finds the time steps at which a robot part works |

An installed `ars` needs `--candidate <SHA>` to record which code was used; the scripts in `tools/` add it for you.

The provider file of `ars eval` supports `idle` and `constant` only. It is a test input, not a policy interface.

## Modules

| Path | Content |
|---|---|
| `env.py` | `Env` (one world), `FleetEnv` (many equal worlds, also used for RL), `open_env` and `TaskEnv` (one task in a worker) |
| `run.py`, `fleet.py`, `actions.py` | Rollouts, one by one or batched, and the simple action providers |
| `action_video.py` | From an action file to a video |
| `online.py`, `trial.py` | Judge the samples of a running worker; trials inside the worker |
| `checkpoint.py` | Save and restore an episode together with its physics and Goal state |
| `episode_replay.py`, `control_replay.py`, `control_probes.py` | Replay from receipts or from the recorded control stream |
| `recorded_trial.py` | Judge a recorded success again |
| `assets/` | Asset check, drop check, drop probe |
| `robots/` | Playtest, time step check, gripper check, comparison for coupled fingers |

## Replay

**`ars exec replay`** sends the recorded commands of episode N (counted from 1) again. It reports the Goal, and the largest and final difference of joints, TCP and free bodies. `code_match` says whether the code is the same; `--strict` requires it. If commands are missing, the exit code is 2 and `reason` explains why. `--from-worker DIR` rebuilds the command file of an older run from the files of its worker.

### Replay of the control stream

Every episode of `TaskEnv` also stores the control values that were really applied. `control_replay.replay(source, samples, start=None)` starts a new worker, applies them again from the reset or from the checkpoint `start`, and returns `ars.control-replay.v1`:

- `stream_identical`: the replay applied exactly the same values;
- the first successful step of both runs;
- `compare`: the largest difference of each state value.

With a deterministic solver the states are bit-identical. On CUDA they drift by the small differences between runs.

## Limits

- Checkpoints of `Env` and `FleetEnv` are available from Python only (`checkpoints=True` with a `RunContext`).
- A task whose scene uses FBA needs `use_cuda_graph=False`.
- `ConstantAction` has no state. The state of your own provider is not part of a checkpoint.
