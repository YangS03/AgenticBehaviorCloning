# Add a reinforcement learning task

How a new task uses the shared environment `RLEnv`. The [learning README](../../src/ars/app/learning/README.md) and the [`Backend` protocol](../../src/ars/base/contracts/learning/backend.py) define the interface; this page gives the steps.

`RLEnv` (`src/ars/app/learning/tasks/goal/env.py`) handles action mapping and interpolation, sampling of start states, rewards, success confirmation, faults, time limits and statistics. A **backend** handles the worlds: stepping, writing start states, observations, health, the goal. The task itself (model, logic, success condition, start scripts) lives in `examples/playground/<task>/`.

## 1. Choose a backend

- **You have an ARS scene and the goal can be written as `Task.goal`**: use the default `FleetBackend`. You write no code; `ars train` takes the task file and the training spec. Example: [sgs-rl](../../examples/playground/sgs-rl/README.md).
- **You need your own engine state or stepping** (a thread, a flexible strap): write a class that follows the `Backend` protocol in `examples/playground/<task>/backend.py`. Examples: `cable-tie/backend.py` and `yam-screw/backend.py`. Such a backend cannot use `ee_delta` actions, `fixed_body_pose`, cameras, model randomisation or the capacity probe.

The start scripts of the task bind the backend:

```python
ppo.runner.train(..., backend_factory=f, capacity={'mode': 'fixed'})     # f(*, worlds, device, use_cuda_graph) -> backend
ppo.evaluate.Evaluator(..., backend_factory=f, backend_task=task)
```

Keep the backend settings in the task directory and do not change them during a run: a run records the task and the reset set, not the backend settings.

## 2. Write and read start states

- `columns` names the five shared columns plus those of your backend (arrays of the same name in `states.npz`). `layout()` must equal `layout.names` of the reset set.
- `write_rows` accepts either `worlds` (an index tensor, rows in that order) or `mask` (a boolean per world, with a row for every world). Write each column with `tasks.goal.raw_backend.write_selected`.
- MuJoCo-Warp has no forward pass for a single world. After a partial reset your backend must restore what the other worlds read in the next step.
- `reset_row(world)` exports one row, so that `init_state/recordings.py` can build reset sets.

Test both ways of writing, and check that the worlds you did not write are bit-identical afterwards.

## 3. Goal, observations and health

- `goal(view, time_s)` returns `success` and `reward`; `potential(view)` is a progress measure (smaller is closer); `reset_goal(worlds)` clears timers and latches.
- Give `candidates` and `confirm` only if success needs a physical test. `ConfirmQueue` then schedules the tests.
- `fields()` returns the observations of the task with unit, quaternion order and tier. `extra_faults(view)` returns faults that only the backend can see.
- For MuJoCo-Warp build `health()` with `raw_health` and `capacity()` with `raw_capacity`. Overflow bits stay set, so read and clear them with `take_overflow` in every call; otherwise one overflow ends every later episode.

## 4. Before you train

Check that a recorded expert run succeeds, that zero actions hold the pose, that evaluation of given start states is repeatable, and that training continues from a checkpoint. Backends of your own need a fixed contact capacity.
