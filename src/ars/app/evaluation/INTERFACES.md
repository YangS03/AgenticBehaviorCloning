# Interfaces of ars.app.evaluation

See the [README](README.md) for commands and modules. Units and world indexing follow [base.sim](../../base/sim/INTERFACES.md); run directories and file references follow [base.records](../../base/records/INTERFACES.md).

## Actions and Goals

`Action(commands=(), stop_reason="")` is immutable. `commands` is a sequence of `(effector_id, values)`. An `ActionProvider` has `act(observation: dict) -> Action`. `ConstantAction(commands)` always returns the same action.

`make_provider(spec, scene)` accepts `kind` (`idle` or `constant`) and `targets`. `idle` needs empty targets, `constant` needs at least one. Targets name effectors of `scene.robots`. A wrong name, width, range or an unknown field raises `ValueError`. Native actuators of imported models are not targets here.

`GoalEvaluator(goal)`:

- `reset()` clears latches and timers.
- Calling it with a snapshot returns `Verdict(success, reward, metrics)`.
- `all`: the reward is the fraction of satisfied children.
- `once`: success stays true after the first time; the reward follows the child.
- `hold_for`: the child must hold without interruption for a time in simulated seconds.
- `always`: the child must hold at every evaluation since the reset. The first violation is final.
- Limits are inclusive. Leaves about particles read the particle fields of the snapshot; the batched `GoalProgram` of RL refuses them.

`finish(verdict, *, diverged, request, step, limit, terminate_on_success)` returns `(terminated, truncated, info)`. The order is: diverged, request of the policy, success, truncated. A diverged episode has reward 0. An episode that succeeds in its last allowed step is both terminated and truncated, with `close_kind` `success`.

## Environments

| Signature | Behaviour |
|---|---|
| `open_env(source, config=EnvConfig())` → `TaskEnv` | One task in one worker. `source` is a sealed scene directory or `(scene, task)`. Methods: `spec`, `reset(seed=None)`, `step(action)`, `evaluate`, `render(cameras=None)`, `camera_use`, `checkpoint`, `restore`, `replay_controls`, `health`, `close`. The seed selects the instruction and draws the `start_state`. See [ars.env](../../env/README.md) |
| `Env(task, *, device, cache, use_cuda_graph=True, checkpoints=False, context=None)` | Compiles the scene. Call `reset` before the first step. `checkpoints=True` needs a `context` |
| `Env.reset(episode_id=0)` | Returns `(observation, info)`. The start state already counts for latches and timers |
| `Env.observe()` | Snapshot with the episode; `RuntimeError` before the first reset |
| `Env.step(action)` | Checks all commands, applies them and advances one control step. Returns `(observation, reward, terminated, truncated, info)`. `ValueError` for a wrong action, `RuntimeError` after the end of the episode |
| `Env.close()` | Closes the execution |
| `FleetEnv(task, *, num_worlds, device, cache, use_cuda_graph=True, checkpoints=False, context=None)` | Equal worlds in one simulation, each with its own Goal and episode. `worlds_mode="process"` starts one process for each world instead; this is for deformable scenes and has the dictionary methods only |
| `FleetEnv.reset(episodes, states=None, goals=None)` | `episodes` is `{world: episode_id}`. `states` gives start states and `goals` one Goal for each world. With checkpoints, all worlds must be reset together |
| `FleetEnv.observe()` | `{world: snapshot}` of all worlds with an episode, finished ones included |
| `FleetEnv.step(actions)` | Needs exactly one action for each active world. Returns `{world: 5-tuple}` |
| `FleetEnv.observe_tensors()`, `step_controls(values, *, world_ids=None)` | Fast path for RL: device arrays without copies, no Goal evaluation and no episode handling |

Finished worlds keep moving with the others, but their last result is kept.

## Runs

| Signature | Result |
|---|---|
| `run.rollout(task, provider_spec, episode_id, context, *, device, use_cuda_graph=True)` | Writes inputs, trajectory, final state and manifest of one episode. An error inside the episode is written to `failure` and gives `INCOMPLETE` |
| `run.run(task_path, provider_path, episode_ids, context, *, device, workers=1, use_cuda_graph=True)` | Several episodes with unique ids. More than one worker only on the CPU |
| `fleet.rollout_fleet(task, provider_spec, episode_ids, context, *, device, num_worlds, use_cuda_graph=True)` | The same with batched worlds |

`COMPLETE` means that the record is complete. It does not mean success. Wrong arguments and failed writes raise an exception.

## Checkpoints

`EvaluationCheckpoint` stores the episode, the done flags, latches, timers and the drawn start state together with the physics. `capture_checkpoint()` returns a `SceneCheckpoint`; `restore_checkpoint(point_or_path)` takes it, or the path of a saved file, and starts a new branch. A checkpoint of another task, Goal or number of worlds is refused.

## Judging samples

`OnlineEvaluator(goal, *, budgets=None, articulations=None)` judges the samples that a worker publishes. It does not read the physics or a clock.

- `evaluator(sample, *, usage=None)` returns `{done, success, reason, coord}`. `coord` names the worker session, generation and step.
- Samples must come in the order of their steps. Call `reset()` for a new episode or a new generation.
- The first final result stays. The order is: diverged, success, budget (`reason` is `budget:<field>`).
- The caller passes the total use of time, tokens and turns in `usage`. `sim_steps` is the step of the sample unless you pass it.
- Joint Goals need `joint_q` and the joint description `ars.articulation.v1` of the same generation, in the sample or in the constructor.
- `goal_results` holds the last metrics of each leaf.
- `seed(samples, *, terminal=False, settled=None)`, called after `reset()`, feeds the samples before a restored checkpoint, so that latches and timers continue.

`hold_for` can see only the samples it gets, so record the sampling interval with the result.
