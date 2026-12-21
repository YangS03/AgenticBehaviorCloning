# ars.app.learning

This package contains the parts for reinforcement learning on ARS tasks: where an episode starts (reset sets), the environment with rewards, and the training methods (PPO, model-based RL, visual distillation).

- It drives physics only through public interfaces. It never relaxes a physical limit, never attaches objects and never changes contact parameters.
- `tasks/` and `init_state/` do not import any method, and the methods do not import each other.
- The file formats are in [base.contracts.learning](../../base/contracts/learning/README.md): reset set `ars.reset-set.v4` and RL task `ars.rl-task.v3`. Scripts in `tools/learning/` upgrade older files.
- Files of a concrete task belong in `examples/playground/<task>/`.

## Modules

| Path | Content |
|---|---|
| **`init_state/`** | |
| `reset_sets.py`, `family_sources.py`, `omnireset.py`, `trajectory_rows.py`, `grasps.py`, `perturbations.py` | Builder of reset sets and its families |
| `trajectories.py`, `events.py`, `recordings.py` | Read expert recordings and find grasps, releases and contacts |
| `backend_families.py`, `backend_rap.py`, `mujoco_reset_world.py` | Reset sets for tasks with their own backend |
| `journal.py`, `reset_pool.py`, `batched_rows.py`, `subsample.py` | Incremental files, parallel build, batched checks on the GPU, training subset |
| `samplers.py`, `start_success.py`, `time_limit.py`, `root_pose.py`, `motion_rsi.py` | Choice of the start row, time limit per row, random pose of fixed bodies |
| **`tasks/`** | |
| `goal/` | `RLEnv` for all tasks with a Goal, the default backend, rewards, statistics |
| `motion_tracking/` | Whole-body motion tracking |
| **Methods** | |
| `ppo/` | Training loop on rsl_rl, policy, stability guards, behaviour cloning start, MuJoCo-Warp capacity, evaluation |
| `mbrl/` | Model-based training of SuperMimic |
| `distill/` | Distillation of a state teacher into an image student |
| **Shared** | |
| `randomization.py`, `cameras.py`, `render_randomization/` | Randomised physics, batched camera images, randomised rendering |
| `eval_watch.py`, `tb_keys.py` | Evaluation process, names of the TensorBoard values |

## Usage

First build a reset set, then train on it. Training needs CUDA; the build also runs on the CPU.

```bash
# 1. Build the reset set
ars resets build task.json --spec resets-spec.json --device cpu --candidate <sha> [--workers N]
ars resets assemble RUN_DIR      # use the finished rows of a build that was killed

# 2. Train with PPO
ars train task.json --spec rl-spec.json --reset-set <run>/reset_set.json --device cuda:0 --candidate <sha> \
    [--worlds N] [--iterations N] [--resume model_<it>.pt] [--init-bc data.npz] [--eval-device cuda:1]

# 3. Evaluate checkpoints, in another process
python -m ars.app.learning.ppo.evaluate <run> --device cuda:1 [--once <run>/rsl_rl/model_<it>.pt]
```

- `task.json` is the scene with its Goal. Success comes only from the Goal.
- `rl-spec.json` holds actions, observations, reward, randomisation, sampler and method settings.
- The names of bodies, joints and actuators in the reset set must equal those of the scene; the first difference is reported.

Complete examples: [reset sets](../../../../examples/playground/reset-sets/README.md), [reach](../../../../examples/playground/rl-reach/README.md), [gear, rod and nut assembly](../../../../examples/playground/sgs-rl/README.md).

### Backends

`RLEnv` handles actions, resets, rewards, time limits and faults. A backend provides the simulated worlds:

| Backend | Physics |
|---|---|
| `FleetBackend` (default, used by `ars train`) | A compiled ARS scene with many worlds |
| [`FlexTieBackend`](../../../../examples/playground/cable-tie/backend.py) | Cable tie: flexible strap with a lock rule |
| [`ScrewBackend`](../../../../examples/playground/yam-screw/backend.py) | Screw: MuJoCo-Warp model with a rule for the thread |

A task with its own backend starts training from its script with `ppo.runner.train(..., backend_factory=f, capacity={'mode': 'fixed'})`. A backend without an ARS `Execution` cannot use `ee_delta` actions, `fixed_body_pose`, cameras, model randomisation or the capacity probe. See [how to add an RL task](../../../../docs/architecture/new-rl-task.md).

## Reset sets

A reset set is a table of start states. One row holds joints, velocities, controls and bodies. The build writes `reset_set.json`, `states.npz` and `report.json` with the number of accepted rows and the reasons for refusals.

```json
{"seed": 0, "settle_steps": 50, "attempts": 10,
 "families": {"trajectory": {"trajectories": ["expert-0.json"]}, "reaching": {"count": 256},
              "near_object": {"count": 256}, "grasp": {"count": 256}, "near_goal": {"count": 256}},
 "subsample": {"count": 4096, "seed": 0}}
```

`count` is the number of rows you ask for. The builder tries at most `count × attempts` times, so a family may have fewer. Default values are in `reset_sets.DEFAULTS` and `omnireset.DEFAULTS`.

| Family | Start states |
|---|---|
| `trajectory` | States along an expert recording |
| `trajectory_grasp` | The grasps of a recording, with small changes and really closed |
| `replay` | Random states of a replay file, at rest |
| `reaching` | Random TCP poses in the workspace |
| `grasp` | The object is grasped and lifted by contact and friction alone |
| `near_goal`, `held_over_goal` | A grasped object close to the Goal, or 5 to 15 cm above it |
| `near_object` | The gripper near a grasp of a resting object |
| `goal_dislodge` | An object pushed out of the Goal pose, then grasped |
| `grasp_anywhere`, `reach_anywhere` | Random poses of object and TCP, with and without a grasp |
| `held_carry` | Expert states with the object in the hand, moved to a random pose |

**Checks.** Every row at rest must pass these: penetration at most 1 mm; after `settle_steps` steps with the stored controls no body has moved more than 1 mm or turned more than 0.5°; the object is supported; the Goal is not yet true.

**Fixed bodies.** `fixed_body_pose` moves a fixed part, such as a task board, for each attempt. The offset is stored in the row and used again at the reset.

### Trajectory family

`{trajectories: [paths], stride_s: 0.2, require_success: true, state: "dynamic", events: {stride_s: 0.05}, perturb: null}`

- One row for every `stride_s` seconds up to the success, and every 0.05 s around grasps, releases and contacts. `tau` is the time divided by the time of success.
- `dynamic` keeps the velocities and the active command of the expert. The row must not diverge when the simulation continues from it. `rest` lets the state settle first.
- `perturb` adds recovery rows. Their distance from the expert state is a multiple (0.25 to 4) of the next movement of the expert.

### Build options

- `--workers N` gives the same bytes as a serial build.
- `--batch-device cuda:0` checks dynamic rows on the GPU. Rows near a limit may be judged differently than on the CPU.
- Rows are saved as the build goes on. After an interruption the set is `PARTIAL` but usable; `--resume RUN_DIR` builds the rest.
- On the CPU the same seed gives the same file. On CUDA rows differ slightly.
- `python -m ars.app.learning.init_state.subsample` makes a smaller, balanced set for training: all trajectory rows, and at most as many from all other families together.

## Environment

`RLEnv(task, rl, reset_set, *, worlds, device, cache, gamma, seed=0, use_cuda_graph=True, backend=None)`

**Actions.** All joints go through the same control stack as elsewhere in ARS. An action gives a joint target. The interpolation moves towards it with at most `speed_fraction` (default 0.2) of the maximum joint speed.

| `action.arm.mode` | Meaning of the action `a` in [−1, 1] |
|---|---|
| `absolute` (default) | `target = q_ref + scale × a`; `q_ref` is the arm position at the start, `scale` is 0.25 × joint range |
| `delta` | `last target + speed limit × policy period × a` |
| `ee_delta` | Small motion of the end effector in the base frame, solved by IK; default 0.02 m and 0.02/0.02/0.2 rad |

**Observations.** Fields are `joints.q`, `joints.qd`, `tcp.pose`, `prev_action`, `action.reference`, `goal.subjects`, `goal.error`, `goal.target`, `fixed_body.pose`, camera fields and fields of the backend. The actor may read only fields that a policy can have on a real robot, plus those listed as `privileged`.

**Reward.** `task.reward.kind` selects one:

- `sgs` (default): the fixed weights of SGS (arXiv 2610.12465, appendix A.3.2). Success +100, failure −1, and small penalties for the action, its change and the joint speed.
- `terms`: a table of weights. The defaults are progress 1, success 1, reach 0.1, time 0.01, abnormal 100.

**End of an episode**

- Success, if `terminate_on_success` is set.
- Abnormal: the simulation failed, a value is not finite, a body diverged, a contact is deeper than 3 mm, or a joint is faster than twice its declared limit.
- With `sgs` also: the object left the workspace.
- Timeout: 1.5 × the remaining time of the expert from this row plus 100 policy steps, at most `horizon_steps`.

A dropped object alone does not end an episode; `task.statistics` counts it. If a robot model declares no speed limits, `summary.json` says `velocity_limits_declared: false`.

**Start rows.** The sampler is `sgs`, which prefers rows with a changing success rate, or `uniform`. `exclude_start_success: N` leaves out rows where the Goal is true at the start or after N steps of holding still.

**Randomisation.** `task.randomization` can change gains, torque limits, friction, damping, armature, mass, centre of mass, gravity compensation, action delay and observation noise. Everything is off by default. `task.randomization.render` changes cameras, colours, textures, background, distractors, light, image and latency.

**Cameras.** `task.observation.cameras` adds `camera.<id>.rgb`, `.depth` and `.seg` as device tensors in `extras['observations']`. Depth is the ideal distance along the optical axis in metres. With `"depth_model": "sensor"` it is a simulated measurement, where 0 means invalid; `depth_ideal` still gives the ideal value to a teacher.

## PPO training

`ars train` calls `ppo.runner.train`. The defaults are in `DEFAULT_PPO`; `method.config` overrides them.

| Item | Default |
|---|---|
| Policy | Actor and critic [512, 256, 128, 64], elu. The standard deviation depends on the state, starts at 1.0 and stays in [0.001, 1.0] |
| Bounds loss | 1e-4 × Σ relu(\|mu\| − 1)², keeps the mean action in range |
| Algorithm | Learning rate adaptive in [1e-4, 1e-3], entropy 0.006, gamma 0.99, lambda 0.95, clip 0.2, 5 epochs × 4 minibatches, KL target 0.01 |
| Rollout | 32 steps per world; a checkpoint every 100 iterations |

- **Budget.** `method.budget` limits worlds, iterations and GPU hours. Without a number of iterations the training runs until you stop it (`SIGTERM` or Ctrl-C).
- **Capacity.** MuJoCo-Warp needs a fixed size for contacts and constraints. `--capacity auto` measures it at the start and enlarges it after an overflow; `grow` only enlarges it; `fixed` keeps it.
- **Start from an expert.** `--init-bc` first trains the actor on expert actions and then adds a term that fades out during PPO.
- **Resume.** `--resume` restores the full training state and checks it against `resume.json`.

| File of the run | Content |
|---|---|
| `inputs.json`, `rl_task.json` | Inputs and the checked RL task |
| `curves.jsonl` | One line per iteration: return, success, timeouts, reward terms, statistics per family |
| `rsl_rl/` | TensorBoard files and the networks `model_<it>.pt` |
| `eval/` | Results of the evaluation |
| `capacity.json`, `summary.json` | Capacity changes, final summary |

### Evaluation

Evaluation runs in its own process, on any device. `ars train` starts one only with `--eval-device`. It takes rows from the whole length of the expert recording and leaves out recovery rows and rows that succeed at the start. The policy uses its mean action; `--stoch` samples and `--action-noise σ` adds noise. `--record N` stores episodes for `ars video`. The JSON has the success rate and the reasons for the end for each part of the task.

## Motion tracking and model-based RL

`tasks/motion_tracking/` implements the whole-body tracking task of mjlab on ARS physics. `mbrl/` learns a world model and trains an actor-critic on imagined trajectories. Configuration and scripts are in [g1-tracking](../../../../examples/playground/g1-tracking). mjlab is not needed.

## Visual distillation

`distill/` trains a student that sees only camera images and its own joints from a teacher that sees the state. `sources.py` defines who acts: `bc` (the teacher), `dagger` (a mixture) or `opd` (the student). The student has one ResNet-18 per camera or a shared one. For an example see `examples/playground/sgs-rl/distill.py`.

## Tests

`python -m unittest tests.unit.test_reset_sets tests.unit.test_learning_rewards tests.unit.test_rl_contracts` covers the core without a GPU. `tests.integration.test_learning_train` needs CUDA and rsl_rl.

## Sources

`tasks/motion_tracking/` and `mbrl/` are ported from mjlab and SuperMimic under Apache-2.0; see [NOTICE](NOTICE).
