# ars.base.contracts.learning

Data contracts for reinforcement learning: reset sets, the RL task, the task backend protocol and randomization fields. The package validates and fingerprints; it imports no engine. The implementation is [ars.app.learning](../../../app/learning/README.md).

| File | Content |
|---|---|
| [backend.py](backend.py) | `Backend` protocol and `Actuation`: what a task simulation gives the shared RL environment |
| [reset_set.py](reset_set.py) | `ars.reset-set.v4`: a fixed set of initial states of one task |
| [rl_task.py](rl_task.py) | `ars.rl-task.v3`: task, start states and method of one training run |
| [randomization.py](randomization.py) | `task.randomization`: model parameters, observation and action errors per world |
| [render_randomization.py](render_randomization.py) | `task.randomization.render`: randomized training camera images |

Only the current versions are read. `tools/learning/migrate_reset_set.py` and `tools/learning/migrate_rl_task.py` upgrade older documents.

## Backend (`backend.py`)

A backend supplies the worlds of the shared environment `RLEnv`. The shared layer handles actions, reset sampling, rewards, time limits, faults and statistics. The backend steps, writes reset rows, and gives state views, health flags and the task goal. All tensors stay on the backend's device and no step waits for the host.

- Required: `worlds`, `device`, `columns`, `control_hz`, `program`; `layout()`, `actuation(robot, tcp, speed_fraction)`, `step(control_steps)`, `write_rows(rows, worlds=|mask=)`, `view()`, `health()`, `goal(view, time_s)`, `potential(view)`, `reset_goal(worlds)`, `capacity()`, `close()`.
- Optional: `execution` (the ARS execution; needed for ee_delta, fixed_body_pose, cameras, model randomization and the capacity probe), `fields()` (observation fields of the task), `extra_faults(view)` (faults only the backend sees), `candidates(view)` + `confirm(worlds)` with `confirm_slots` and `confirm_every` (delayed success confirmation; give both or neither).
- Default: `FleetBackend` in `app/learning/tasks/goal/backend.py`. For your own backend see [ars.app.learning](../../../app/learning/README.md).

## Reset set (`reset_set.py`, `ars.reset-set.v4`)

One record is a snapshot of one world (an element of `WorldExecution.snapshots()`). Records are stored by column, so a reset on the device takes a row.

- `COLUMNS`: body_q x7, body_qd x6, joint_q, joint_qd, ctrl. `state_row(snapshot, layout)` flattens a snapshot; ctrl comes from `model_robots[*].inputs` in actuator order.
- `StateLayout(bodies, coords, dofs, actuators, names=None)`: widths per world (`width(column)`, `row_width`) and names. `names{bodies, joints[[name, joint_q width, joint_qd width]], actuators}` follow the column order.
- `layout.names` is the identity of a row. `layout_difference(set, simulation)` reports the first missing, extra, reordered or resized entry (an empty string means equal). `scene_sha256` is only a source record, so a change of appearance does not invalidate a set.
- Manifest fields: `schema`, `scene_sha256`, `task_sha256` (or null), `seed`, `layout`, `families`, `validation`, `states`, `index`, `rejections`.
  - `families`: keys from `FAMILIES` (replay, reaching, near_object, grasp, near_goal, held_over_goal, trajectory, trajectory_grasp, goal_dislodge, grasp_anywhere, reach_anywhere, held_carry), values `{count, params?}`. The number of rows of each family must equal its count.
  - `validation{max_initial_penetration_m, settle_steps, finite}`.
  - `states{path, sha256, count}` names an npz with one float32 array per column, shape `(count, layout.width(column))`; row i belongs to `index[i]`. Optional: `control_state` (count, channels, 6) with `control_channels`, the interpolation state of dynamic rows, and extra columns of the backend.
  - `index[i] = {id, family, state, provenance}`. `state` is `rest` (zero velocity) or `dynamic` (velocity and ctrl are restored). Actuator activation is not a column; the reset sets it from ctrl.
  - Rows from an expert trajectory record `tau` in [0, 1] (time / success time) and `trajectory_id`; recovery rows also `rung` > 0 and `eps`.
- `validate_reset_set` returns a normalized copy; `reset_set_sha256` is its fingerprint.
- To upgrade: `migrate_reset_set.py --names-from <task.json or .mjb/.xml> [--out DIR]`. The hash of the set changes, so update the RL tasks that refer to it.

## RL task (`rl_task.py`, `ars.rl-task.v3`)

**`task`**
- `definition`: an ars.task.v1/v2 document; only its goal defines success. `dr_spec` (sha or null), `horizon_steps`, `decimation` (default 1).
- `action`: `ars.agent-policy.v1` (see [contracts/agent](../agent/README.md)), shared by training, the simulated student and the real robot.
  - `joint` defaults to `DEFAULT_JOINT`: `absolute`; with `scale` null it uses `range_fraction` 0.25 of the joint range. Optional `speed_fraction` in (0, 1] (default 0.2).
  - Optional `arm={mode: "ee_delta", scale: [dx,dy,dz,rx,ry,rz]}`: default `DEFAULT_EE_SCALE` (0.02 five times, then 0.2); at most 0.05 m and 0.3 rad. `joint.scale` must then be empty.
  - `gripper` has only `actuators` and `range`.
- `observation{actor, critic}`: each side is `{tags, fields, history (default 1)}`. The actor may use `POLICY_TAGS` (proprio, robot-spec, image-designated) and `privileged`; the critic may use all `TAGS`. No field is added automatically. Optional `cameras` (ars.camera-rig.v1 rows, with optional `size`).
- `reward{kind, terms, abnormal, fault}`:
  - `kind: "sgs"` (default): equation 5 in appendix A.3.2 of SGS (arXiv 2610.12465) with fixed weights. It accepts only `kind`, `abnormal` and `fault`. Success +100, failure -1, minus 1e-5 C(|a|^2) + 1e-4 C(|a - a_prev|^2) + 1e-4 C(|qd_arm|^2), with C(x) = min(x, 1e4) and a the raw policy output.
  - `kind: "terms"`: a weight table with the keys `REWARD_TERMS`; defaults `DEFAULT_REWARD`: progress 1, success 1, reach 0.1, time 0.01, abnormal 100, others 0. Weights are not negative. `terms` without `kind: "terms"` is refused. progress needs intervals and tolerances wider than zero; `time * ceil(horizon_steps / decimation) < abnormal` must hold.
  - `abnormal{joint_vel_factor, workspace, workspace_margin_m}` (defaults 2, null, 0.25): with `sgs`, a target object that leaves the workspace ends the episode as a failure; with `terms` it is only counted. `fault` is abnormal or truncate.
- `randomization` (optional), see below.

**`init_state`**
- `reset_set`: the sha of the reset set.
- `sampler`: `{kind: "sgs", H, t, kappa, eps, T}` (default `DEFAULT_SAMPLER`: H 100, t 0.5, kappa 1, eps 1e-4, T 2) or `{kind: "uniform"}`.
- `exclude_start_success` (optional, N policy steps): skip rows where the goal already holds, or holds within N steps.
- `fixed_body_pose` (optional): random pose of fixed body groups per episode; entries `{bodies, carry, pivot_m, x_m, y_m, yaw_deg}`.

**`method`**
- `kind`: one of `METHODS` (`ppo`). `budget{iterations, gpu_hours, worlds}`: null or missing means no limit. `config`: overrides of the method, checked by `app.learning.ppo.runner`.

`validate_rl_task` returns a normalized copy; `rl_task_sha256` is its fingerprint.

## Randomization (`randomization.py`, `task.randomization`)

Parameter errors per world, all off by default. A range is `[low, high]` or `{name: [low, high]}`; names not listed use 1.

| Group | Fields |
|---|---|
| `robot` | `gravity_comp_scale{joint}` (1 is exact), `joint_friction_scale` / `joint_damping_scale` / `joint_armature_scale` (per dof), `kp_scale` / `kd_scale` / `force_limit_scale` (per actuator), `link_mass_scale` (per body), `link_com_m` (radius of the offset), `payload{body, mass_kg}` (extra mass that gravity compensation does not know) |
| `objects` | `mass_scale`, `friction_scale`, `shape_friction[{shapes: regex, mu}]` (one friction per group and world; put both sides of a mating pair in one group) |
| `observation` | `joint_position_offset_rad{joint}` (encoder zero offset), `joint_position_lsb_rad` (quantization), `noise{field: standard deviation}`; actor only |
| `action` | `delay_control_steps[low, high]` (less than decimation), `redraw`: `episode` (default) or `step` |

`task.randomization.render` changes the training images per world; the default is the nominal image. Groups (`GROUPS`): `cameras` (mount jitter, or whole poses from `look_at` with `keep_in_view`, `keep_out`, `occlusion`), `colors`, `textures`, `background`, `distractors`, `lighting`, `image`, `latency`. Shapes are selected by label with `fnmatch`. The module docstring explains each field.

Tests: [`tests/unit/test_rl_contracts.py`](../../../../../tests/unit/test_rl_contracts.py), `tests/unit/test_render_randomization.py`
