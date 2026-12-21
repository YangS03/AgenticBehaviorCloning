# ars.base.tasks

Parses an explicit `ars.task.v1/v2` JSON into an immutable Task and Goal, checks the hash of the scene file, and evaluates the Goal. It runs no physics, stores no results, does not scan for tasks and runs no Python factories.

## Usage

```python
from ars.base.tasks.definition import load_task
task = load_task(path)        # Task; scene is relative to the task file, scene_sha256 is checked against the file bytes
episode = task.episode(0)     # {episode_id, seed, instruction}
```

Single-environment evaluation, process pools, batched worlds and RL (app.evaluation, app.learning) all use the same task definition.

## Modules

| Module | Content |
|---|---|
| [definition.py](definition.py) | `load_task`, `Task`, `Budgets` and field tags; plans and task cards share the [Goal contract](../contracts/scene/goal.py) |
| [goals.py](goals.py) | `GoalEvaluator` evaluates a Goal on published snapshots and holds the once/always latches and hold_for timers of one episode; `finish` gives the reason why an episode ended; `goal_moments` finds when each subgoal held |
| [particle_goals.py](particle_goals.py) | Measurements of particle sets on host snapshots |
| [measures.py](measures.py) | Measurements of cuts and pieces, contact force, indentation, rods and cables, regions (`MEASURES`, `measure`) |
| [python_goal.py](python_goal.py) | The `python` leaf: source check `validate`, limited evaluation `python_check` |

## Goal

A Goal is a tree: leaves measure, combinations join them.

- **Combinations:** all, any, at_least, sequence, once, hold_for, always, and during (a condition that must hold only from the first "start" until "end").
- **Poses and joints:** body_axis, joint, object_joint, object_joint_velocity, object_state, object_link_axis, relative_pose, body_speed.
- **Particles and fluids:** particle_set_axis, particle_set_distance, beanbag_shape, liquid_volume, particle_load, surface_pattern.
- **Surfaces and writing:** surface_clean, surface_polished, surface_canvas, display_text, button_sequence, stitch.
- **Cutting:** piece_count, piece_volume, piece_length, cut_angle, piece_extent, piece_aspect, piece_face_angle.
- **Contact:** contact_force, contact_time, contact_patch_area, indentation. Trials record solved contacts only if the Goal needs them.
- **Rods, cables, sheets:** rod_path, rod_end, rod_route, rod_twist, film_state, crease_angle, fold_line_error, fold_alignment, sheet_layers, sheet_flatness, sheet_outline.
- **Regions:** point_in_region (a point on a body, such as a spoon bowl), particles_in_region, bodies_in_region, pieces_in_region, mixing_index.
- **Temperature:** temperature of a thermal node.
- **`python`:** a small pure function `check(s)` for a plain condition that no built-in leaf expresses, with one sentence that states the condition and one that says why it is obvious. The syntax is checked against an allow list, evaluation has a step and time budget, and determinism is checked.

Examples:

| Goal | Holds when |
|---|---|
| `{"kind":"surface_clean","surface":"panel","region":"edge","threshold":0.1}` | At most 10 % of the stain in the region is left; without region the whole surface counts |
| `{"kind":"surface_polished","surface":"panel","region":"marked","gloss":0.8,"fraction":0.9}` | At least 90 % of the area has a gloss of at least 0.8 (0 = unpolished, 1 = polished); the surface must declare `polish` |
| `{"kind":"piece_count","subject":"<cuttable>","lower":2,"upper":2}` | The cuttable object or cable is in two pieces |
| `{"kind":"piece_volume","subject":"<cuttable>/<piece>","lower":a}` | The piece has at least volume a (m^3) |
| `{"kind":"piece_length","subject":"<cable>","lower":0.19,"upper":0.21}` | Every piece has a rest length in the range (m); `"<cable>/<piece>"` looks at one piece. "Cut into 3 pieces of 20 cm +- 1 cm" is `all` of this and `piece_count` 3..3 |
| `{"kind":"liquid_volume","subject":"water","container":"rig/receiver","lower":96,"upper":1000}` | The volume in the container (mL, active particles x spacing^3) is in the range. container is a filled container or a name in `particle_options.containers` |
| `{"kind":"surface_pattern","subject":"latte","metric":"heart_iou","lower":0.6,"upper":1.0}` | The metric of the 2D liquid surface is in the range |
| `{"kind":"display_text","subject":"screen","text":"ABC"}` | The key display (scene `writing.displays`) shows exactly ABC; the reward is the common prefix divided by the longer length |
| `{"kind":"particle_load","subject":"rig/pan","lower":1.0,"upper":1.5}` | Particles pressed on the body with this downward force (N) in the last control step; needs `particle_options.coupling` = `two_way` |

`container` of `liquid_volume` can also be:
- with an emitter: `"@emitted"` (total outflow) or `"@target"` (total that entered the target box, each particle once)
- `"spilled"` or `"in_flight"`
- with a particle life cycle: `"@active"`, `"@emitted"`, `"@absorbed"`, `"@absorbed_stain"`, `"@absorbed:<body>"`, `"@drained"`, `"@evaporated"` or the name of a sink

### Outcome goals

State only the limits that the task needs. Named containers bring their own geometry. Wrap a goal in `hold_for` when the final state must be stable.

| Goal | Typical tasks |
|---|---|
| `any` | Hang the key on any hook, put the parcel in any empty locker |
| `at_least` | Close at least some of the clips, shelve most of the books, wipe a given part of a dirty panel |
| `sequence` | Open the drawer, put something in, close it; unlock before turning the handle. Add `strict` if a later step may already hold at the start; then the wrong order does not count |
| `body_speed` | At rest after placing, or no speeding while carrying. Put it in `hold_for` with the place condition, so a body that only passes the goal does not count |
| `bodies_in_region` | Throw scraps in the bin, put tools back in the drawer |
| `pieces_in_region` | Put trimmed pieces in the bin, plate fruit, put cut roots in the pot |
| `contact_time` | Stirring, wiping or brushing: use `min_speed` to require motion; leave it out for static pressing |
| `mixing_index` | Mix groups of beads or grains, spread marked dough, toss cut fruit |

Fields and replay limits are in the [interface](INTERFACES.md#outcome-goals); runnable examples are in [test_goal_gaps.py](../../../../tests/unit/test_goal_gaps.py).

## Randomised start state (start_state)

A task may declare `start_state`. Each episode then draws small changes of the scene's start state from its episode seed. The same seed always gives the same start, on CPU and CUDA.

```json
"start_state": {
  "objects": [{"bodies": ["cup"], "x_m": [-0.03, 0.03], "y_m": [-0.03, 0.03], "yaw_deg": [-20, 20]}],
  "joints": [{"joint": "drawer/slide", "offset": [0.0, 0.05]}],
  "attempts": 16, "settle_steps": 50
}
```

- `objects`: a group of free bodies moves together (m) and turns about the vertical axis (degrees, about `pivot_m`; default is the origin of the first body). A missing range is 0; at least one must not be zero. Fixed bodies and bodies with a root joint cannot move.
- `joints`: adds an offset to a slide or hinge joint of an object (not of a robot). The result must be within the joint limits. Choose joints without a drive.
- Drawing: number n of attempt k is the top 53 bits of SHA-256("ars.start-state.v1:<seed>:<k>:<n>") divided by 2^53. Every range uses one number, so changing one range does not change the others.
- Checks: no collision pair may penetrate more than 1 mm, and after `settle_steps` steps no free object may move more than 1 mm or turn more than 0.5 degrees, both relative to the nominal start. A failed draw is repeated with k+1. If all fail, the nominal start is used and `fallback` is recorded.
- Use: `TaskEnv.reset(seed)` puts `{spec, seed}` in the `reset` command, so a replay of the command log gives the same start. The record is visible to the owner only: `env.start_state`, `episode-N-start.json` in the evaluation folder and `start_state` in `result.json` of `ars eval`. A policy sees the result only through its sensors.

## Task v2

- v2 extends v1 with text, plan_id, scene_file_id, roles, budgets and policy. A v2 task ends as soon as it succeeds.
- `Task.to_dict()` and `Goal.to_dict()` return JSON that can be read again.
- The task name is required; the error for an invalid identifier shows name and value.

Fields, defaults, budgets and tags are in [INTERFACES](INTERFACES.md).

Tests: [`test_goal_forms.py`](../../../../tests/unit/test_goal_forms.py), [`test_goal_online.py`](../../../../tests/unit/test_goal_online.py), [`test_goal_gaps.py`](../../../../tests/unit/test_goal_gaps.py), [`test_start_state.py`](../../../../tests/unit/test_start_state.py)
