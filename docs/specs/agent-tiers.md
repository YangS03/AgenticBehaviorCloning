# Agent tiers

Every agent session in ARS has a tier. The tier decides which tools the agent sees and which fields of the results it can read. The server enforces this for every call; the agent cannot change its own tier.

| Tier | Id | Meant for | Can do |
|---|---|---|---|
| `build` | 1 | building scenes | All tools, including scene edits. Its shell can use the network |
| `privileged` | 2 | a teacher | Reads the complete simulation state and moves the robot. Cannot edit the scene, pause, step, change the speed or undo |
| `policy` | 3 | a student, or an agent under test | Controls the robot only within its [policy file](#policy-file) and sees only the robot state and the cameras named there |

Choose the tier when you start a session, in the panel, with `tier` in the start request or with `ARS_AGENT_TERMINAL_TIER`. Names and ids are both accepted. The default is `build`.

## Capability classes and tiers

Each tool belongs to one capability class, and a tier is a set of classes (`src/ars/base/contracts/agent/tags.py`). A parameter can need another class; a session without that class does not see the parameter.

| Class | Allows | build | privileged | policy |
|---|---|:---:|:---:|:---:|
| `robot-read` | State and data of the own robot | x | x | x |
| `robot-write` | Move the robot | x | x | through the policy only |
| `sim-start` | Start the simulation when it is paused | x | x | x |
| `view-designated` | Images and LiDAR scans of the sensors of the scene | x | x | listed sensors only |
| `scene-read` | Entities, poses, joints, frames | x | x | |
| `history-read` | History of operations | x | x | |
| `view-any` | Images from any viewpoint | x | x | |
| `plan` | Edit the step plan of the task | x | x | |
| `knowledge-read` | Search the knowledge tree | x | x | |
| `docs-read` | Read the guides of the workflow | x | x | |
| `explore-state` | Save and restore a state for exploration, outside trials | x | x | |
| `sim-time` | Pause, step, change the speed | x | | |
| `history-write` | Undo and redo | x | | |
| `nonrobot-write` | Move other entities | x | | |
| `scene-edit`, `asset-build` | Edit the scene and build objects | x | | |
| `scene-history` | Revisions and differences of the scene | x | | |
| `set-state` | Set joints and poses without physics, outside trials | x | | |
| `trial-mark` | Mark trials and attempts | x | | |
| `capability-read` | Search the capability tree | x | | |
| `route`, `leak-review` | Steps of the reconstruction workflow | x | | |

Some classes come from the role of a session, not from its tier: a teacher also has `peer`, a session started with delegation has `delegate`. [Agent tools](agent-tools.md) gives the class of each tool.

### Result fields

Every field of a result carries a tag, and each tier may read a fixed set of tags. The policy tier reads four of them:

| Tag | Content |
|---|---|
| `meta` | step, time, playback, status, general errors |
| `proprio` | joint positions, velocities, torques, controls and TCP pose of the own robot |
| `robot-spec` | joint names and limits, actuators, TCP names, the policy |
| `image-designated` | images and scans of the sensors of the scene |

The other tags (`structure`, `world`, `history`, `image-any`, `knowledge`, `capability`, `docs`, `debug`) are for tiers 1 and 2. A field that mixes levels gets the highest one. For example, `ars_state.joints` holds all robots and is tagged `world`, so a policy reads its own joints with `ars_robot_state`. Error texts are filtered too: a policy never sees names of other entities.

If you add a tool, declare its class and the tag of every field in `TOOL_TAGS` (`src/ars/front/agent_terminal/tools/core.py`). A field without a tag is removed for tiers 2 and 3, and the tests fail.

## Teacher and student sessions

ARS runs up to two sessions at the same time: one teacher (`privileged`) and one student (`policy`). Each one has its own process, event log, approvals and token budget.

| Tool of the teacher | Purpose |
|---|---|
| `ars_student_send` | Send a message; this starts a turn of the student |
| `ars_student_wait` | Wait until the turn ends |
| `ars_student_read` | Read messages, tool calls, results and images of the student |
| `ars_student_interrupt` | Stop the current turn |
| `ars_student_policy_write` | Write the policy of the student |

- The student holds the arm. Robot commands of the teacher are refused while a student session runs.
- The rights of the student come from its own tier and policy. The teacher cannot approve anything for the student, and the student cannot control the teacher.
- Neither of them can change how the simulation runs, except that both can start it when it is paused.
- A policy session without a policy file can start only while a teacher runs. It waits, without robot tools, until the teacher writes a policy. A new policy takes effect with the next turn of the student.

## Policy file

The file `ars.agent-policy.v1` says how a policy session may control the robot. Unknown fields are refused. Create one with:

```bash
ars agent policy init --scene scene.json --action-space eef --out policy.json
```

```json
{
  "schema": "ars.agent-policy.v1",
  "robot": "<instance>",
  "action_space": "eef",
  "eef": {"tcp": "default", "frame": "base", "mode": "delta", "max_translation_m": 0.02, "max_rotation_rad": 0.1,
          "workspace": {"min": [0.2, -0.4, 0.0], "max": [0.8, 0.4, 0.6]}},
  "joint": {"mode": "absolute", "max_delta_rad": 0.05},
  "gripper": {"actuators": "from-robot", "range": "from-robot"},
  "controller": {"kp": null, "kd": null},
  "wait_steps": 0,
  "cameras": [],
  "lidars": []
}
```

| Field | Meaning |
|---|---|
| `action_space` | `eef` (move the TCP) or `joint` |
| `eef.frame` | Frame of the motion: `base` (default), `world` or `tcp` |
| `eef.mode`, `joint.mode` | `delta` or `absolute` |
| `max_translation_m`, `max_rotation_rad`, `max_delta_rad` | Largest change in one action. No file can go above 0.05 m, 0.3 rad and 0.2 rad |
| `workspace` | Box for the TCP; `null` means no box |
| `controller` | Must stay `null`: the gains of the robot pack are used |
| `wait_steps` | Control steps to wait after an action before the state is read, if the simulation runs |
| `cameras` | Names of the cameras the session may use. An empty list allows all cameras of the scene |
| `lidars` | Names of the LiDARs, `<robot>_<binding>_<stream>`. An empty list allows none |
| `allow_robot_model` | The agent may read the model of its own robot (default `true`) |
| `goal_progress` | The agent is told the progress of the Goals (default `false`) |
| `max_duration_s` | Longest timed action in an evaluation (default 5, at most 60) |

The session then has `ars_policy_spec` (its rules and robot), `ars_robot_state`, `ars_act`, `ars_play` and `ars_camera_capture`. An action outside a limit is refused with the name of the limit; it is never cut silently. `ars_act` sets a target and does not advance the simulation. A policy session has no shell and no web search.

## Evaluation sessions

`ars eval run` puts an agent into the policy tier with the role `eval`. By default time stands still between two calls, so the agent can think as long as its budget allows. With `thinking_time` in the suite (or `--thinking-time`) the simulation runs on while the agent thinks, and the robot holds its last targets; see the [command line](../../src/ars/front/cli/README.md#sequential-evaluation-suites).

| Tool | In an evaluation |
|---|---|
| `ars_act_for` | One action with `duration_s`, a whole number of control steps. The distance is limited by the joint speeds and the duration, not by the step limits of the policy file. If the robot does not arrive in time, `warning` says which TCP or joint is late; the target stays and the next call continues |
| `ars_run_controller` | Runs a Python controller of the agent for `duration_s`. Targets are in the robot base frame |
| `ars_run_command` | Runs a bash command in a sandbox for calculations; see below |
| `ars_robot_state`, `ars_robot_model`, `ars_fk`, `ars_ik` | Own robot only. Results do not contain collisions with the scene |
| `ars_base_state` | Only if the base of the robot can move. Velocity of the mobile base in its own frame |
| `ars_watch`, `ars_camera_capture`, `ars_lidar_scan` | Own robot and allowed sensors only |
| `ars_enable_motors` | Only if the scene has the motor model on (`motor_model`): enables motors again after a fault. `ars_policy_spec` then gives the temperature limits, and `ars_robot_state` and timed actions name the motors that are limited or stopped. The agent sees only values that the real robot reports |
| `ars_finish`, `ars_give_up` | End the episode. ARS judges the Goal afterwards |

There are no tools to pause, reset, restore or place objects, and the agent does not see the verdict. A task file can carry the policy in its optional field `policy`.

### Several arms

Use `arms` instead of `robot` to control two or more arms:

```json
"arms": {
  "left":  {"robot": "ur10e_left"},
  "right": {"robot": "ur10e_right", "tcp": "default"}
}
```

- Each entry is one TCP of one robot instance. Two entries may use the same robot (a humanoid, for example); then `tcp` is required. If the robot pack does not say which hand belongs to a TCP, list the channels in `effectors`. Two entries cannot share an actuator.
- `ars_act_for` takes one target for each arm. All arms start and stop together, and an arm without a target holds still.
- `ars_robot_state`, `ars_fk` and `ars_ik` select an arm with `arm`.
- Joints that belong to no entry (legs, torso, head) keep their targets. Their positions are listed in `other_joints`.
- Only evaluation sessions accept `arms`.

### Sandbox for commands

`ars_run_command` sees only system libraries, basic text tools, Python with numpy, scipy and Pillow, and its workspace. It has no network, no GPU, no ARS code and no scene files. Limits: 120 s, 2 CPU cores, 2 GiB memory including files, 96 processes, a workspace of 256 MiB and 2000 files, 16000 characters of output. The simulation does not advance meanwhile. If the machine cannot provide this sandbox (it needs bubblewrap and a systemd user session), the tool is not offered.
