# ars.front.cli

This package is the command line of ARS, `ars` (or `python -m ars`). It parses the arguments and calls the package that does the work. The [subcommands](#subcommands) are listed below; `ars <command> --help` shows the arguments.

## Modules

| File | Content |
|---|---|
| `main.py` | Definition of the subcommands. Physics is imported only when a command needs it |
| `robots.py` | `ars robots ...` |
| `dev.py`, `structure.py` | `ars dev ...`: diagnosis, layer checks, smoke test, prewarm |
| `eval_*.py` | `ars eval run`: suites, one process per episode, agent adapters, receipts, replay |
| `control_probe.py`, `settle_start.py`, `stability_watch.py` | Internal commands that ARS starts itself |

`ars tree`, `ars knowledge`, `ars docs`, `ars checkpoint`, `ars render-final`, `ars render-stills`, `ars render-view` and `ars eval run` start fast because they do not import physics first.

## Video from an action file

One command runs an action file on a scene and renders a video:

```bash
./tools/scripts_linux/ars.sh --gpu auto video --scene <scene or task.json> --actions <actions.json> --out <dir>/demo.mp4 \
    [--renderer nyx_fast|nyx_reference|ovrtx_fast|auto] [--camera overview|<camera id>] [--still <seconds>]
```

- The action file is a list of commands (`ars.command.v1`, for example `examples/soft-goods/deformables/towel/fold-commands.json`) or a provider of `ars eval` (`{"kind": "idle" | "constant", ...}`; `--scene` must then be a task).
- The default renderer is `nyx_fast`, the default device `cuda:0` (`cpu` without a CUDA device). Without `--camera` the video shows the overview and all scene cameras.
- The run directory `runs/video-actions/<id>/` keeps the recording. Render it again with `ars video <run directory>` and another camera or renderer.
- If a command fails, the video shows the part before the failure, `status` is `FAIL` and the exit code is 1.
- Add `--eager` for scenes that cannot use a CUDA graph, and `--allow-ik-objectives` for scenes with their own Python code.
- Episodes of the editor or of an agent already have a recording; use `ars video <run directory>` directly.

## Sequential evaluation suites

Run `ars eval run suite.json --output results` with a new output directory.
Paths in a suite resolve relative to the suite file. Entries run in file order,
one seed at a time, with each repeat in a fresh environment and agent session.

```json
{
  "schema": "ars.eval-suite.v1",
  "input_token_cap": 40000000,
  "agent": {
    "adapter": "codex", "model": "your-model", "effort": "medium",
    "budgets": {"wall_s": 1200, "tool_calls": 250, "tokens": 15000}
  },
  "environments": [
    {"id": "reach", "scene": "reach/scene.json", "task": "reach/task.json",
     "seeds": [0], "repeats": 1, "replay": "reach/calls.json"}
  ]
}
```

Use `bundle` for a sealed scene. Add `task` if the seal has no embedded task, or supply `scene` and `task`. Set `device` per environment when the recording has no device. Omitting
`seeds` uses the environment default. The default repeat count is one. The
token budget counts model output tokens, following the trial driver. The Codex
adapter uses the configured account, or the API of the host with `ARS_AGENT_TERMINAL_CODEX_BACKEND=api`. Without a Codex CLI the command stops before the first environment and says how to set it up ([SETUP](../../../../SETUP.md), section 4.6); `--plumbing-only` and `--dry-run` need none. The optional suite input cap includes cached input and stops the suite on the first reported usage update that reaches the remaining allowance. Accounting is reported by the model after inference. The wall limit covers solving and final rendering. It starts when the simulation and the cameras are ready: the first run on a machine compiles the physics (about a minute) and, with OVRTX, the renderer (several minutes). The command prints the case, the path of the simulation log, the moment the limit starts, and at the end the table of `summary.md`. Keep credentials outside the suite.

Use `--plumbing-only` to reset, inspect the specification, render designated cameras, evaluate, send a zero-displacement policy action, checkpoint, restore and close. The goal statuses must agree one control step after the checkpoint and one step after the restore. No task is attempted: the verdict of each environment is `setup_ok` or `setup_failed` (never `success`), `adapter` is `none`, and `summary.md` says so above its table and names the stage at which a check failed (`plumbing` in `result.json`). The exit code is 0 when every check passed.

For `--dry-run`, set `replay` to a samples NPZ with contiguous steps from reset. When the NPZ holds its applied control stream (episodes recorded by a TaskEnv trial, `ars.control-stream.v1`), the runner re-issues that stream through the control stack of the branch worker (`app.evaluation.control_replay`, no policy endpoint; `replay_mode: control_stream`) and reads the verdict when it ends. Otherwise, with per-robot actuator inputs, the runner submits freshly recorded absolute TCP goals when present at every tick, otherwise absolute joint targets, together with the recorded end-effector channels through the policy endpoint and advances once per recorded control step. A missing stream is reported as `replay_unavailable`. You can also replay a JSON array of recorded policy calls, each with
`tool` and `arguments`.
The runner counts each of these calls as one control tick. A replay ends with a finish declaration.
Each case writes a private receipt, video (drawn on the CPU by `newton_warp` where there is no CUDA device), `tools.jsonl` and `transcript.jsonl`. The transcript holds every call in full: arguments, the controller file as it ran, the shell command, exit code and output, and the result with images replaced by their size. The agent uses a separate temporary workspace and cannot read these files.

`--camera-renderer <id|auto>`, or `"camera_renderer"` at the top of the suite, chooses the renderer of the agent's cameras: `auto`, `newton_warp`, `nyx_fast`, `nyx_reference`, `ovrtx_fast` or `ovrtx_reference`. The order is flag, suite, scene, then `auto`: OVRTX where it is installed and the GPU has the memory, else Nyx, else `newton_warp`, and never OVRTX for a scene with changing textures (ink, screens, stains). `result.json` (`camera_renderer`) and `summary.md` name the renderer that drew and why it was not the requested one. OVRTX compiles shaders on its first use on a machine, before the wall limit starts; `ars dev prewarm --ovrtx` does it in advance.

`--thinking-time <mode>`, or `"thinking_time"` at the top of the suite, lets the simulation go on while the agent thinks. The flag wins over the suite.

| Mode | Simulated before each call |
| --- | --- |
| `off` (default) | nothing: the clock stands still between two calls |
| `wall`, `wall:<factor>` | the measured time since the last answer, times the factor |
| `tokens:<seconds>` | this many seconds per 1000 output tokens of the model, one call late, plus the time of shell commands |

With `tokens`, the thinking time does not depend on how fast the model's service answers, but it is simulated one call late: Codex reports the tokens of a response only after that response's calls were answered. They are therefore simulated before the first call of the next response, and those of the last response, which ends the episode, are never simulated. `result.json` says so in a note and gives the tokens simulated.

Choosing a mode:

- To compare agents, use `tokens`: with `wall`, the load of the model's service and of the machine changes the result. Use `wall` for demonstrations of an agent working in real time.
- Compare only runs of the same mode and the same value. The scores of `off`, `wall` and `tokens`, or of two factors, are different measurements.
- A scene that runs slower than real time needs a larger wall limit (`wall_s` of the budgets) with `wall`: the thinking time is spent twice, once while the agent thinks and again, longer, while the simulation catches up. With real-time factor r, thinking for T seconds takes about T (1 + 1/r). `tokens` needs time to catch up too.

The robot holds its last targets meanwhile. The time passes in whole control ticks before the call is carried out, `ars_finish` included, so states and images show the world after it. It is recorded and judged like an action, and appears in the video, but only the agent's own actions use the task's step budget. The run's wall limit bounds the thinking. A replay (`ars exec replay`, a case's `replay`) does not know which steps were waiting, so the task's step budget can end it early. Shell commands count as well. Rendering, answering and the catching up itself do not count, nor does the time before the first call. With `wall`, a slow or retried API request counts as thinking. The agent is told about it in its instructions and in `ars_policy_spec`. If a scene runs slower than real time and catching up takes over 10 minutes, the call is not carried out: its answer asks to send it again, and the rest is simulated first. `result.json` (`thinking_time`) gives the mode, the simulated seconds, the waiting steps, the action steps and the number of gaps, and `tools.jsonl` the share of each call.

### Eval agent tools

The headless solver uses tier 3 with the eval role. Its Linux catalogue with a configured robot is
`ars_act_for`, `ars_run_controller`, `ars_robot_state`, `ars_base_state`, `ars_watch`, `ars_lidar_scan`,
`ars_camera_capture`, `ars_fk`, `ars_ik`, `ars_policy_spec`, `ars_robot_model`, `ars_run_command` (a shell in
the private workspace), `ars_finish` and `ars_give_up`. `ars_lidar_scan` appears only when the policy names LiDARs, `ars_base_state` only for a robot whose base is not fixed.
A policy with `arms` drives several robots or TCP frames in one session.
A policy can disable `ars_robot_model`.

Both motion tools require `duration_s` in whole control ticks. The default maximum is 5 seconds.
A policy can set `max_duration_s` up to 60 seconds. Targets use the policy robot and its existing action space.
The robot keeps its target between calls. A limited action returns a warning and final proprioception.
Base state contains body-frame linear velocity in m/s and angular velocity in rad/s. Act and IK omit scene collisions.

A declaration ends the attempt. The runner evaluates recorded samples privately. A turn without a declaration continues with remaining budgets.
Agent controls cannot reset a trial or place objects. Below build tier, controller execution requires the existing Linux namespace and seccomp sandbox.

## Subcommands

| Subcommand | Purpose | Owner |
|---|---|---|
| `run` / `record` / `commands` / `worker` / `request` / `frame` / `read` | Explicit configured runs and recording, command scripts, standalone workers, frames and GPU-free state reads | [app.runtime](../../app/runtime/README.md), [base.records](../../base/records/README.md) |
| `video` / `inspect` / `render-view` | Render recordings to H.264 (`--actions` first runs an action file on the scene, then renders), segmentation field-of-view measurement, quick single-view/section renders | [app.runtime](../../app/runtime/README.md), [world.render](../../world/render/README.md) |
| `checkpoint` | Inspect, verify, compare, prune and export `checkpoints/` directories | [base.records](../../base/records/README.md) |
| `editor` | Start the local Three.js editor and its worker | [front.editor](../../front/editor/README.md) |
| `eval` / `eval run` / `exec replay` | Evaluation with an explicit action provider (process pool or Fleet); agent evaluation from a suite file; replay recorded episode receipts | [app.evaluation](../../app/evaluation/README.md) |
| `trajectories export` / `resets build\|assemble` / `train` | Export expert trajectories; build RL reset sets (`ars.reset-set.v4`); PPO training (`ars.rl-task.v3`) | [app.learning](../../app/learning/README.md) |
| `robots …` | Robot pack management and import, part composition and supports, catalog/thumbnails, `playtest`, offline IK tracking `ik-track` | [world.robots](../../world/robots/README.md) |
| `assets check\|drop-check\|drop-probe\|pack` | Build-mode asset contract checks, drop-stability checks, sphere probes and packaging | [world.assets](../../world/assets/README.md), [app.evaluation](../../app/evaluation/README.md) |
| `inputs check\|derive\|diff\|withhold-robot` | Validate, derive and compare pipeline input directories | [agent_workflows](../../../../docs/architecture/agent-workflows/README.md) |
| `pipeline run` / `profile show\|diff` / `render-final` / `replay` | Unattended reconstruction and delivery pipeline, timing profiles, final-video re-render of sealed scenes, reference-recording replay | [agent_workflows](../../../../docs/architecture/agent-workflows/README.md) |
| `real2sim compare\|iterate` | Explicit image comparison and revision iteration | [recon](../../../../docs/architecture/agent-workflows/recon.md) |
| `agent rollout` / `agent export` / `agent policy init` | Teacher/student rollouts on sealed scenes; export session records; generate tier-3 policy files | [teacher_student](../../agent_workflows_verified/flows/teacher_student/README.md), [front.agent_terminal](../../front/agent_terminal/README.md) |
| `knowledge` / `tree` / `docs where` | Query and maintain the knowledge tree and capability tree (`ars.ktree.v2`), and locate tool/feature docs | [knowledge](../../agent_workflows_verified/knowledge/README.md) |
| `scene seal` / `recon pack\|unpack` / `exec pack` / `project pack\|unpack\|verify\|migrate` | Operations on the three project files and the content-addressed `ProjectStore` | [base.project](../../base/project/README.md) |
| `dev doctor\|check\|verify\|smoke\|prewarm\|new` | Environment diagnosis, layering/structure-ratchet/line-ending checks, lock verification, smoke tests and kernel/OVRTX prewarming | [front.cli](README.md) |

## Tests

`python -m unittest tests.unit.test_cli tests.unit.test_action_video`
