# Agent workflows: how to run them

`agent_workflows_verified` holds every workflow that an agent drives: reconstruction (human2sim, real2sim),
teacher/student collection on a sealed scene, and growth of the knowledge tree. It only orchestrates agent sessions,
trials, checks and artifacts. Physics and rendering run in [app/runtime](../../../src/ars/app/runtime/README.md) and
`world/`. The agent terminal and all `ars_*` tools are in
[front/agent_terminal](../../../src/ars/front/agent_terminal/README.md); [agent tools](../../specs/agent-tools.md)
describes each tool.

More: [reconstruction](recon.md) · [interfaces](interfaces.md) · [seal contract](seal.md) ·
[package README](../../../src/ars/agent_workflows_verified/README.md)

## Commands

Run the commands in an ARS checkout (`pipeline` checks this with `git rev-parse`). `ars` is `python -m ars`.

### Reconstruction pipeline

```
ars pipeline run --input IN --run-dir RUN [--mode full|scene] [--stages recon,seal,...] [--episodes N]
                 [--gpu N] [--renderer-preference auto|ovrtx|nyx] [--budget-file B.json]
                 [--agent-proxy URL] [--reseal] [--keep-intermediate]
                 [--keep-checkpoints none|referenced|all] [--session-blobs]
```

`--out` is an alias of `--run-dir`. The input directory decides the profile. A first line `profile: <id>` in `task.md`
can name one, but only among those the input allows; any other name is ignored with a warning. "Robot line" below means
a line of `task.md` that starts with `Robot:`, `Robots:` or the Chinese equivalent.

| Profile | Workflow | Input directory | Stages it can run (default: recon, seal) |
|---|---|---|---|
| `video-human-single` | human2sim | first line `profile: video-human-single` and a video (`.mp4/.mov/.mkv`); robot line optional. One scene worker; uses the knowledge tree | recon, seal, episodes, assemble (review is `skipped`) |
| `video-human-multi` | human2sim | the same with `profile: video-human-multi`. Several region builders and a finisher; uses the knowledge tree | the same |
| `video-replay` | real2sim | `recording.json` at the root (converters for DROID and LeRobot: `examples/converters/real2sim-inputs`) | recon, seal |
| `video-replay-compose` | real2sim | a recording and a video whose robot is not in the library, so the agent composes it; or named with `profile:` | recon, seal |
| `video-replay-tree`, `video-replay-compose-tree`, `video-task-tree` | real2sim | as the profile without `-tree`, plus a first line `profile: <id>`; uses the knowledge tree | as the base profile |
| `video-task` | real2sim | a video (or images without a scan) and a robot line | all five |
| `video-scene` | real2sim | a video, no robot line | recon, seal |
| `scan-scene` | real2sim | `cameras.json` (root or one level down) with `source_scan_mesh`, no robot line. When there is a video too, the agent chooses between video-scene and scan-scene with `ars_route_select`; `profile: scan-scene` also works | recon, seal |
| `scan-task` | real2sim | reserved; never selected | none |

`video-human` is the base profile of human2sim and cannot be used directly. `ars inputs` and `pipeline clips` of the
video pipeline write `video-human-single` input directories.

The stages run in the order `recon → seal → episodes → review → assemble`. A run ends after `seal` unless `--stages` asks for
more; `ars agent rollout` collects episodes in a sealed scene later:

- `recon`: the agent reconstructs the scene and runs trials; the stage succeeds when the scene passes the seal check.
  `--mode scene` (human2sim only) runs no trial.
- `seal`: runs `ars scene seal` and writes `scene.arsscene`, and beside it `task.json` if the task has a Goal; give this file to
  `ars agent rollout --task`. The run prints both paths at its end. With `--mode scene` it also writes `scene/`, `renders/` and
  `scene-seal.json`, and tasks can be added to that scene later.
- `episodes`: teacher/student collection, one directory per episode.
- `review` (real2sim only): an agent marks the teacher's interventions.
- `assemble`: packs the episodes into `run.arsexec`.

Options:

- `--stages`: a non-empty prefix of the order above; `review` may be left out (default: `recon,seal`). With `--stages recon` the scene is not sealed and
  `summary.json` has `state: partial`; `state_reason` names the stages that did not run or finish, and why.
- `--mode` (human2sim): `full` (default) does scene, task, plan and trials; `scene` seals the scene after its reconstruction.
- `--renderer-preference`: the default renderer of this run. Without it the setting of the host applies, else `auto`: OVRTX when it
  is installed and supports the scene.
- **Resume**: run the same command with the same `--run-dir`. Succeeded stages and episodes are reused; an episode that did not succeed is
  collected again. When the agent
  transport fails inside a stage, the session is resumed up to `max_resumes` times.
- `--reseal`: for a recon stage that ended `failed`, `budget` or `framework_error` although its last trial succeeded.
  The driver binds that trial, runs the seal check without an agent session, and continues.
- `--keep-intermediate` (`ARS_KEEP_INTERMEDIATE=1`): keep intermediate files. They are deleted at the end by default.
- `--keep-checkpoints` (`ARS_KEEP_CHECKPOINTS`): which `checkpoints/` stay. `referenced` (default) keeps those an episode
  Outcome names.
- `--session-blobs`: pack the blobs of the agent sessions into `scene.arsrecon` too.

The exit code is 0 when `selection_state` is `succeeded`, else 1. The result JSON goes to stdout and to
`RUN/summary.json`. Each run also writes a timing profile, `RUN/profile.json` and `profile.md`: agent time by model, tool and
driver, simulation speed, worker start, compilation, tokens. Read it with `ars profile show RUN`, compare two runs with
`ars profile diff A B`, and turn it off with `ARS_RUN_PROFILE=0`.

### Teacher and student on a sealed scene

```
ars agent rollout --scene S.arsscene --task TASK.json --roles teacher|teacher+student --episodes N --out OUT [--agent-proxy URL] [--gpu N]
```

`OUT` must be new or empty. See [teacher_student](../../../src/ars/agent_workflows_verified/flows/teacher_student/README.md).
`ars agent policy init --out P.json [--scene S --robot R --action-space eef|joint]` writes a student policy file.

### Replay

- `ars replay SCENE REFERENCE [--out DIR] [--device cpu|cuda]` replays a replay report or a recording with its task in a
  live editor and compares the result with the reference.
- `ars exec replay RUN_DIR [--episode N] [--device] [--strict]` replays the commands of recorded episodes.

### Checks

```
"$ARS_PYTHON" -m ars.agent_workflows_verified.driver.checks --profile <id> [--scene ROOT] [--phase all|pre-trial]
              [--only m,..] [--id ITEM,..] [--no-scorecard] [--robot-evidence]
```

This judges the committed scene with the rubric of the profile and prints a summary per module and the scorecard. The
verdicts go to `<output root>/runs/<scene_id>/<commit[:12]>/verdicts/`. `--phase pre-trial` runs only the `pre_trial`
items of the profile. The agent runs the same command through the `ars_checks` tool.

### Knowledge tree

`<video>` = `python -m ars.agent_workflows_verified.flows.knowledge_growth.video.pipeline`. Run it on a host with a model
backend. Details: [knowledge](../../../src/ars/agent_workflows_verified/knowledge/README.md) and
[video pipeline](../../../src/ars/agent_workflows_verified/flows/knowledge_growth/video/README.md).

| Task | Command |
|---|---|
| Label videos | `<video> label --videos L.jsonl --outline O.txt --config C.json --out LABELS [--frame-host HOST\|local]` |
| Grow the tree from the labels | `<video> grow --labels LABELS ... --run RUN --config C.json` |
| Both in one run | `<video> --run RUN --config C.json [--clips N --per-round N]` |
| Attach queued clusters again | `<video> --run PASS --reattach RUN ...` |
| Cut clips for human2sim | `<video> clips --labels DIR ... --catalogue F.jsonl --sources ROOT --out OUT --location LOC --config C.json` |
| Rewrite leaves, release, view | `ars knowledge --root R rewrite --ids F --budget N [--dry-run]`; `ars knowledge release --from R`; `ars knowledge view` |

Repeat a command with the same output directory to resume it. The text pipeline runs by module:
`python -m ars.agent_workflows_verified.flows.knowledge_growth.text.<module> --help`.

## Environment

- **Codex backend**: the user's Codex account by default. `ARS_AGENT_TERMINAL_CODEX_BACKEND=api` uses an API whose
  connection comes from the `codex_api` key of the environment's `ars-env.json` or from the JSON file that
  `ARS_CODEX_API` names. Keep the key in its key file only. Fields: `base/contracts/agent/codex_backend.py`.
- **Model and effort**: `ARS_AGENT_TERMINAL_MODEL`, `ARS_AGENT_TERMINAL_EFFORT`; without them the Codex configuration
  applies.
- **Codex executable**: `ARS_AGENT_TERMINAL_CODEX` (absolute path), then `codex_api.codex` with the api backend, then
  `codex` on PATH.
- **Proxy**: `HTTP(S)_PROXY` and `ALL_PROXY` are cleared; `--agent-proxy` sets `HTTPS_PROXY` for the Codex child only.
- **GPU**: `--gpu N` is `cuda:N`. To pin a physical card, set `CUDA_VISIBLE_DEVICES` and use `--gpu 0`.
- **Budgets**: the defaults are in `base/contracts/agent/budgets.json`, those of one episode in
  `base/contracts/episode.json`. `--budget-file` lists only the keys to change; an unknown key is an error. Tokens are
  output tokens.

## File structure

Paths are inside `src/ars/agent_workflows_verified/`.

| Path | Role |
|---|---|
| `driver/run.py`, `stage.py`, `editor.py`, `session.py` | `ars pipeline run`: routing, stages, resume; workspace and budgets; start of editor and agent; text sent to the agent |
| `driver/trial.py`, `seal.py` | trial loop; seal check, seal, final video or stills |
| `driver/replay.py`, `segment.py` | replay of a recording; trial that starts with the replayed prefix of an earlier one |
| `driver/plateau.py`, `diagnostics.py` | progress and per-trial diagnostics told to the agent |
| `driver/run_cleanup.py`, `run_profile.py` | cleanup at the end of a run; timing profile |
| `flows/human2sim/`, `flows/real2sim/` | the two reconstruction workflows: `flow.py`, agent texts, their own checks and rubric |
| `flows/teacher_student/` | teacher/student rollout, trajectories and `.arsexec` |
| `flows/knowledge_growth/` | growth of the tree from text, video and run traces |
| `knowledge/` | storage and queries of the knowledge tree and the capability tree |
| `profiles/`, `checks/`, `rubric/` | profiles and routing; shared check modules; rubric items and thresholds |
| `scene_tools/` | tools for scene revisions, renders, views, comparisons and the final video |
| `events/`, `refs/` | event texts and on-demand references for the agent |

## Call flow

```mermaid
flowchart LR
  CLI["ars pipeline run"] --> P["driver/run.py Pipeline: route (profiles/)"]
  P --> R["recon: Editor + agent session"]
  R <--> AG(("agent"))
  AG --> T["trials: teacher_student/rollout.py, driver/replay.py, driver/segment.py"]
  T --> CK["checks: checks/ + flows/human2sim/checks; plateau, diagnostics"]
  CK --> G["seal gate"]
  G --> S["seal: ars scene seal → .arsscene"]
  S --> C["run_cleanup, summary.json"]
  S -. "--stages" .-> E["episodes: teacher + student"] --> V["review (real2sim)"] --> A["assemble → .arsexec"]
  A --> C
```

## Tests

`python -m unittest discover -s tests/unit -p 'test_pipeline*.py'`, `-p test_policy_rollout.py`,
`-p 'test_knowledge_*.py'`.
