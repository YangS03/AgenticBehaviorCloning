# Reconstruction: human2sim and real2sim

For developers; the agents do not read this page.

- **human2sim** turns a video of a person doing a task into a simulated scene, a privileged plan and a successful robot
  trial.
- **real2sim** reconstructs a scene from a scan, a robot video or a recording.

Both use one package: agent sessions, rubric and checks. A tool that runs without error does not prove that a
reconstruction is good; the rubric and the trial judge it.

[Commands and profiles](README.md) · [interfaces](interfaces.md) · [seal contract](seal.md) ·
[offline render](../../specs/offline-render.md) · [agent texts](../../../src/ars/agent_workflows_verified/README.md)

## Call flow

```mermaid
flowchart TD
  IN["task.md + inputs"] --> ROUTE["driver/run.py: profiles.route"]
  ROUTE --> VP["profiles/*.json (flow, variant, run part)"]
  VP --> SES["driver/session.py: Session"]
  RUB["rubric/*.json"] --> SES
  SES --> ASM["assemble.py: session, event"]
  FL["flows/(flow)/FLOW.md, sessions/*.md"] --> ASM
  REF["refs/*.md"] --> ASM
  EVT["events/*.md"] --> ASM
  ASM --> DOCS["workspace/agent/: FLOW.md, refs/ (ars_docs_read), bundle.json"]
  ASM --> FIRST["build session text: FLOW.md + sessions part"]
  FIRST --> AG(("agent"))
  AG -- "ars_docs_read" --> DOCS
  ASM -- "Session.event" --> AG
  AG --> CK["driver/checks.py: checks/ + human2sim checkers"]
  RUB --> CK
  CK --> GATE["trial-start checks and seal gate"]
  GATE -- "seal-warnings (once)" --> ASM
```

`profiles/` selects the flow and its variant. `assemble.py` builds the text of each session from the frontmatter of the
text files; `blocks show <profile> <session|event>` prints exactly what an agent receives.

## Routing

- `recording.json` selects video-replay. When its robot is not in the robot library, the profile is
  video-replay-compose: the agent composes the robot and writes the replay mapping. The driver checks the mapping, the
  base and the initial joints before the replay, and freezes them after the first one.
- A video with a robot line selects video-task, without one video-scene. A scan alone selects scan-scene. For a video
  with a scan the agent decides with `ars_route_select(profile, reason)`; without a choice the driver takes the first
  allowed of video-replay, video-replay-compose, video-task, video-scene, scan-scene.
- A robot task without a robot line counts as `Robots: none given.`: the agent proposes robots and the driver draws one
  (`world/robots/parts/draw.py`).
- `summary.json` records the profile, `route_source` (`only`, `override`, `agent`, `fallback`), `route_reason` and warnings.

## Recon stage

**human2sim starts with the video.** A first session without any ARS tool writes `video-analysis.md`. The driver checks its
headings, and that each step has frames and an `End state:` line. A second session builds the scene; it may correct the
analysis. An incomplete analysis never fails the run: the build session completes it.

**Build and trials** run in one editor and one agent thread: build, trial, revision after a failure, finish.

- Each trial starts the physics worker cold. During a trial the agent only controls the robot. To revise the scene it
  writes a request file with the `episode_id` and a reason; the driver first stores the failed Outcome.
- Before each trial the driver runs the `pre_trial` items on the committed candidate. Failed rows are recorded in
  `trial_start_rows` and told to the agent, and the trial starts anyway.
- After each trial `episode-<id>-diagnostics.json` gives the tracking error by joint group, the paths of the Goal objects,
  contact intervals and the truth of each Goal predicate over time.
- The agent writes `task.json`, `handoff.json` and, after the trial, `accepted.json`. The driver checks that scene, Goal
  and plan still belong to the successful trial. A malformed request is renamed to `*.rejected.json` and its reason goes
  back to the agent.

**The stage ends** in one of these ways:

- The scene passes the seal gate. Warnings and hints never block; the agent sees them once as cards. Only a broken scene
  reference or physics that diverges at rest keeps the gate open; with `--mode scene`, so do the task preconditions.
- A budget limit is reached. When the last trial succeeded on the current scene, the driver finishes and seals without the
  agent; otherwise the state is `budget`.
- The agent writes `handoff.blocked.json`, or two turns in a row change nothing: the state is `failed`.

## Later stages and `summary.json`

- `episodes`, `review` and `assemble` run only when `--stages` names them. Each episode starts the sealed scene cold with a new teacher and student. `assemble` packs the closed episodes.
- `review` is a new session in the editor of the recon scene. It writes `leak_flags.json` for each episode.
- `summary.json` (`ars.pipeline-summary.v1`) holds the state, stages, usage, limits, outcomes, scorecard path and failures;
  all paths are absolute. `health` gives the worst physics health of all trials, `health.accepted` that of the
  accepted trial and the episodes.
- Stage states: `pending`, `running`, `succeeded`, `skipped`, `failed`, `budget`, `framework_error`, `not_requested`. A
  succeeded stage only means that it ran to its end. The run is `succeeded` when every requested stage, `seal` included,
  and every episode succeeded; otherwise `state_reason` names the stages that did not run or finish.
- An episode is `independent` when it succeeded with no teacher message and no policy write by the teacher.

Budgets (`stages.<stage>`: tokens, turns, wall_s, max_resumes; `rollout`, `episode`, `session`, `profiles.<id>`) are
printed at start with their source and stored in `limits`. `tokens: 0` means no agent in that stage; `wall_s: null` means no
time limit. Time in which the agent backend was unreachable is not counted.

## Inputs

`task.md` holds the optional `profile:` line, the task statement and at most one line each of `Robots:`,
`Robot requirements:` and `Source:`. The files are listed with their hashes in `manifest.json`.

| Command | Purpose |
|---|---|
| `ars inputs template DIR [--profile ID]` | write a generic `task.md` and the manifest for a directory that holds only the task media, with the videos in `videos/` |
| `ars inputs check DIR [--h2s] [--json]` | check the format of `task.md`, the profile, robot lines, videos, frames and manifest; exit code 2 on a problem |
| `ars inputs derive SRC DST [--profile ID] [--robots TEXT \| --robots-none] [--robot-ee ID] [--robot-requirements JSON\|@file] [--replace-statement TEXT\|@file] ...` | make a variant. SRC must have a valid manifest and DST must not exist. The origin goes to `DST.derive.json`, outside the input |
| `ars inputs diff A B [--json]` | compare two inputs; exit code 0 when equal, 1 when different |
| `ars inputs withhold-robot IN --out DIR` | copy a recording input without the name of its robot (video-replay-compose) |

Do not edit an input by hand: its manifest becomes stale and `ars inputs check` refuses it. The driver writes
`inputs_summary.json` and `robot_spec.json` before the first build turn.

## Scene tools

`<M>` = `python -m ars.agent_workflows_verified.scene_tools`. Arguments: [interfaces](interfaces.md#scene-reconstruction).

| Module | Role |
|---|---|
| `<M>.rec` | scene revisions: `init`, `script`, `edit`, `note`, `review`, `replay`, `video`. A revision is a Git commit of the scene repository; one that ARS cannot load is not committed |
| `<M>.scorecard` | item by target table (JSON, Markdown, HTML) |
| `<M>.render` | renders with WORKBENCH (ray casting) or NYX (path tracing), comparison with photos and scans, `.blend` export |
| `<M>.view` | start and stop an ARS front end that shows the committed scene and reloads it after each commit |
| `ars real2sim compare` | compare a photo with a render and its segmentation; reads images only and does not need a GPU |
| `ars real2sim iterate` | start a list of scene revisions one after another and check that each stays at rest |
| `python -m ars.agent_workflows_verified.driver.agent_run` | run an external agent and record its tokens, time and events |

- Scene, output and cache directories lie outside every source checkout. Each scene is its own Git repository.
- `rec video frames <video> --count N` (or `--step-s S`) extracts frames, `rec video strip <video>` a contact sheet.
- After a commit the changed objects are rendered and their depth deviation from the scan is printed; `--no-check` skips it.
- `ars real2sim` needs `--candidate` (the commit under test), and `iterate` also `--worker-python`. On Windows
  `tools/scripts_win/Invoke-Ars.ps1` fills them in.
- `compare` reports `COMPLETE` when the comparison was done, not when the images match.

### Agent trace

`agent_run` writes one SQLite file per run: events, commands, output, each version of every changed file, and links to the
files that Python processes read. Turn it off with `--no-trace`. View it with

```
python -m ars.agent_workflows_verified.driver.trace.viewer <archive or dir> --port <port>
```

Reads by other programs (PowerShell, Git) appear only in the command text. A mapping file translates the events of an
agent program; `trace/mappings/codex_exec_jsonl.json` is an example.

### Old recorded scripts

`rec replay` runs the scripts recorded with a sealed scene. Some import `ars.agent_workflows.real2sim_agent.lib`;
`scene_tools/_v2_script_compat` and `_v1_script_compat` map the old names for `rec script` and `rec replay` only.

## Checks

Items and repair hints are in `rubric/<AREA>.json`, thresholds in `rubric/thresholds.json`, and the features that select
items in `rubric/selectors.json`. Verdicts are stale when the scene tree changed. Behaviour that is not obvious:

| Item | Behaviour |
|---|---|
| PHY-02b, ART-10b | when the scene does not stay at rest, the reason lists the five deepest initial penetrations above 1 mm |
| PHY-05, EFF-10 | unknown without a material prior; EFF-10 (Young's modulus) is a hint |
| GEO-03 | recall counts only scan points whose nearest model is the object and that are not on the support surface |
| GEO-04 | the reference is the highest ground or support surface under the object |
| CAM-01 | reports the reprojection error; it has no numeric limit |
| VIS-01, VIS-08, ART-13 | report the silhouette IoU; not judged while `SIL.iou_min` is unset |
| VIS-07 | at most 1 % of the rays of each calibrated source camera may miss the scene geometry |
| INV-01, INV-04 | each touched, driven, supporting or fixed object of `evidence/inventory.json` needs a scene object with the same id |
| RBS-01, RBS-02, RBS-05a | the bound task runs with idle robots: a Goal that becomes true fails RBS-01; a Goal leaf without any signal fails RBS-05a |
| TSK-01 | Goal tolerances are at most 0.03 m and 15°; the bound trial determines success |
| TSK-04 | checks only the recorded feasibility evidence of the plan, so its result is `fail` or `unknown` |
| Task precondition | `task.json` must load in the candidate environment and its Goal must resolve; not a rubric item |

Items about single objects apply only to the objects of the Goal and their initial supports (`checks/scope.py`).

## Known limits

- The front end has no read-only mode: `--mode view` is a convention.
- A passive object has no `joint_q`, and no command drives its joints. Joint sweeps run in the MuJoCo model layer only.
- ARS refuses a scene without a rigid body. `rec init` adds a 2 cm `scene_anchor` box; delete it with the first object.
- Self-collision results of the MuJoCo model layer do not carry over to ARS, because parent-child filtering may differ.
- A long Nyx batch can render black on Windows; the render then repeats with fewer samples.

## Tests

`python -m unittest discover -s tests/unit -p 'test_human2sim_*.py'`, `-p 'test_r2s_*.py'`, `-p 'test_pipeline*.py'`. They call no
model. `tests/integration/test_pipeline.py` uses a fake agent and a real worker. `tests/integration/test_r2s_ars.py` and the
render engine tests need `RECON_INTEGRATION_ENV`, a JSON file with `ars_python`, `ars_src` and optionally `render_python` and
`blender`.
