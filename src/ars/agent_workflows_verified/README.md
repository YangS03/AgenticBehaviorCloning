# agent_workflows_verified (dev doc, not agent-visible)

This package holds the recon agents (human2sim, real2sim) and the teacher/student rollout: the text the agents read, how the driver assembles that text, the driver itself, the checks and the rubric. No other package contains agent workflows.

## How an agent run starts
```
python -m ars pipeline run --input <inputs dir> --run-dir <out dir> [options]
```
1. **The input folder holds the task.**
   - The input folder has `task.md` and the videos and/or scan. Videos lie in its subfolder `videos/`; put them there first. `ars inputs template` then writes a start `task.md`; `ars inputs check IN` checks the folder, including the sha256 values of a `manifest.json` when it has one.
   - `profiles.route` picks the route from the input signals: has a video, has a scan, has a recording.
   - A `profile: <id>` line in `task.md` overrides that choice. human2sim profiles are selected only this way, for example `profile: video-human-single`.
   - To make a variant of an input, use `driver/input_edit.derive`. It rewrites the manifest hashes. After a hand edit the old `manifest.json` is stale, and `ars inputs check` refuses it.
2. **`driver/run.py` `Pipeline`** loads the profile. It creates the scene repo and the workspace, then runs the stages in order: `recon` and `seal`, and with `--stages` also `episodes`, `review`, `assemble`. Each stage is a function in `flows/<flow>/flow.py` `STAGES`. A stage the flow does not have is recorded as `skipped` (human2sim has no `review`) and does not make the run `partial`. `summary.json` `state_reason` says in one line which stages did not run or finish, and why.
3. **`flows/human2sim/flow.py` `recon()`** is the main logic; read it first.
   - **Video session:** no ARS tools. It writes `video-analysis.md` and `evidence/inventory.json`.
   - **Build session:** it builds the scene, the task card and the plan, then writes `handoff.json`.
   - **Trial loop:** it runs until a trial succeeds.
   - **Blind review of the task text, then the seal gate.** With `--mode scene` there is no trial: the stage ends when the scene can be sealed.
4. **Each session is a Codex agent** started by `driver/editor.py` `start_agent()` → `front/agent_terminal/session/service.py` `start('codex', …)`.
   - The opening text comes from `driver/session.py`, through `assemble.session(...)`, built from the files below.
   - Events (trial start, failure, seal blocked, …) are sent as later turns, through `assemble.event(...)`.
   - With delegation, the build session also gets `ars_delegate*`. Each worker runs in a dedicated agent session.
   - **Delegation mode** is the profile's variant, set by the task.md `profile:` line; the agent never switches it.
     `single-worker` (`profile: video-human-single`, the usual choice) keeps cost down: one scene worker, one at a time.
     `multi-worker` (`profile: video-human-multi`) puts quality first: region builders, then one
     finisher (`ars_delegate` `role`, `base/contracts/agent/delegation.py` `ROLES`).

**Pipeline options** (`front/cli/main.py`):

| option | meaning |
|---|---|
| `--budget-file F` | override any limit in `base/contracts/agent/budgets.json`, e.g. `{"stages":{"recon":{"tokens":1000000}}}`; all `tokens` are output tokens |
| `--mode full\|scene` | `scene` (human2sim only): reconstruct and seal the scene without a task trial |
| `--stages recon,seal` | run only an ordered prefix of the stages (default: `recon,seal`). `recon,seal,episodes,review,assemble` also collects teacher/student episodes on the sealed scene, up to the profile's own stages. `recon` alone ends `partial`, with exit code 0 when it succeeded |
| `--renderer-preference auto\|ovrtx\|nyx` | renderer of the editor; `auto` takes OVRTX where the host has it, else Nyx |
| `--reseal` | bind and seal the last successful trial of a blocked recon stage, with no agent session |
| `--episodes N`, `--gpu N`, `--agent-proxy URL` | teacher/student episodes, GPU index, proxy passed to the Codex child only |
| `--keep-intermediate`, `--keep-checkpoints none\|referenced\|all`, `--session-blobs` | what the run keeps after it ends |

**Agent model and effort:**
- **Model and effort:** `ARS_AGENT_TERMINAL_MODEL` and `ARS_AGENT_TERMINAL_EFFORT`. When they are unset, the Codex CLI's own config applies.
- **Backend:** the user's Codex account by default; the API only when the run sets `ARS_AGENT_TERMINAL_CODEX_BACKEND` (see `base/contracts/agent/codex_backend.py`).

## Folders

| path | what it is |
|---|---|
| `profiles/<id>.json` | One agent profile. See its fields below. `profiles/__init__.py` routes inputs to a profile. |
| `flows/<flow>/FLOW.md` | The flow's main agent text: goal, deliverables, rules, where to look. Resident in the build session. |
| `flows/<flow>/sessions/<name>.md` | A file with one `reader` is that session's entry (`video`, `build`, `worker`, `builder`, `finisher`, …): the session exists in a variant only through it. A file with several readers is a shared part (`line.md`: every worker role); mode parts (`delegation-single.md`, `delegation-multi.md`) sit beside the shared `delegation.md`. |
| `flows/<flow>/flow.py` | The driver logic of the flow: its stages. |
| `flows/<flow>/checks/`, `flows/<flow>/rubric/` | Flow-specific checks and rubric items. human2sim has the task card, inventory, video analysis and behaviour tree. |
| `flows/knowledge_growth/` | The tree-growth pipelines. Their prompts are outside the lint. |
| `events/<name>.md` | One driver event, sent as an agent turn. |
| `refs/<name>.md` | On-demand references. The agent reads them with `ars_docs_read`. |
| `INDEX.md` | Generated table of every text file: reader, stage, mode, variants, bytes, purpose. |
| `assemble.py` | Builds session and event text. Writes the run's docs dir and `bundle.json`. |
| `blocks.py` | Parses, renders, lints, sizes, builds manifests, prints the map and usage. |
| `driver/` | The pipeline. `run.py` stages; `stage.py` workspace, budgets, prompts; `editor.py` editor and agent start; `session.py` the agent's text; `inputs.py` input folders; `checks.py` the checks command; `trial.py` trial loop; `seal.py` identity and seal gate; `segment.py` prefix restarts; `replay.py` real2sim replay; `input_edit.py` derived inputs; `plateau.py` and `diagnostics.py` feedback after a trial; `run_profile.py` and `run_cleanup.py` the end of a run; `trace/` the run trace. |
| `checks/` | Shared check modules, run by `ars_checks` and the seal: static, MuJoCo, task, video, final, … |
| `rubric/` | Rubric items (`<AREA>.json`), `selectors.json` (which items apply to which features), `thresholds.json`, `glossary.json`. |
| `scene_tools/` | Render, compare, scorecard and video tools the agent calls through `rec` / `render` CLIs. |
| `knowledge/` | Store and index of the capability tree and the knowledge tree (`content/`). |
| `task-words.txt` | Words that must not appear in shared text. |

## Profile fields (`profiles/<id>.json`)
- **Agent part:**
  - `id`
  - `flow` (human2sim, real2sim)
  - `variant`, which must be one of the variants FLOW.md declares, e.g. `single-worker` or `multi-worker`
  - `base`: the route id whose run part it uses
  - `features`: switches that pick rubric items and feature-tagged text lines, defined in `rubric/selectors.json`, e.g. `has_video`, `human_video`, `robot_task`, `has_trial`, `has_plan`, `mobile_root`, `knowledge_tree`
  - `behaviour_scripts`
- **Run part:**
  - `requires`: which inputs must exist
  - `stages`: the most a run can do; without `--stages` a run ends at the seal
  - `trial`: `agent`, `replay` or `none`
  - `plan`
  - `checks`: check modules
  - `pre_trial`: items checked before each trial starts. Failures are recorded and told to the agent; the trial starts anyway

## Text files: frontmatter
Every text file starts with frontmatter. `blocks.SCHEMA` defines it, and lint checks it.
- **`reader` / `readers`:** the session that gets it.
- **`mode`:** `resident` (in the opening text), `on_demand` (read through `ars_docs_read`) or `event` (sent as a turn).
- **`stage`:** video, build, trial, seal, episode, review or any.
- **`order`:** its place among a session's parts.
- **`variants`:** which variants use it.
- **`values`:** the `{{placeholders}}` the driver fills.
- **`description`:** one line; for refs it is shown to the agent.
- **Events also have** `sent_by` (the code that sends it) and `flows`.
- **`features`** gates a whole file. A line-end tag such as `<!-- human_video -->` or `<!-- !human_video -->` gates one line.
- **Every `##` section** starts with `<!-- need: <goal|contract|failure|decision>: <why> | evidence: <...> -->`.

There are no hand-written manifests. `blocks.manifest(flow, variant)` derives each session's resident files, docs and events from the frontmatter.

## Commands
```
python -m ars.agent_workflows_verified.blocks lint                 # all rules below
python -m ars.agent_workflows_verified.blocks sizes                # bytes per file and per session
python -m ars.agent_workflows_verified.blocks map [<flow>|--check] # the INDEX.md table
python -m ars.agent_workflows_verified.blocks show <profile> <session|event>   # the exact text an agent gets
python -m ars.agent_workflows_verified.blocks usage <run dir>...   # which docs a run's agents read
python -m ars.agent_workflows_verified.rubric.loader --profile <id> [--now build|trial|seal]  # items that apply
```
Each run writes `bundle.json`, which records the blocks every session got, with their sha256 and bytes.

## Rules (lint and tests)
- **Lint:**
  - frontmatter matches the schema
  - need comments are present
  - byte budgets (excluding frontmatter) and description lengths only warn; per-kind file counts fail the lint.
    `PYTHONPATH=src python tools/dev/text_caps.py report` lists the overruns as JSON.
  - placeholders are within `values`
  - links resolve
  - tool names are registered
  - rubric ids exist
  - no word from `task-words.txt` appears in `refs/` or `events/`
  - every text file is used by some variant
- **Tests:**
  - `tests/unit/test_verified_blocks.py` runs the lint.
  - `tests/unit/test_verified_render_identity.py` pins the rendered text of every (profile, session, event). After an intended text change, re-record it with `--update`, then rerun `blocks map`.
- **Text style:** agent text states goals, capabilities and limits, not a step-by-step workflow. It is in English, with plain words and short sentences. The user must be able to read FLOW.md in one sitting.
