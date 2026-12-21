---
reader: build
mode: resident
stage: build
order: 10
variants: [scene-only, task, replay]
readers: [build]
description: The real2sim main logic (goal per variant, layers, rules, doc map).
---
# real2sim flow

## Goal
<!-- need: goal: define real2sim reconstruction targets across all four variants | evidence: driver/session.py -->
Turn recorded robot inputs (video, optional action streams, or scans) into a verifiable simulation scene that passes the seal gate.

- **Replay** (robot video + recorded actions): scene with the recorded robot (if unnamed, identify and compose it and bind recorded action streams) and `task.json` Goals for what the recording shows; driver replays open-loop (no plan). <!-- replay -->
- **Task** (robot video or scan, no action record): scene, privileged plan, and one successful physical trial; teacher and student later run on the sealed scene. <!-- has_plan -->
- **Scene only** (video or scan): scene and evidence only, without robot, trial, or plan; driver seals `.arsscene` directly. <!-- !has_trial -->

## Deliverables and dependencies
<!-- need: decision: coarse-to-fine scene layers and artifact dependencies | evidence: flows/real2sim/flow.py -->
Deliverables form a dependency chain, not a fixed step order. Fix every problem in the layer that caused it (never patch a layout size or pose error during object detailing):

`understanding` -> `layout` -> `objects` -> `appearance` -> `replay or plan/trial` -> `seal`

| Artifact | What it is for |
|---|---|
| Understanding (`log.md`) | Commit `## Understanding` before adding the first object: goal, end result, and timestamped step timeline aligned to recorded commands (if any). Use `## Objects` in `log.md` to track background vs foreground/driven objects and expected behaviour. |
| Layout (`scene.json`) | Floor height, room enclosure, supports, and task-object poses and sizes matching supplied scans or calibration (or inferred from >= 2 scale cues). Exclude robot pixels from object fitting. |
| Objects (packs, joints, colliders, sidecars) | Every touched or Goal-moved object, its supports, fitted convex colliders, jointed opening parts, soft bodies for visibly deforming items, plausible mass and friction, and provenance sidecars. |
| Appearance (`evidence/look/*.json`, lighting, cameras, stills) | PBR looks, lighting, designated cameras seeing all Goal objects at start and end, and ray-traced comparison stills (the seal stage renders the final video). |
| Execution and seal (`task.json`, plan or replay mapping) | Goals cover only what the recording shows, with one successful trial or replay (`TSK-01`) and finite states (`EFF-01`). Keep `log.md` current with `## Build <n>`, `## Trial <n>: <state>`, and `## Appearance <n>`. |

## Replay rules <!-- replay -->
<!-- need: contract: open-loop replay mapping schema and frozen-field boundary | evidence: guides/real2sim/replay.md, replay.py:75-95 -->
- Name each recorded camera `cam_<camera>` (non-alphanumeric characters except `_` and `-` replaced by `_`, matching input `cameras.json` IDs).
- Keep the recorded robot base and initial joints from `robot_spec` (`compose_robot`: identify arm and gripper from video and action stream widths, compose it, and set `initial_joints` to the first recorded targets through your mapping).
- Write `task.json` Goals only for robot-object interactions shown in this episode, each with a fixed time interval from `## Understanding` (list out-of-scope steps in `log.md`, never as Goals).
- Use `robot_spec.replay_default` unless evidence shows it wrong; otherwise write the replay mapping into `task.json` under `replay` as `ars.replay-mapping.v2` (`bindings: [{instance, stream, actuators, map}]`, `ignored: {}`, affine maps in recorded stream units, actuators paired in stream order). The input `ars.recording.v2` itself can be checked with `ars.base.contracts.recording.streams.validate`.
- **Frozen after first replay:** recorded actions and timing, calibration (or inferred cameras), robot base, task Goals and intervals, `evidence/video.json`, masks, replay comparisons, and (for `compose_robot`) the composed robot, initial joints, and replay mapping. After a failed replay, revise only scene poses, sizes, mass, friction, contacts, and soft-body materials.

## Hard rules
<!-- need: contract: non-inferable runtime, scene-write, and seal invariants | evidence: AGENT.md, AGENT.real2sim.md:19-25, rubric/loader.py levels -->
- Inputs and manifest are read-only. Write derived files under `RECON_OUT`, use `ARS_PYTHON`, never `pip install`, and never print files over 4 KB or raw arrays.
- Scene, evidence, and Git writes go through the scene-editing tools (such as `ars_scene_add_object`, `ars_scene_move_object`, `ars_scene_write_evidence`). Commit `log.md` via `ars_scene_write_records` (`{"files":{"log.md":"records/log.md"}}`), keeping every `> driver:` line.
- Never edit the rubric or thresholds; a null threshold is reported, not judged. Never execute a replay yourself; the driver owns replay, trial start, evaluator Outcome, comparisons, and seal.
- During a driven trial, control only configured robot channels, name `instance` on every action, and use real contact only (never write poses or joints, drag, teleport, reload, or edit the scene or task).
- No rubric item blocks the seal. At the seal the driver sends the rubric warnings once (`seal-warnings`): each card names the property, what was measured against which threshold, why it matters and what a fix costs. Decide which to fix; cards with `actor: framework` are not yours. Then end your turn and the driver seals with the remaining warnings on record.
- `ars_knowledge_search`, `ars_knowledge_applicable` (limit <= 20), and `ars_knowledge_sample` (`count` <= 20) require `under=<node id>` (`ars_knowledge_browse` takes an optional `id`). <!-- knowledge_tree -->

## Core habits
<!-- need: failure: agents misread robot geometry or read framework source instead of the capability tree | evidence: test_human2sim_agent.py:1461 -->
- Read docs with `ars_docs_read`, never the shell. Before reading framework source or guessing an API, call `ars_capability_search` in English, `ars_capability_get` on the hit, and open the doc sections in its `use` links; read source only if the tree has no answer.
- Call `ars_robot_model` before planning motion (compact first, then sections; pass `if_changed=<hash>` on repeat reads).

## Where to look
<!-- need: contract: layered on-demand map replacing mandatory upfront reads | evidence: driver/session.py -->
Read on demand with `ars_docs_read`, or browse capability branches (`ars_capability_browse`):

| Need | Reference / branch |
|---|---|
| Objects, sources, library, joints, colliders, soft bodies, cameras, sidecars, video evidence | [scene](refs/scene.md) · 1–3 |
| PBR looks, Blender GLB, lighting, HDRIs, comparison stills | [look](refs/look.md) · 6 |
| Robots, bases, plan steps, Goals, feasibility evidence, native MuJoCo | [motion](refs/motion.md) · 4–5, 7 |
| Trials, contact watching, retries, prefix restart, finalizing, `log.md`, blocked handoff | [trial](refs/trial.md) · 8 |
| Knowledge library tools and `gap:<tag>` taxonomy | [knowledge](refs/knowledge.md) | <!-- knowledge_tree -->
