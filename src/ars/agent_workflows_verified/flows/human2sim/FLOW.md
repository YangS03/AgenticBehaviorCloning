---
reader: build
mode: resident
stage: build
order: 10
variants: [single-worker, multi-worker]
readers: [build, worker, builder, finisher]
description: The human2sim main logic (goal, deliverables, hard rules, habits, doc map).
---
# human2sim flow

## Goal
<!-- need: goal: define build objective and seal condition | evidence: driver/session.py -->
Turn a human demonstration video into a verifiable simulation task: a faithful scene, a task card, a privileged plan, and one successful physical trial (`TSK-01`, finite states `EFF-01`). A teacher and a non-privileged student later run on the sealed scene. No rubric item blocks sealing: at the seal you get the warnings once and decide what to fix. Appearance and physics both matter: match the video visually, and remember anything moving (arm, base, dropped item) can touch nearby props—every movable item on a reachable surface (mobile reach included) is a separate free body; a frozen cup on a table is a scene bug.

## Deliverables and dependencies
<!-- need: decision: task-first inventory hub and coarse-to-fine scene layers | evidence: driver/session.py -->
Your deliverables form a dependency chain, not a fixed step order. Choose your own order and revisit an earlier layer whenever evidence requires it:

`inventory` -> `task card` -> `layout` -> `objects` -> `appearance` -> `plan` -> `trial` -> `seal`

| Artifact | What it is for |
|---|---|
| Inventory (`<D>/evidence/inventory.json`) | Written by the video session: canonical scene objects and hand-object contacts. The task card, scene, and plan cite only these object IDs. |
| Task card (`<D>/evidence/task-card.json`) | Outcome-only task definition ([task text](refs/task-text.md), difficulty, human time, scored steps, keep conditions, justified adjustments), plus variable parameters in `<D>/evidence/params.json`. |
| Layout (`scene.json`) | Floor height, room enclosure, large furniture, and task-object positions and sizes at video scale. Settle layout before fine object detail, and note any layout change and reason in `log.md`. |
| Objects (packs, joints, colliders, sidecars) | Per-object geometry, free roots for movable items, articulated joints, fitted colliders, deformables where shapes deform, plausible mass and friction, and sidecars. One inventory ID is one separate unit. |
| Appearance (`evidence/look/*.json`, lighting, cameras, stills) | PBR look files, scene lighting, world-fixed designated cameras seeing all Goal objects at start and end, and ray-traced comparison stills. |
| Plan and trial (plan store, `task.json`, `handoff.json`) | Ordered steps matching the card, hand-to-robot mapping, bases on real supports, and one successful physical trial. |
| Process log (`log.md`) | Append-only record: `## Understanding`, `## Build <n>` from 1, `## Trial <n>: <state>`, and `## Appearance <n>`. Keep every `> driver:` line. |

**Coarse-to-fine rule:** Fix every problem in the layer that caused it. Never patch an upper-layer mistake in a lower layer (for example, fix a wrong size or placement in layout rather than rescaling a mesh during object detailing).

## Subgoal rules
<!-- need: failure: recurring card errors across 16 video runs | evidence: driver/session.py -->
- Write one final Goal for the end state (held 0.5 s); intermediate steps score only states invisible at the end (put vanished prerequisites in `once`). Never duplicate the end state or earlier checks.
- Score intended outcomes and functional relations (in/on a support or container, upright, fitted, cut direction and size, scraps binned), not incidental coordinates, counts or order. Give a numeric range only when the distance itself is the purpose (a mark, a fit, an amount); state it in the card and the Goal checks it loosened by 20% (x0.8/x1.2; 0 stays 0). Use `at_least`/fractions for counts, `bodies_in_region`/`pieces_in_region` for items in a place, `any` for alternatives, `sequence` only when order matters, `during` for conditions kept while acting, `point_in_region` for a working end, `contact_time` for stir/wipe/scrub. Never score a state the clip merely cut off in.
- Keep placement ranges within the reference object's size plus task distance; explain any wider range in the card.
- Set `video.frames` to the narrow span where that sub-goal forms, not the whole action.
- Every adjustment lists its `objects` (inventory ids) and frames; a hold duration is never one. Never drop the core action.

## Hard rules
<!-- need: contract: non-inferable runtime, scene-write, and gate invariants | evidence: driver/session.py -->
- Inputs and manifest are read-only. Write derived files under `RECON_OUT`, use `ARS_PYTHON`, never `pip install`, and never print files over 4 KB or raw arrays.
- Scene, evidence, and Git writes go through the scene-editing tools (such as `ars_scene_add_object`, `ars_scene_move_object`, `ars_scene_write_evidence`).
- Build records under `<D>` are the exception: write them via shell and never commit them. Draft `<D>/log.md` from committed `log.md` and commit it via `ars_scene_write_records`.
- Never model the person. Never edit the rubric or thresholds; a null threshold is reported, not judged.
- The driver starts trials and seals. During a trial, control only configured robot channels, name `instance` on every action, and use real contact only (never write poses or joints, drag, teleport, reload, or edit the scene or task).
- If a trial fails, fix and retry from within the trial loop; do not go back and redo the video analysis or task card unless the evidence shows they are wrong.
- No rubric item blocks the seal. At the seal the driver sends the rubric warnings once (`seal-warnings`): each card names the property, what was measured against which threshold, why it matters and what a fix costs. Decide which to fix; cards with `actor: framework` are not yours. Then end your turn and the driver seals with the remaining warnings on record.
- Maintain `<D>/evidence/bt.json` alongside the card; scoped knowledge queries need `under=<node id>` ([knowledge](refs/knowledge.md)). <!-- knowledge_tree -->

## Core habits
<!-- need: failure: agents misread robot geometry or read framework source or ignore video-analysis updates | evidence: test_human2sim_agent.py:1461, prompts/human2sim/start.md -->
- Start from `video-analysis.md` and `<D>/evidence/inventory.json`. If building or a trial exposes a misreading, edit `video-analysis.md` and log why under `## Understanding` in `log.md`.
- Read docs with `ars_docs_read`, never the shell. Before reading framework source or guessing an API, call `ars_capability_search` in English, `ars_capability_get` on the hit, and open the doc sections in its `use` links; read source only if the tree has no answer.
- Call `ars_robot_model` before planning motion (compact first, then sections; pass `if_changed=<hash>` on repeat reads).
- Find grasps, base poses and approaches by fast experiments (`ars_set_state`, `ars_explore_snapshot`), then run them physically ([trial](refs/trial.md#running-a-trial)).
- Start the task where the video starts. An object the person already holds in the first frame may start in the robot's grip, where the video shows it ([motion](refs/motion.md#robots-and-bases)), so the action already under way stays in the task.

## Where to look
<!-- need: contract: layered on-demand map replacing mandatory upfront reads | evidence: driver/session.py -->
Read on demand with `ars_docs_read`, or browse capability branches (`ars_capability_browse`):

| Need | Reference / branch |
|---|---|
| Objects, sources, library, joints, colliders, soft bodies, cameras, sites, sidecars, video evidence | [scene](refs/scene.md) · 1–3 |
| PBR looks, Blender GLB, lighting, HDRIs, comparison stills | [look](refs/look.md) · 6 |
| Robots, bases, task card & params schemas, plan steps, Goals, native MuJoCo | [motion](refs/motion.md) · 4–5, 7 |
| Trials, contact watching, retries, prefix restart, finalizing, `log.md`, blocked handoff | [trial](refs/trial.md) · 8 |
| Knowledge library tools, `<D>/evidence/bt.json` schema, `gap:<tag>` taxonomy | [knowledge](refs/knowledge.md) | <!-- knowledge_tree -->
