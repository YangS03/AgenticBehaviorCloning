---
reader: [worker, builder, finisher]
mode: resident
stage: build
order: 20
variants: all
values: [base, branch, brief, budget_tokens, docs_dir, frames, inputs_dir, module, records_dir, renderer, result_path, scene_root, scope, timeout_s, worker_id]
description: Shared by every worker role (worker, builder, finisher): its line, brief, inputs, the compare tool, limits and result file.
---
# line

## Your line and inputs
<!-- need: contract: line-based worker identity, inputs and the compare tool shared by every role | evidence: front/agent_terminal/session/delegate.py -->
- Worker `{{worker_id}}` on scene line `{{branch}}` (from `{{base}}`). Brief from the coordinator: {{brief}}
- Scope (advisory): {{scope}} | Budget: {{budget_tokens}} output tokens, {{timeout_s}} s | Result file: `{{result_path}}`
- Line worktree: `{{scene_root}}` | Records `<D>`: `{{records_dir}}` | Docs: `{{docs_dir}}` | Module: `{{module}}`
- Renderer here: {{renderer}}
- The video session's findings: `<D>/video-analysis.md` (its `## Appearance` describes light and materials) and `<D>/evidence/inventory.json` (the object IDs scene objects are named by).
- Source video in `{{inputs_dir}}`: {{frames}}. `"$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.rec video frames <video> --t0 <s> --t1 <s> --count <n> --out video` returns `index.json` at JSON `path`. Use `--f0 <frame> --f1 <frame>` for inclusive frame bounds or add `--crop x0,y0,x1,y1` (percent). Open each `frames[]` row’s `file` relative to the index directory (`frame`, `t_s`). Build what the frames show; report what they do not show.
- `ars_recording_render` `compare_frames: [[N, "estimated"], ...]` renders frame N from its estimated camera beside the source frame (up to 8 per call; `[N, "<camera>"]` uses a scene camera; [look](refs/look.md#comparison-stills-limits-and-final-video)). Only frames with a camera estimate work; your brief lists them.

## Limits and result
<!-- need: contract: what a line allows (no live sim, line-only writes, sync, result file) | evidence: session/delegate.py, tools/delegate.py LINE_RULE -->
- Your line has no live simulator; `ars_recording_render` renders its committed scene. How to build and light: [scene](refs/scene.md) and [look](refs/look.md) via `ars_docs_read`.
- Say in your result why you edited anything outside your scope.
- Write `{{result_path}}` (JSON: status, entities changed, frames compared, remaining mismatches, assumptions about neighbouring objects, open limitations) and end your turn with a short summary.
