---
mode: event
reader: build
stage: trial
order: 45
flows: [real2sim]
variants: [replay]
sent_by: flows/real2sim/replay.py
values: [driver_notes, episode_id, request, samples, trial]
description: A reference replay passed; gives its evidence and the final-stills check.
---
# replay-succeeded
<!-- need: contract: deliver passed replay evidence and final-stills check | evidence: pipeline.py:1670, prompts/events/replay-succeeded.md -->
Open-loop replay succeeded (evaluator Outcome decides). Evidence: {{trial}}.
{{driver_notes}}
Review comparisons, Goal traces, and driven objects vs `## Objects` in `log.md`; complete `## Trial` and commit `log.md`. Keep scene, task, `evidence/video.json`, masks, and comparisons frozen (frame IDs from input `cameras.json`).
If looks changed, render new ray-traced stills (`ars_recording_render`; samples `{{samples}}`) and commit under `evidence/final/` with `final_render.json` ([look](refs/look.md#comparison-stills-limits-and-final-video)); seal renders the final video. Write `{{request}}` atomically as `{"episode_id":"{{episode_id}}","action":"accept|replay","reason":"<note>"}`, then end your turn.
