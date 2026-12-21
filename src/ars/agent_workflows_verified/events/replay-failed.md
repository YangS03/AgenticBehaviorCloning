---
mode: event
reader: build
stage: trial
order: 46
flows: [real2sim]
variants: [replay]
sent_by: flows/real2sim/replay.py
values: [driver_notes, episode_id, request, trial]
description: A reference replay failed; gives its evidence and which fields stay frozen.
---
# replay-failed
<!-- need: contract: deliver failed replay evidence and frozen-field boundary | evidence: pipeline.py:1670, prompts/events/replay-failed.md -->
Open-loop replay failed (evaluator Outcome decides). Evidence: {{trial}}.
{{driver_notes}}
Review comparisons, Goal traces, and driven objects vs `## Objects` in `log.md`; complete `## Trial` below `> driver:` and commit `log.md`. Revise only scene poses, sizes, mass, friction, contacts, and soft-body materials, commit, write `{{request}}` atomically as `{"episode_id":"{{episode_id}}","action":"accept|replay","reason":"<note>"}`, and end your turn.
Frozen: inputs, actions, calibration, robot base, task Goals, video evidence, masks.
Also frozen: composed robot, initial joints, replay mapping. <!-- compose_robot -->

