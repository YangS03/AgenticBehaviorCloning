---
mode: event
reader: build
stage: trial
order: 20
flows: [human2sim, real2sim]
variants: [single-worker, multi-worker, task]
sent_by: driver/trial.py
values: [driver_notes, knowledge, records, revised]
description: A trial failed; gives its records, diagnostics and the revision file to write.
---
# trial-failed
<!-- need: contract: deliver immutable trial records, diagnostics, and revision file target | evidence: pipeline.py:2164, prompts/events/trial-failed.md -->
Trial failed. Immutable records: {{records}}.

{{driver_notes}}

Judge scene vs policy cause and total fix cost (policy-only keeps physical identity and reuses physics pre-trial checks). Complete the driver's `## Trial` entry in `log.md` below `> driver:` and commit `log.md`.
Re-read `video-analysis.md` and `inventory.json` before revising. <!-- human_video -->
Re-read `log.md` and update `## Objects` if needed. <!-- !human_video -->
{{knowledge}} <!-- knowledge_tree -->
Revise scene, plan, or `task.json`, commit, and write `{{revised}}` with both `plan_id` and `start`. For a fresh trial use `"start":"cold"`. To restore, copy an available start and add its trial number, e.g. `"start":{"from_trial":3,"at_mark":"thirds_aligned"}`. A prose revision request cannot select a checkpoint. Wait for the driver before running physics.
