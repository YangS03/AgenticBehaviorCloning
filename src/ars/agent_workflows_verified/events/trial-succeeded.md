---
mode: event
reader: build
stage: trial
order: 30
flows: [human2sim, real2sim]
variants: [single-worker, multi-worker, task]
sent_by: driver/trial.py
values: [binding, final, samples, store, trial]
description: A trial succeeded; gives the trial store, binding, samples and the final plan file.
---
# trial-succeeded
<!-- need: contract: hand over trial store, binding, samples, and final plan file target | evidence: pipeline.py:2176, prompts/events/trial-succeeded.md -->
Trial succeeded. Finalize from `{{trial}}` ([finalizing](refs/trial.md#finalizing-and-delivering)).
Store: `{{store}}` | `trial_binding`: `{{binding}}` | samples: `{{samples}}`. Write `{{final}}` as `{"plan_id":"<final sha256>"}` last.

