---
mode: event
reader: build
stage: trial
order: 10
flows: [human2sim, real2sim]
variants: [single-worker, multi-worker, task]
sent_by: driver/trial.py
values: [budgets, plan_id, run_id, scene_revision]
description: A trial started; gives its run id, the candidate and its budget.
---
# trial-start
<!-- need: contract: driver hands live trial run_id, candidate, and budget to agent | evidence: pipeline.py:2092, prompts/events/trial-start.md -->
Trial `{{run_id}}` is running on candidate `{{scene_revision}}`, draft plan `{{plan_id}}`; budgets: {{budgets}}.

The candidate and evaluator are ready. Read the draft (`ars_plan_read`), control only configured robots naming `instance` on every action, and never reload or edit scene/task. Driver ends the trial after the Outcome ([trial](refs/trial.md#running-a-trial)).
Verify driven objects match `<D>/evidence/inventory.json` after every segment. <!-- human_video -->
Verify driven objects match `## Objects` in `log.md` after every segment. <!-- !human_video -->

