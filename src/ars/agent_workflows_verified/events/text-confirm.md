---
mode: event
reader: build
stage: trial
order: 9
flows: [human2sim]
variants: all
sent_by: flows/human2sim/flow.py (text_review)
values: [handoff, note, path]
description: A blind task-text review waits for the main agent to confirm its edits or fix a start-view capture failure (HUM-17, advice).
---
# text-confirm
<!-- need: decision: the main agent confirms blind-reader edits against the video or fixes a start-view capture failure for one retry | evidence: driver/trial.py -->
Confirm the blind task-text review `{{path}}` ([task text](refs/task-text.md#confirming)); if it records `no start views`, fix the cameras or scene so the driver can capture them and retry once.{{note}} Commit, rewrite `{{handoff}}` if the plan changed, and end your turn.
