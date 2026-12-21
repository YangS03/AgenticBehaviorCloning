---
mode: event
reader: text-review
stage: trial
order: 8
flows: [human2sim]
variants: all
sent_by: flows/human2sim/flow.py (text_review)
values: [by, card, images, path, text]
description: The only text of a fresh blind session (no video) that reviews the task text using driver-captured trial-start views before the first trial (HUM-17, advice).
---
# text-review
<!-- need: decision: every blind reader (worker or finisher) uses driver-captured trial-start views and never renders | evidence: driver/trial.py -->
Blind-read the task text without the video ([task text](refs/task-text.md#blind-review) via `ars_docs_read`); use only the start views below and never open the video or render.
Text: {{text}}
Start views: {{images}}
Open `{{card}}` only after writing your reading; write `{{path}}` with `"by":"{{by}}"` and end your turn.
