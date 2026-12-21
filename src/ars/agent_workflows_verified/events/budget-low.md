---
mode: event
reader: build
stage: any
order: 60
flows: [human2sim, real2sim]
variants: all
sent_by: driver/session.py (budget_low, from driver/editor.py)
values: [caps, left, used]
description: A budget fell below 20% left.
---
# budget-low
<!-- need: contract: warn agent when 80% of budget is spent | evidence: session.py:370-382, prompts/events/budget-low.md -->
Budget low: {{used}} of {{caps}} used ({{left}} left). Finish the current layer, commit, and leave room for a trial and seal, or hand over blocked ([blocked](refs/trial.md#finalizing-and-delivering)).

