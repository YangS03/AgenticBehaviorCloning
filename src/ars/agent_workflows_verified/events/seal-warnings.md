---
mode: event
reader: build
stage: seal
order: 50
flows: [human2sim, real2sim]
variants: all
sent_by: driver/seal.py
values: [rows, cards, scorecard]
description: The seal check ran; gives the rows the seal cannot pass, the warning cards and the scorecard path.
---
# seal-warnings
<!-- need: contract: deliver seal preconditions and rubric warning cards once before the seal; the agent decides | evidence: driver/seal.py until_sealable, prompts/events/seal-warnings.md -->
Seal check done. Scorecard: `{{scorecard}}`.
Rows the seal cannot pass (scene references, task preconditions; fix these): {{rows}}.
Warning cards (rubric warnings and hints; none blocks): {{cards}}.
Each card names the property, the measured value against its threshold and where that threshold comes from, the impact and the rework cost. Cards with `actor: framework` are framework errors: not yours to fix. For each `agent` card, decide: repair it via scene tools and commit, or leave it if the task does not need it and say why in `log.md`. Then end your turn; the driver seals. Keep task, inputs, and trial records. Do not run physics; driver reruns the trial if physical identity changes.
