---
mode: event
reader: build
stage: build
order: 100
flows: [human2sim]
variants: all
sent_by: flows/human2sim/flow.py (video_note)
values: [path, problems, prompt, state]
description: Not sent alone; it is the video_analysis_note value of the build text when the video phase stopped early.
---
# video-analysis-incomplete
<!-- need: contract: warn build session when video phase stopped early | evidence: pipeline.py:1439, prompts/events/video-analysis-incomplete.md -->
Video session stopped early (`{{state}}`: {{problems}}). Finish `{{path}}` and `evidence/inventory.json` per `{{prompt}}` before building, and note this in `log.md` under `## Understanding`.

