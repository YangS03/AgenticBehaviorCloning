---
mode: event
reader: video
stage: video
order: 90
flows: [human2sim]
variants: all
sent_by: flows/human2sim/flow.py (video_session)
values: [path, problems]
description: Sent back to the video session while video-analysis.md misses headings or fields.
---
# video-analysis-check
<!-- need: contract: loop driver sends missing headings or fields back to video session | evidence: pipeline.py:1478, recon_agent/video_analysis.py -->
`{{path}}` (or its companion inventory) is incomplete: {{problems}}. Fix and end your turn.

