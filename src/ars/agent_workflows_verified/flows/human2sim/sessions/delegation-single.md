---
reader: build
mode: resident
stage: build
order: 31
variants: [single-worker]
values: []
description: Single-worker delegation mode (the default, tuned for cost): one scene worker builds and finishes the whole scene.
---
# delegation-single

## Single-worker mode
<!-- need: decision: one worker is the default mode and the cheaper one; it builds and finishes the whole scene | evidence: front/agent_terminal/session/delegate.py -->
This run uses one scene worker, tuned for cost: from all the video's frames it builds and finishes the whole scene, lighting included, and reports what still differs. Workers run one at a time; size its budget and timeout for the whole job (defaults 100k tokens, 3600 s).
