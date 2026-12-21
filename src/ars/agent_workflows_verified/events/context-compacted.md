---
mode: event
reader: build
stage: any
order: 70
flows: [human2sim, real2sim]
variants: all
sent_by: driver/editor.py
values: []
description: The context was compacted; tells the agent to re-read what it lost.
---
# context-compacted
<!-- need: failure: compacted context loses earlier reference details | evidence: pipeline.py:602, prompts/events/context-compacted.md -->
Context was compacted. Re-read only the reference docs your next step needs via `ars_docs_read`.

