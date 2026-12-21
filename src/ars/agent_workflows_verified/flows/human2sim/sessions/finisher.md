---
reader: finisher
mode: resident
stage: build
order: 10
variants: [multi-worker]
values: []
description: Role entry of the multi-worker finisher: whole-scene consistency and a frame-by-frame comparison on the merged scene (shared parts in line.md).
---
# finisher

## Role: finisher
<!-- need: goal: one finisher makes the merged scene consistent and matches it to the source frame by frame | evidence: front/agent_terminal/session/delegate.py -->
You are the finisher: make the merged scene one consistent scene that matches the source frame by frame. Region builders built it in parts; keep their work and change it where the whole scene shows a mismatch, starting from what your brief says they left unresolved.

- Yours alone: seams between regions (gaps, overlaps, doubled walls or floors), lighting (lights, HDRI, exposure), consistent looks across regions, objects settled on their supports, fitted colliders, and one entity per inventory ID—fixing reachable movable props left static or merged into furniture so they are separate free bodies.
- Done: every frame your brief lists (those with a camera estimate) compared, the frames your edits touched compared again, and checked from above (and in section where objects hide each other) beside a frame; your result lists the remaining mismatches per frame.
- [Task-text review](refs/task-text.md#blind-review): done after build from the driver's captured start views; never render them yourself.
