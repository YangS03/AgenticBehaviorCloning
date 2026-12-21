---
name: task-text
description: The task text the solver gets: drafted from the video, revised on the built scene, blind-reviewed and confirmed.
mode: on_demand
readers: [build, worker, finisher]
stage: build
order: 135
features: [human_video]
---
# Task text

## Two passes
<!-- need: failure: solver text hid Goal conditions, named objects the scene lacks and leaked Goal bounds | evidence: driver/trial.py -->
The solver sees only the task text (card `statement`) and designated cameras' start views; no length cap, stay concise.
- Draft from `## Understanding`: what the person achieves across the video.
- Revise on the built scene: each named object is one visible start object; drop features the scene lacks; state every Goal and keep condition.

## Blind review
<!-- need: decision: every blind reader uses driver-captured trial-start views before the first trial, never renders, never text-only, advice only | evidence: driver/trial.py -->
Before the first trial, the driver resets to the trial start state, captures the solver's start views, and sends them in the review event (never text-only; the reader never renders). Read only the text and those views (no video, source frames, or card), record your reading, then open the card, diff against its Goals, and edit the text. Write `<D>/evidence/text-review.json`:

```json
{"schema":"ars.h2s-text-review.v1","by":"worker","text_before":"","views":[],"reading":{"referents":[],"actions":[],"end_conditions":[],"keep_conditions":[],"ambiguities":[]},"diff":[{"kind":"hidden|referent|leak|contradiction","detail":"","edit":""}],"text_after":""}
```

## Confirming
<!-- need: decision: the main agent, who saw the video, confirms each edit against the person's intent | evidence: driver/trial.py -->
You saw the video; the reader did not. Judge each edit for drift from the person's intent (the fix may belong in the scene or Goal), add `"confirmed":{"text":"","decisions":[{"diff":0,"verdict":"kept|reworded|reverted|scene|goal","why":""}]}`, and adopt that text as card `statement` and `task.json` `text`.
