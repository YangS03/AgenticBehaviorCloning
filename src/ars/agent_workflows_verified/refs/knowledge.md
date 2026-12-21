---
name: knowledge
description: The knowledge library and the task behaviour tree (only with the knowledge tree).
mode: on_demand
readers: [build, worker, builder, finisher]
stage: build
order: 150
features: [knowledge_tree]
---
# Knowledge library and task tree

## Knowledge library <!-- knowledge_tree -->
<!-- need: contract: scoped query tools and read-only rules for the knowledge tree | evidence: front/agent_terminal/tools/knowledge.py:167,184,206 -->
Query the world-knowledge tree in English in stages, never whole: ars_knowledge_browse (optional id; omit for top branches, no under), ars_knowledge_get, ars_knowledge_search and ars_knowledge_applicable (require under and `limit <= 20`), and ars_knowledge_sample (requires under and `count <= 20`). Useful branches: 1.2.3.8.1 density, 1.3.3.4.1 sliding friction, 1.5.1 modelling, 4.5.5.1 relocation. Advisory only; never edit during a run.

## Task tree record <!-- knowledge_tree -->
<!-- need: contract: ars.h2s-bt.v2 schema, validation CLI, and revision history checked by HUM-08..10 | evidence: guides/human2sim/tree.md, reference/tree.md, HUM-08 -->
Write `<D>/evidence/bt.json` (ars.h2s-bt.v2) via shell (never commit): one node per scored card step in order, plus a free node per dropped step. Keep sub-goals visible from designated cameras (ars_view_change measures visibility as guidance); HUM-10 checks that kept conditions match linked plan done_when Goals and follow step order. Check: `"$ARS_PYTHON" -m {{module}}.bt check --scene <root>`.

```json
{"schema":"ars.h2s-bt.v2","task":"place object on shelf","revision":1,"reasons":{},"nodes":[{"id":"a","title":"object on shelf (front cam)","effect":"2.1.1","purpose":"goal","pre":[{"vocab":"1.3.2","name":"on","args":["object_a","table"]}],"post":[{"vocab":"1.3.2","name":"on","args":["object_a","shelf"],"goal":{"kind":"object_link_axis","subject":"object_a/base","frame":"shelf/board","index":2,"lower":0,"upper":0.01}}],"constraints":[{"name":"approach","text":"side","level":"observed","cue":"frames 40-60"}],"attributes":{"post":{"label":"keep","reason":"result"},"order":{"label":"keep","reason":"single"},"hands":{"label":"free","reason":"any"},"grasp":{"label":"free","reason":"any"},"path":{"label":"free","reason":"any"},"timing":{"label":"free","reason":"unscored"},"constraint:approach":{"label":"free","reason":"any"}},"steps":["place"]}]}
```

- effect: knowledge id under 2 (level >= 3) or `gap:<tag>`. purpose: goal or id under 3.2.
- Condition {vocab, name, args, goal?}: vocab at/under 1.3 or 1.4; if no Goal fits, use `{"gap": "missing-predicate", "text": "<visible change>"}` (never substitute an invisible check).
- Revision >= 2: bump revision, fill reasons, run `"$ARS_PYTHON" -m {{module}}.bt diff --old <prev> --new <D>/evidence/bt.json --history <D>/evidence/bt-history.jsonl`, paste `bt revision <n>` into log.md.

## Gap tags <!-- knowledge_tree -->
<!-- need: contract: gap taxonomy checked against log.md by HUM-08 and HUM-09 | evidence: guides/knowledge.md:17-26 -->
Each `gap:<tag>` in bt.json needs a log.md line `gap:<tag> <what is missing>`: no-entry (no matching effect/purpose), wrong-entry (preconditions differ), no-candidate (no library method or fixed base unavailable), missing-predicate (no Goal predicate fits), missing-constraint (condition already holds in a matching sim).
