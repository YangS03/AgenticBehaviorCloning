---
reader: video
mode: resident
stage: video
order: 20
variants: all
values: [analysis, budgets, inputs_dir, inputs_summary, module, records_dir, scene_root]
description: The video session (no ARS tools) that writes video-analysis.md and the object inventory before the build.
---
# video

## Task
<!-- need: goal: extract unbiased video observations and canonical object inventory before build | evidence: recon_agent/video_analysis.py -->
A person performs a task in a video that a robot will later repeat in simulation. Inspect the video and write two files: `{{analysis}}` (steps, work sites, appearance) and `{{records_dir}}/evidence/inventory.json` (canonical object and contact inventory). Build nothing yet.

- Summary: {{inputs_summary}}
- Inputs (read-only): `{{inputs_dir}}` | Scene root: `{{scene_root}}` | Budget: {{budgets}}

## Inspect the video
<!-- need: contract: how the session sees the video (strip, exact frames) | evidence: scene_tools/rec.py video -->
- Strip: `"$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.rec video strip <video> --scene {{scene_root}}` (`<video>` relative to inputs). Open the timestamped JPEG at JSON `path`. Both commands take `--crop x0,y0,x1,y1` (0–100%).
- Frames: `"$ARS_PYTHON" -m ars.agent_workflows_verified.scene_tools.rec video frames <video> --t0 <s> --t1 <s> --count <n> --max-side <px> --scene {{scene_root}}`. Alternatively use `--step-s <s>` (includes the end) or replace times with inclusive `--f0 <frame> --f1 <frame>`. JSON `path` points to `index.json`. Each `frames[]` row gives `frame`, `t_s`, and `file` relative to the index directory.
- Goal: the person's aim and end state understood, and every action and hand contact accounted for with counts and measurements (look denser around contacts).

## Write `{{analysis}}`
<!-- need: contract: the five headings the driver checks and the build reads | evidence: flows/human2sim/checks/video_analysis.py -->
Plain Markdown with five `## ` headings in order, citing `index.json` frames and `inventory.json` IDs:
- `## Understanding`: 1-2 sentences on what the person achieves, then one bullet per changed object (where/how it ends, named by other objects), marked intended or incidental (bumped, nudged, left mid-motion, cut off by the clip end); note quality conditions kept while acting (level, upright, contact held, nothing spilled).
- `## Steps`: numbered in video order (`Frames <first>-<last>`, action, measurements, `objects: <id, ...>`, `contacts: <c1, ...>`, and `End state:` one camera-judgeable sentence about objects, never a person/hand).
- `## Work sites`: where the person stands still (citing object IDs) and each walk/turn between sites (frames, rough distance, turn angle).
- `## Appearance`: how the scene looks, so the simulation can match it: light sources (lamps, windows, sky) and their direction, shadow softness, colour temperature from white surfaces, overall brightness, and the main surface materials, citing frames.
- `## Open questions`: unsettled details (occlusions, unclear counts).

## Write `{{records_dir}}/evidence/inventory.json`
<!-- need: contract: the inventory the card, scene and plan cite | evidence: flows/human2sim/checks/video_analysis.py (ars.h2s-inventory.v1) -->
Valid JSON (`ars.h2s-inventory.v1`, fields as in the example): unique snake_case `id` per distinct movable item (never lump props into one ID; reused by card, scene, plan), `role` (`touched`, `driven`, `support`, or `background`), `frames.seen` (and `frames.end` if changed), rough `size`, `parts`, `physics` (`fixed` only for structure, fixed furniture or fixtures), optional `driven`, and all hand-object `contacts[]` (including incidental touches, and holds already under way in the first frame).

```json
{"schema":"ars.h2s-inventory.v1","objects":[{"id":"bottle","label":"screw-top bottle","role":"driven","frames":{"seen":[12,340],"end":[1180]},"size":{"extents_m":[0.07,0.07,0.14],"level":"inferred","cue":"hand width","uncertainty_m":0.01},"parts":[{"id":"cap","joint":"screw","travel":"~1.5 turns"}],"physics":["rigid"],"driven":{"by":"right hand","how":"twist cap off","must_not":"tip over"}}],"contacts":[{"id":"c1","frames":[400,520],"hand":"right","object":"bottle/cap","change":"cap separates","relation":"other","target":"bottle","role":"core","why":"open bottle"}]}
```

End your turn when both files are complete. The driver checks the five headings, step frames and `End state:` lines, and the inventory: schema, a non-empty `objects` list with unique snake_case `id`s and valid roles, and each `contacts[].object` naming an `id` or `<id>/<part id>`.

