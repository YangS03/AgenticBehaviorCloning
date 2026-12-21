# Stage-0 triage of candidate recordings (schema ars.video-triage.v1)

We are building a manipulation knowledge tree for robots from real, unscripted human video. Labelling a clip in full detail is expensive, so first you triage a group of candidate recordings cheaply and decide which are worth labelling, and where.

## Inputs (all in this message; do not run commands or read files)
- The attached images, in the order listed below: for each candidate, one or more contact sheets of whole frames over the WHOLE recording, sampled sparsely (the interval is given per candidate). Each tile shows its time in seconds from the start of the recording in its top-left corner. Archival films contain cuts.
- After the images: per candidate its facts (source, licence, duration) and, as secondary context, whatever the dataset says about it (metadata, task labels, captions, narration, machine labels). The frames are the primary evidence; the dataset text is often poor (machine-made, coarse, wrong, or about other parts of the recording); use it only as a hint.
- The clips already labelled in this run and the top levels of the knowledge tree.

## What to decide per candidate
1. What is in it: activity, objects (as classes), materials and their structural classes, hand organisation (one hand, actor plus stabiliser, symmetric bimanual, role swaps, tool use), setting (home kitchen, workshop, outdoors ...), region if visible or stated, view, apparent skill, manipulation density (how much of the time hands act on things), image quality.
2. The best windows to label: each 15 to 60 seconds, cut at contact changes (start shortly before a reach, end after a release), covering the densest and most informative manipulation. For a kept recording shorter than 15 seconds, use the whole recording as one window. Give up to {{max_windows}} windows per recording, non-overlapping, each inside one shot (no cut inside a window for films), using the tile times. Prefer windows that show different things (another material, another hand organisation, a failure and recovery) over repeats of one cycle.
3. Expected new knowledge: which hand-level or task-level knowledge this recording could add that is not already labelled (grasp choice, role hand-over, bracing, in-hand adjustment, tool use, soft matter, liquids or grains, an error and recovery, a sequencing rule, a perception rule).
4. Near-duplicates: whether it repeats a labelled clip or another candidate so closely (same activity, materials and hand organisation) that labelling it adds little; name the duplicate, or write "none".
5. Decision `keep` or `drop`, a `priority` from 1 (low) to 5 (high), and the reason. Drop when the frames show little manipulation, the hands are out of view most of the time, the image is too dark or blurred, or a film shows mostly faces, machines or titles.

## Output
Reply with the JSON (schema ars.video-triage.v1) only: `group` = the group id given below, and one entry in `candidates` for EVERY candidate (dropped ones too), with the candidate id exactly as given. Use "" or [] where nothing applies.

{{context}}
