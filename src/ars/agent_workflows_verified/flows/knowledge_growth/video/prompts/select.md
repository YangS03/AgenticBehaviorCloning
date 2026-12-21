# Choose the clips to label next (schema ars.video-selection.v1)

The triage of candidate recordings is below: for each kept candidate its source, activity, materials, hand organisation, setting, region, view, skill, density, priority, expected new knowledge and proposed windows. Choose about {{n}} clips (windows) to label in this round. Do not run commands or read files.

Goal: the knowledge tree should grow as much as possible, so maximise diversity across activities, settings, regions, materials (structural classes), one hand versus two hands, tool use and skill, and favour what the clips already labelled (listed below) do not cover yet. Prefer high-priority windows with dense manipulation. Several windows of one recording are allowed only when they show clearly different knowledge. Respect the per-source quotas (the most clips to take from each source this round; a source whose recent clips added few new nodes has a lower quota).

Rules: `clip` = a new id `<candidate id>-w<k>` (k = the index of the window in that candidate's list, starting at 0); `cand` = the candidate id; `t` = the window [start, end] in recording seconds, taken from the triage windows (you may shorten a window, never lengthen it past 60 s or below 15 s; take shorter recordings whole); `why` = what this clip adds. List every kept candidate you did not choose in `not_selected` with the reason. `diversity_notes`: one paragraph on what the chosen set covers and which gaps remain (activities, materials, settings or hand organisations no source offers).

{{focus}}
## Per-source quotas this round
{{quotas}}

## Clips already labelled
{{labelled}}

## Triage of the kept candidates
{{triage}}
