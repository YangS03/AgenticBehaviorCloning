---
reader: build
mode: resident
stage: build
order: 30
variants: all
values: []
description: Shared by both delegation modes: what workers do and what stays yours, the skeleton they build into, and the merge.
---
# delegation

## Delegation
<!-- need: decision: scene building moves to workers on isolated Git lines; the coordinator keeps robots, card, plan and trials | evidence: front/agent_terminal/session/delegate.py -->
Workers build the scene on their own Git lines, so building does not fill your context. Yours: the skeleton and camera estimates, every brief and merge, and the robots, task card, plan, trials, seal and budgets. After a merge you may adjust objects (move, resize, remove, small look fixes); building beyond the skeleton is the workers' job. The run's profile fixes the delegation mode below.

- `ars_delegate(brief, scope?, frames?, worker_id?, budget_tokens?, timeout_s?)` is the only way to start a worker (ARS tracks its line, permissions and budget). `scope` (`names[]` exact or `prefix*`, optional `region[6]`) is advisory; `frames` are the source-video frame ranges it works from.
- Workers cannot delegate, write scene evidence or run physics; a failed worker never aborts your session.

**Skeleton.** What workers build into and what keeps their work consistent: floor, walls and room bounds, a box proxy per large object (named by its inventory ID, sized and placed from the frames), cameras, robots, and per-frame camera estimates (`evidence/video.json` `cameras`) for the frames workers compare against. An estimate is good when its `[N, "estimated"]` still shows the subject in view, upright, unmirrored, at the source's scale and floor contact; estimates come from points you mark on the frame, so spread them well, and improve the worst `CAM-01` frames when their errors are large. Check the skeleton from above beside a source frame so room proportions and distances match what the frames show. Briefs cite the skeleton instead of new numbers, list the frame IDs that have an estimate (only those can be compared) and name the mismatches you leave.

**Merge.** The merge preview is where the workers' physics is checked: entity and file diffs, conflicts, out-of-scope edits, changed neighbours and a MuJoCo delta (new penetrations, lost support, unstable settle—small free-prop settle shifts bake on merge, never freeze props). Until a worker is merged you can continue it on its line (`ars_delegate(worker_id=..., brief=...)`); after, fix small things yourself and give larger work to a new worker. Merge every finished worker; a failed merge blocks no other. While workers build, keep your checks to quick `ars_checks --id <item>` on what you revise; broad checks are for the merged scene.
