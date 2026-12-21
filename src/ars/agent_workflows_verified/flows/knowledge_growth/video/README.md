# Video pipeline (knowledge_growth/video)

Turns human manipulation video into knowledge-tree nodes without a human step. Code only passes work between model calls; how to
look at a video is written in the prompts.

`<video>` below is `python -m ars.agent_workflows_verified.flows.knowledge_growth.video`.

## Stages

| Stage | Who | What |
|---|---|---|
| discover | `adapters.py` on the frame host | recordings of each source folder, licence, dataset annotation as timed text; auxiliary renders are skipped |
| pick | code | recordings for the footage budget, spread over sources and task groups |
| triage | model | contact sheets of each recording: keep or drop; one whole clip under 15 s, otherwise up to three windows of 15–60 s |
| select | model | a varied set of clips per round, with a quota per source |
| analyse | model and `tools.py` (`frames`, `annotation`) | one analysis per clip (`ars.video-analysis.v2`), checked by `qc.py`, with one retry |
| cluster | model | the cards of a round, one rule per cluster |
| judge | model | each cluster is new, refines a node, exists or is off scope |
| attach | model and kx tools | writes the nodes under the lock of the tree |
| cite | code | each clip becomes a source card (`vid-<clip>`); every node cites clip and time range |

Models see whole frames only, and the annotation comes after the frames. Rules name classes of objects, without numbers or brands.

## Configuration

`config.json` holds models, effort, prices, hosts, tree root, budgets and thresholds. **Fill `models` first; every model is null by
default.** Use your own copy with `--config` or `ARS_KNOWLEDGE_VIDEO_CONFIG`.

| Key | Meaning |
|---|---|
| `frame_host` | `ssh`, `python`, `src` and `repo` of the host with the frames and the tree, or `"local"`; `max_connections` is 6 by default |
| `tree.root` | the live tree |
| `sources`, `derived` | media root; root of the unpacked files and the ledger |
| `rounds.clips_per_round` | clips per round, also the batch size of `grow` |
| `credits_per_mtok` | price per model |
| `codex_backend` | `"api"` uses the `codex_api` connection of the host, otherwise the user's Codex account. A failing api call is retried; after `codex_api_fallback_s` (300) the run switches to the account unless the connection says `"account_fallback": false` |
| `judge_queue` | `{max_credits, parallel}`: review the queued proposals at the end of a one-shot or `--reattach` run |

## Run

The pipeline runs on the host with Codex; frames stay on the frame host.

**In one run:**

```sh
<video>.pipeline --run RUN --config C.json --hours 10 [--clips N] [--per-round N] [--rounds N] [--only SOURCE ...]
```

**In two steps.** Labelling only writes analyses; the tree grows when `grow` reads them, so follow every label run with a grow run.

```sh
<video>.coverage --domains DOMAINS --catalogue files.jsonl --labels OLD_RUNS --out list.jsonl --shortfall shortfall.jsonl
<video>.pipeline label --videos list.jsonl --outline outline.txt --config C.json --out labels --frame-host FRAME_HOST
<video>.pipeline grow --labels labels --run GROW_RUN --config C.json
```

- `coverage` plans three clips per leaf of a domain tree and lists what is missing. A hand-made list works too; filter it with
  `<video>.ledger covered --config C.json`, which reads candidates on stdin and prints the ids that are already labelled.
- `outline.txt` is the saved outline of the tree. `--frame-host local` decodes on the same host.
- For media on a client, `<video>.stage_laptop --videos list.jsonl --outline outline.txt --config C.json --job JOB` prepares a job
  directory, and `launch-label.ps1 -Job JOB -Once PATH_TO_ONCE_PS1` runs it.
- `grow` needs only the analyses and SSH access to the tree host. Keep `cluster.max_cards` near 40.

**Queued clusters.** A cluster that could not be placed (parent full, budget used, write rejected, paused) stays queued. Try again
with `<video>.pipeline --run PASS --reattach RUN ...`; `--only-outcome NAME` limits the pass to one reason and `--retry review`
includes clusters sent to review.

## Resume, pause and stop

- Repeat the command with the same output directory. Final clips and finished stages are reused.
- A file `STOP` in the run directory ends the run before the next round.
- A file `ATTACH_PAUSED` beside the run directory lets rounds continue without writing to the tree.
- `--replace-saturated` replaces sources that no longer add nodes with fresh recordings.
- A `grow` run that crashed while attaching leaves its keys in the state `attaching`. Compare the manifest, the kx logs and the
  tree before you change such a key: to `claimed` when nothing was written, to `done` when all work is verified.
- A grow run resumed after a crash sends the cluster requests of the broken round again and pays for them again.

## Files

| File | Content |
|---|---|
| `videos.jsonl`, `list.jsonl` | label input, one window per row: `video`, `t` [start, end] in file seconds, `source`, `licence`, `domain`, `annotation`; optional `local_video`, `bytes`, `sha256`, `existing_analysis` |
| `labels/labels.jsonl` | one row per clip with `status` and the relative path of the `analysis`. `grow` reads only `final` rows. Copy `manifest.json` with it |
| `RUN/manifest.json` | `ars.video-pipeline-run.v1`: tokens, credits and time per step, clips, clusters, verdicts, written nodes |
| `<derived>/labelled-windows.sqlite` | windows already labelled, so that no window is labelled twice (`--allow-relabel` overrides) |
| `<tree>/video-labels.sqlite` | owner and state (`claimed`, `attaching`, `done`) of each label key, so that two runs never attach the same clip |
| `<tree>/sources.jsonl` | one source card per clip |

Times on a card are relative to the clip; `window_s` and `episode_range_s` are seconds in the video file. Look up the labels of a
video with `ars knowledge video labels --video FILE --episode N` or `--source vid-<clip>`.

## Clips for human2sim

```sh
<video>.pipeline clips --labels DIR ... --catalogue files.jsonl --sources ROOT --out OUT --location LOCATION --config C.json
```

Uses first-person recordings of people only. Spans with a shot cut, much walking, or a state change of liquid, grains, paste or
living matter are dropped. The model then chooses complete tasks. Each `OUT/<clip>/input/` is a `video-human-single` input with the
media and a generic `task.md`; the task sentence and the source stay in `selection.json`. OUT also holds `SHA256SUMS` and
`registry-entry.json` for a dataset registry. To plan whole recordings for this purpose, use
`<video>.coverage --h2s-share N --h2s-max-s S`.
