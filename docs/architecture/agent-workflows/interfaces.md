# Real2Sim interface contracts

## Comparison and outputs

| Signature | Inputs, result and side effects |
|---|---|
| `compare.compare_arrays(photo, rgb, seg, names, keys)` | photo/rgb non-empty uint8 (H,W,3); seg a 2-D integer array of rgb's height and width; names maps label to name; keys a list of Key. Returns objects/score/stretch/lines plus internal pairs/fitted; writes nothing. Invalid images/seg, duplicate key names, or a tolerance that is not finite or not in [0,1] raise ValueError |
| `comparison.run(photo_path, render_path, segmentation_path, names_path, key_texts, context, *, frame_path=None)` | Explicit paths; the NPZ is loaded without pickle and holds only `seg`; labels and names in names are each unique. Parses keys, records the SHAs read in the same pass and the original image sizes; an optional frame is validated with `validate_frame` and only linked by identity. Writes beside.png/overlay.png/comparison.json/manifest.json and returns `ars.real2sim-comparison.v1`. On failure writes an INCOMPLETE failure.json and re-raises; never overwrites existing outputs |

`Key(name, colour="", seed=None, tolerance=0.)`; `parse_key(text)` accepts `name=red`, `name=#rrggbb~0.2`, `name=@x,y`, `name=red@x,y`. A seed is a photo pixel (x,y). Named-colour thresholds and aliases are fixed in [compare.py](../../../src/ars/agent_workflows_verified/scene_tools/compare.py); tolerance=0 keeps the original algorithm (hue band .06 for colours, value band .18 for greys), not one uniform distance. parse_key checks syntax and colour; ranges are checked in compare_arrays. `Key.describe()` returns a description.

Pure numeric helpers (they write nothing; callers must meet the array contract above): `photo_mask(photo,key)` returns a bool mask (one opening, seed connected component / 30 px neighbourhood search, out-of-range seeds clamped); `sim_masks(seg,names_by_id,wanted)` returns name to mask/None; `mask_stats(mask)` returns bbox/centre/area/pixels or None; `compare_masks(photo,sim)` returns IoU / offset px / size ratio; `fit_photo(photo,width,height)` returns bilinear-resized RGB and the unrounded stretch; `fit_mask(mask,width,height)` resizes nearest-neighbour; `outline(mask,thickness=2)` returns the outline; `overlay(photo,pairs)` returns a copy (photo yellow, simulation cyan); `advice(name,reading,frame_width,key=None)` returns advice.

score is the mean IoU of measured photo objects (4 decimals), 0 with no key; stretch has 3 decimals. measurement is MEASURED/PARTIAL/UNMEASURED by missing objects; a score never stands in for success. `observation_origin` is always `external_images_not_attested_by_worker` and `observation_receipt` is null.

## Iteration and gates

`load_iterations(path)` reads `ars.real2sim-iterations.v1` (`revisions` non-empty) and returns the parsed revisions. Unknown fields, graph, invalid numbers or structure raise ValueError; IO errors propagate.

| Revision field | Default / constraint |
|---|---|
| config | Required non-empty path, relative to the script directory |
| steps | 60; non-bool integer in [1,10000], control steps |
| settle_mm | 2.0; finite non-negative endpoint drift threshold in mm |
| objects | []; distinct non-empty names; empty checks every body |
| penetration_mm | Default None (not checked); if given, finite non-negative, measured before stepping |
| reference | Only absent or null; a non-null value raises ValueError before any worker starts |

`run(script, context, *, workers)`: `workers` is the injected worker port; `start(config, index)` returns `(revision, ready worker)`. The CLI injects `app.runtime.session.process.RevisionWorkers(worker_python, context, device=...)` (`prepare_revision` + `WorkerProcess`); the workflow itself imports neither runtime nor project (layering rule). Writes `iteration-NNNN.json` per attempt and a batch manifest, returns `ars.real2sim-iterations-result.v1`, and closes every worker it owns on exit. A candidate replaces the old worker once it starts and takes its first snapshot; a failure before that is REJECTED and keeps the old one; afterwards a physics/observation error is FAILED_AFTER_ACTIVATION and a threshold failure CHECK_FAILED, neither restoring the old worker. Every attempt is recorded; COMPLETE needs every row CHECKED and closure CLOSED; a script or outer error writes failure and re-raises. The CLI prints ars.real2sim-iterations-receipt.v1. Read `receipt_path` for the complete batch or pass --full-stdout to print it.

check_rest validates both snapshots and checks translation drift for selected rigid/joint bodies with matching scene and generation identity. It warns about skipped deformable state. With no selected rigid/joint bodies, rest is SKIPPED (ok: null); other checks still determine the iteration verdict. drift_mm is rounded to two decimals after threshold comparison. With penetration on, `run` adds a penetration check (MEASURED and worst depth at most the threshold).

Kept gate helpers with no production caller: `check_camera(camera,photo)` uses the unrounded `abs(photo_aspect/camera_aspect-1)<=.02`, not the 3-decimal stretch; `visual_acceptance(comparison,threshold)` is True only for MEASURED, no missing object and score at least the threshold; threshold 0 still rejects unmeasured objects.

`OnlineEvaluator(goal, *, budgets=None, articulations=None)(sample, *, usage=None)` returns `{done, success, reason, coord}`. One evaluator per step or episode; samples are state dicts with worker_session_id and a nondecreasing step; `reset()` before a new episode or worker/generation. Supply matching-generation articulations and joint_q for object joints; never splice later snapshots. Pass cumulative usage and task budgets with sim_steps capped by max_steps. Terminal priority is diverged, success, budget; the first terminal coord is kept. The caller stops physics/sessions. `hold_for` uses sample time.

## Scene reconstruction

Entry points (`<M>` = `python -m ars.agent_workflows_verified.scene_tools`):

| Entry point | Arguments |
|---|---|
| `<M>.rec init` | `[scene_root] --env <env.json> [--inputs --manifest --output-root] [--scene-id] [--eval-root --purpose] [--ground-height] [--ground-truth]... [--view-mode view\|edit] [--no-view]` |
| `<M>.rec script\|edit\|note\|review\|replay` | `script <file.py> [--base] [-m] [--input]... [--no-check] -- <args>`; `edit -m [--base] [--no-check]`; `note -m`; `review --id --target --verdict pass\|fail\|n/a --by [-m]`; `replay --into [--output-root] [--gate]`; all take `--scene` |
| `python -m ars.agent_workflows_verified.driver.checks --profile <id>` | `[--scene] [--only static,mj,scan,ars,overlay,...] [--no-scorecard] [--phase all\|pre-trial] [--id] [--shared-only] [--robot-evidence] [--reuse] [--world-request DEVICE] [--world-results DIR] [--world-job JSON]`: the shared checkers and the scorecard (`checks.run.main`, `scorecard.main`) judged with that profile's rubric; the world options are the `ars_checks` tool's (checks/world.py) |
| `<M>.render` | `shot\|check\|camera-from-frame\|export-blender\|ars-appearance ...` ([docs/render](../../specs/offline-render.md)) |
| `<M>.view` | `start\|refresh\|reload\|stop\|status [--scene] [--port] [--mode view\|edit] [--agent-terminal [DIR]] [--agent-env NAME]...` |
| `python -m ars.agent_workflows_verified.driver.agent_run` | `--runner --prompt --cwd --record [--scene]... [--scene-search] [--[no-]trace] [--timeout-s] [--trace-mapping] [--watch]... [--[no-]trace-files\|reads\|python-hook]` |
| `python -m ars.agent_workflows_verified.driver.trace.recorder`, `.trace.viewer` | `import ...`; `<archive or dir> [--host] --port` |

`checks.run.checker_module(name)` resolves a checker name to its module lazily (an explicit table, no dynamic import).

**Workspace** (`<scene>/.recon/`, ignored by the scene repository): `workspace.json`, `trajectory.jsonl`, `blobs/`, `view.json`. Per-commit results go to `<output root>/runs/<scene_id>/<commit[:12]>/` (`verdicts/<module>.json` etc.); script outputs to `<output root>/work` (`RECON_OUT`). The scene is found from `--scene`, else `RECON_SCENE`, else the current directory upwards. `workspace.json` schema:

- `scene-recon.workspace.v2` (written by `rec init`); a `rubric` key older workspaces carry is ignored.
- `scene-recon.workspace.v1` (read only).

Events carry `actor` from `RECON_ACTOR` (default `user`; `agent_run` sets `agent:<id>`, whose reviews never count); `rec init` records `agent_run` from `RECON_AGENT_RUN`.

**Rubric**: the checkers and the scorecard judge with the caller's rubric (`Context(scene, rubric)`, `scorecard.build(ws, phase, rubric)`; `rubric/loader.py` `ForChecks`: items, not_applicable, thresholds). Nothing pins, versions or fingerprints it; verdict files and scorecards are stale when the tree changed.

**Scripts** run with cwd = scene root and `RECON_SCENE`, `RECON_INPUTS`, `RECON_CAMERAS`, `RECON_SCAN`, `RECON_OUT`; PYTHONPATH is the source root holding the `ars` package (plus the import aliases for [old recorded scripts](recon.md#old-recorded-scripts)). The package `lib` module is their library.

**Front end**: `view` keeps `view.json` (`scene-recon.view.v1`), sets `RECON_VIEW_RUN` in the editor process, passes `ARS_AGENT_TERMINAL_*` and `ARS_RENDER_APPEARANCE`, and waits for `ars.editor-http-ready.v1`.

**MCP**: `ars.recon.*` tool names are reserved for thin wrappers over these modules (not yet implemented).
