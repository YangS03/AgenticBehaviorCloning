# Seal contract for framework code

For developers who change code that writes into a scene repository, its `evidence/`, or a
pipeline run. The seal judges every committed file, including the ones the framework wrote. No rubric item blocks:
a framework record that breaks an item becomes a warning card with `actor: framework`, which the agent
cannot repair, and the run seals with it on record.

## 1. The seal flow, in order

Driver: the flow's `recon` ([human2sim](../../../src/ars/agent_workflows_verified/flows/human2sim/flow.py), [real2sim](../../../src/ars/agent_workflows_verified/flows/real2sim/flow.py)) → [seal.py](../../../src/ars/agent_workflows_verified/driver/seal.py) `until_sealable` → `seal_gate` → `recon_result`, then the `seal` stage.

1. **Trial and identity.** Before each trial the driver computes the scene's *physical identity*
   ([base/project/bundle.py](../../../src/ars/base/project/bundle.py) `evidence_identity(repo, commit, work, robot_manager=RobotManager, live_sources=True)`) and
   stores it with the trial (`trial-NNNN.json` `physical_identity`; agent trials also in the candidate record).
2. **Bind (agent trials).** `bind_trial` refuses when the identity at the scene HEAD differs from the trial's, or when
   the trial's task/outcome bytes changed. It then writes `trial['binding']` = {`physical_identity`, `scene_sha256`,
   `commit`, `tree`, task/outcome/samples refs}.
3. **Final video (VIS-09).** `final_video` runs `ars render-final <scene> --samples <trial samples> --samples-sha256 <trial digest> --commit HEAD`
   into a run directory, copies the files into `evidence/final/video/`, calls `final_video.scene_relative(scene)`
   (summaries only) and commits with `driver_commit`. The binding moves to the new commit (only `evidence/final/`
   changed). A committed render of the same samples is kept when nothing outside `RECORD_CHANGES`
   ([scene_tools/video_cache.py](../../../src/ars/agent_workflows_verified/scene_tools/video_cache.py)) changed since: a reseal does not re-render it.
   The render starts early: when a trial or replay succeeds (GPU profiles `agent`/`replay`) the driver starts
   render-final of HEAD in the background under one `gpu_slot`, while the agent finishes its turn. `final_video`
   uses that render when the samples are the same and nothing outside `RECORD_CHANGES` changed since its commit;
   otherwise it cancels it (process tree killed) and renders again. A leftover early render is cancelled when the
   stage ends. Before the first frame, the render plan passes the same VIS-09 input checks as the final record.
   A standalone scene requires the successful trial's samples digest. The stage reuses completed camera segments
   under `.final-video-cache/` beside the output directories. Each chunk draws the remaining cameras together.
   With `--mode scene` there is no trial and no video: `final_stills` renders the settled scene into
   `evidence/final/stills/`.
4. **Seal gate on HEAD.** The driver publishes the trial evidence into the check run (`checks/seal.py` `publish_trial`;
   replay refs; `attempts`), runs every seal-gate check module on the HEAD commit (`--phase all`), adds the
   human2sim checkers (`own_verdicts`) and `reference_errors`. `Session.warning_cards` turns every `fail` or `unknown`
   of an applicable `warning`/`hint` item (not `report_only`, module ran) into a warning card (id, level, property,
   target, verdict, measure, threshold and its source, where, impact, actor, rework cost, reason, fix, doc). Only
   scene reference errors and physics that diverges at rest keep the gate open (`gate['reasons']`); with `--mode scene`
   task preconditions do too. The agent gets the cards
   once (`seal-warnings`) and decides: it may edit (an edit that moves the physical identity means a new trial and a
   restart from step 1) or end its turn; the driver then seals with the cards on the scorecard.
5. **Pack and seal.** `recon_result` packs the plan store and the `.arsrecon`; the `seal` stage runs
   `ars scene seal <recon> --commit <gate commit> [--plan <plan_id>]` (`bundle.seal`). Seal reads the commit with
   `git archive`, runs `package_errors` over the payload again and raises on any error, then validates and writes the
   read-only `.arsscene`. `log.md` is never sealed (`RECORDS`). The rest check is the record the pre-trial check used
   (same tree, `PHY-02.rest_s` simulated seconds): seal writes its settled poses and answers
   `rest {verdict, reason, findings, horizon_s}` (`base/process/stability.py` `rest_answer`). `fail` names each object with
   its measured value and limit and `incomplete` says how far a check got; both seal. Diverged (non-finite) physics
   raises. The sealed file keeps the answer (`ars.scene-rest.v1`, `sealed_scene.read_scene_rest`), as does the recon's `sealed`
   record; the run summary shows it at `stages.seal.result.rest` and, unless it is `pass`, in `warnings`.

**Trial evidence in the check run.** Use the writable directory printed after `outputs:` by `ars_checks` for the
current commit. The pipeline episode directory is read-only. `<outputs>/inputs/task.json` holds the agent's `plan {store, plan_id}`,
`rule_reasons` keyed by rule id and `hint_review`, the driver's `robots` rows (`publish_robots`: hashed `prepare`, `ir`,
`assembly`, `initial_contacts`; assembly, computed from the scene pack at the check, binds arm/gripper/mount sources and matching
`reference`/`assembled` `mount_transform`, `joint_mapping`, `tcp`; contacts bind scene_sha256, all robot names,
exclusions, `complete: true` and `penetration_m`, each robot against itself only) and, at the seal, `publish_trial`'s
`plan` (the plan selected for sealing) and `driver_trial`: the binding (`plan_id`, `task_sha256`, `outcome_sha256`,
`physical_identity`, `scene_sha256`, `commit`, `tree`) plus hashed `task`, `outcome` and `samples` refs to the
editor's `episode-<id>-*` records. There is no agent-written trial file: EFF-01 reads the samples (every Newton state
array finite), PHY-09 their `run_health` (peak contact depth reported), RBS-01/02 roll the bound task out with idle
robots (`checks/probes.py`), RBS-05a evaluates each Goal leaf on them, TSK-03 matches every plan key pose against them
(`world/robots/ik/key_poses.py`: forward kinematics of each robot's prepared model at the recorded joints, placed by
the recorded root body, over its TCP frames; IK from the recorded joints at the nearest state). Hand fingertip frames that are not one-to-one position servos cannot be prepared for IK: TSK-03 is then
a checker error. Nothing blocks sealing: unknowns and fails are warning cards; a framework error (checker crash, no
verdict, unset threshold, an item whose checker ships later: `not judged: `) is a framework row, never shown to the
agent as its own.

**TSK-01 binding** ([checks/task.py](../../../src/ars/agent_workflows_verified/checks/task.py) `driver_trial_check`): the binding's
`commit` must equal the checked commit, `scene_sha256` the trial task's, the task/outcome hashes must match, and
`evidence_identity` at HEAD must equal `binding.physical_identity`. A replay trial (`replay_check`) needs the replay
task's `scene_sha256` to equal the current `scene.json` bytes.

**Reseal** (`pipeline run --reseal`, `Pipeline.reseal`): only for a recon stage in state `failed`, `budget` or
`framework_error` whose last trial succeeded, and only when the HEAD identity still equals that trial's identity. It
appends a driver line to `log.md`, binds, and runs the seal gate once; the cards are recorded and the run seals. A record that is part of the
identity therefore cannot be repaired by a reseal (repairing it moves the identity), and a current final video is
not rendered again (step 3).

## 2. Items framework records must satisfy

Every item is a warning, hint or report, and none blocks. The items below
judge files the framework itself writes; a fail on them is a framework bug the agent cannot repair (its card says
`actor: framework`). What each demands of files the framework writes:

| Item | Demand on framework-written files | Code |
|---|---|---|
| GEN-06 `revision/package` | `package_errors` over every tracked file is empty: no absolute, `~`, `$`/`%`, `file:` or URL path, no `..` escape, no missing file, no symlink. Checked in every string of a `.json`/`.jsonl`/`.gltf` file that looks external (any key), in relative strings under `EVIDENCE_PATH_KEYS` in `evidence/`, and in MJCF/URDF/OBJ file references | `base/contracts/scene/repo.py` `package_errors`; `checks/final.py` `package` |
| GEN-06 `revision` (report only) | Every tracked file is referenced: `scene.json`, packs, robot manifests and the files they reference, `log.md`, `evidence/*.json`, files a sidecar or record names | `checks/static.py` `inventory` |
| GEN-07 | `log.md`: each non-driver-only trial has `## Trial <n>: <state>` with the driver line `> driver: run <episode_id>; ...` | `driver/trial.py` `log_trial`, `checks/final.py` `check_log` |
| VIS-09 | `evidence/final/video/final_video.json`: schema `ars.recon-final-video.v1`; `profile` one of `final_video.PROFILES` (`nyx`, `ovrtx`, `ovrtx_small`), `renderer` and `settings` those of that profile; `speed` = `final_video.speed(trial_duration_s)` (time-lapse to at most `max_video_s`) and each file named `final_video.video_name(camera, speed)`, the summaries at that speed; `samples_sha256` of the bound trial; `videos` = the overview and robot cameras in rig order, sizes from `fitted`; each `video`/`summary` a bare file name committed beside the record; each summary's `video_sha256` and `renderer` match; its look commit differs from HEAD only in `RECORD_CHANGES`; `content_frames` present | `checks/final.py` `seal_videos`, `check_render` |
| VIS-10 | Comparison stills are committed under `evidence/final/` and are stills of a ray-traced render summary | `checks/final.py` `check_alignment` |
| TSK-01 | Trial task/outcome/samples refs resolve and hash-match; identity unchanged since the trial | `checks/task.py` |
| HUM-20 | `evidence/robot_draw.json` repeats from its seed; the scene robots are the drawn pack (sha256) | `flows/human2sim/checks/robot_draw.py`, `base/contracts/robots/draw.py` |

## 3. Checklist for a writer

- [ ] **Scene-relative, posix.** Every path in a committed file is relative to the scene root (or to the file, for
      model files), uses `/`, and stays inside the repository. `${ARS_CATALOGUE_ROOT}/...` is the only allowed root.
- [ ] **Committed.** What a committed record names is committed too. `.agent/` and `.gitignore` matches never are
      (`reference_errors`); evidence that names outside files goes through `portable_evidence`, which copies them to
      `evidence/files/<hash16>/`.
- [ ] **No host facts.** No host paths, home dirs, hostnames, run or stage directories, temp dirs, or timestamps
      inside a path in a committed file. Print them or keep them in the run directory instead.
- [ ] **Know the commit gate's gap.** `SceneRepo.commit` (`require_packable` → `package_refusal`) refuses external paths
      in changed files *except* `scene.json` and everything under `evidence/`. A bad `evidence/` record commits
      silently and fails only at the seal gate. Your writer must not rely on the commit gate there.
- [ ] **Know what moves the identity.** `evidence_identity` hashes the whole portable commit except: `log.md`,
      `evidence/exceptions.json` (in older scenes), `evidence/final/**`, `evidence/files/**`, look-only files, `scene.json`
      `camera_rig`/`lighting`, the provenance fields (`params`, `limitations`, `asset_source`) of entity sidecars, and
      the video fields of `evidence/video.json`. Everything else counts, including `evidence/robot_draw.json` and any
      new `evidence/<name>.json` that is not an entity sidecar. Writing such a file after a trial invalidates the
      trial (new trial, or a refused bind/reseal).
- [ ] **Know what the agent cannot rewrite.** The agent edits the repository only through scene tools: `log.md` and
      `evidence/final/<name>` (one file name, no folder) via `ars_scene_write_records`; `evidence/<entity>.json` and
      `evidence/video.json` via `ars_scene_write_evidence`. Anything else the framework writes (`evidence/final/video/**`,
      `evidence/robot_draw.json` content, driver commits) is unfixable in a run: a bug there ends the run.
- [ ] **Already sealable.** The record you commit passes `package_errors` and the item's checker as written. Do not
      plan a later fix-up step, and do not relax a check.

## 4. Test a writer before merge

Call the writer in a unit test on a throwaway scene repository, then assert the two functions the seal uses
(`ARS_TEST_TMP` as temp root; see `test_pipeline.test_render_final_record_names_no_host_path`):

```python
import subprocess, tempfile, os
from pathlib import Path
from ars.base.contracts.scene.repo import package_errors
from ars.base.project.scene_repo import SceneRepo
from ars.base.project.bundle import evidence_identity
from ars.world.robots.manager import RobotManager

root = Path(tempfile.mkdtemp(dir=os.environ.get('ARS_TEST_TMP'))) / 'scene'
root.mkdir(); subprocess.run(['git', 'init', '-q', str(root)], check=True)
(root / 'scene.json').write_text('{}')
repo = SceneRepo.open(root / 'scene.json'); repo.commit('seed', {})
before = evidence_identity(repo, repo.head(), root.parent / 'id-before', robot_manager=RobotManager)
my_writer(root)                       # the code under test; it commits, or: repo.commit('record', {})
self.assertEqual(package_errors(root, repo.scene(), repo.git('ls-files').split()), [])
# a record that must not move the identity (e.g. under evidence/final/):
self.assertEqual(evidence_identity(repo, repo.head(), root.parent / 'id-after', robot_manager=RobotManager), before)
```

This shape gives `external path <dir>` for a `final_video.json` holding a run directory, keeps
the identity for `evidence/final/**` and `log.md`, and moves it for `evidence/robot_draw.json`.

**Dry-run a seal** on a copy of a finished scene repository (never the run's own): `git clone -q <scene> <tmp>/s`, then
`python -m ars scene seal <tmp>/s --commit HEAD --out <tmp>/s.arsscene` (writes `<tmp>/s.arsrecon` beside it).
Package errors are raised before scene validation, so even a toy scene shows them. The GEN-06 package row alone:
`python -c "import sys; from ars.base.contracts.scene.repo import package_errors; from ars.base.project.scene_repo import SceneRepo; r=SceneRepo.open(sys.argv[1]+'/scene.json'); print(package_errors(r.root, r.scene(), r.git('ls-files').split()))" <tmp>/s`.
