# ars.base.project interface

Public signatures, fields and errors. For usage see the [README](README.md).

## Configuration and origins

`loading.load_project(path, *, profile=None, overrides=None)` returns `(SceneConfig, origins)`. [`config_layers`](../contracts/scene/config.py) merges the layers, refuses unknown fields and locks profile values. Parsing reads files and computes hashes but starts no engine. Field, path, hash and configuration errors raise `ValueError`; IO errors pass through. In `origins` the CLI layer is `"CLI"`. A relative path starts at the folder of the file that declares it; paths from the CLI must be absolute.

| Collection | Fields and resolution | What is checked where |
|---|---|---|
| `cloths[].surface`, `softs[].volume` | `root` is required and becomes absolute | assets checks path, SHA and format of a MeshSource; base.contracts and world.physics.core.builders check materials and units |
| `robots[]` v1 (only `pack`) | name/effector_id/pack/control/position/quaternion; `load_pack` expands it to `definition` | The scene stores no pack hash; the file is read as it is |
| `robots[]` v2 (`pack` and `source_root`) | name/pack/source_root/position/quaternion/attachments; moved to `model_robots`. `pack_sha256` of an instance is the manifest hash at load time | `read_manifest` checks the semantics hash |
| `robots[].ik` (v2, optional) | backend/options/objective. `objective.path` must be an existing `.py` file inside the folder of the scene; the CLI may not declare an objective; if the scene gives `sha256`, it must match | Absolute path and sha256 go to `model_robots[].ik.objective` and into config.sha256; the code is loaded only if the worker allows it |
| `robots[].attachments[]` | name/site/pack; inherits source_root | Only paths are resolved; `RobotManager.prepare` checks the content later |
| `objects[]` | name/pack/pack_sha256/source_root/position/quaternion; pack and source_root are required | As v2, `read_manifest` |

The mounting transform, solver and capacities of the scene always win over the model. Lengths are meters, quaternions xyzw. A mesh scale changes the geometry but not the slab thickness. For soft grid and volume origins see [world.physics.core.builders](../../world/physics/core/builders/README.md).

## Immutable revisions

| Signature | Result and side effects | Refused |
|---|---|---|
| `revisions.prepare_revision(path, context, index)` | Writes `revision-NNNN.json` and `revision-NNNN-source.json`; returns index, source, definition, config_sha256 and sources | An existing file raises `FileExistsError`; the caller chooses a unique index |
| `revisions.prepare_position_revision(base, edit, context, index)` | Returns a description with parent_sha256 and `edit{entity,before,after}`; writes the same two files and does not change the project | edit needs exactly entity, position, base_revision and generation; base_revision must equal the config_sha256 of base (`stale base revision`); only declared statics can move |

`base` is the result of prepare_revision. Leases, pausing, generation and switching belong to the runtime.

## Scene repository

`scene_repo.SceneRepo` (build mode): every scene edit is a revision in the scene's own Git repository. It needs only `git`. Files are stored byte for byte (`core.autocrlf=false`), so `pack_sha256` stays stable.

| Signature | Result and side effects | Refused |
|---|---|---|
| `SceneRepo.open(scene_json)` | The repository whose root holds the scene file | Not in Git, not at the root, or the repository is the ARS source checkout: `SceneRepoError` |
| `prepare_agent_dir()` | Creates `.agent/` and lists it in `.git/info/exclude` | - |
| `ensure_gitignore()` | Adds `.agent/` to the tracked `.gitignore` as part of the edit | - |
| `lock(timeout)` | Byte lock `<git dir>/ars-scene.lock`, freed by the system when the process ends | Timeout: `SceneRepoError` |
| `commit(subject, trailers, *, body=None)` | `add -A` and one Git commit (author `ARS agent`); returns `{commit, parent, tree, patch}`, or None if nothing changed | Git errors |
| `revert(commit, reason, trailers=None, also=())` | A new revision that takes back `commit` (`ARS-Reverts`, `ARS-Gate: rejected`) | A conflict |
| `record_event(event, patch)` | In a rec workspace, adds one line to `.recon/trajectory.jsonl` and the patch; elsewhere returns None | - |
| `revisions(limit, current)` | Newest first: id, parent, author, time, subject, trailers, `gate` (ok / rejected / revert), head, current | - |
| `line_add`, `line_sync`, `merge_preview`, `merge_commit` | Scene line of a child session: create, update from the main line, preview the merge, merge (rules in [scene_merge.py](scene_merge.py)) | The preview lists conflicts |
| `diff(a, b)` | `ars.scene-diff.v1`: added, removed, moved (placement only), changed, changes of MJCF GEN-02 parameters, files | Unknown revision |
| `materialise(commit, root)` | A clean clone at `<root>/<commit12>` (at most 8 are kept); returns its scene file, or the live scene file if it is clean and at HEAD | `root` inside the repository |

There is no undo: go back with Git and reload. `.agent/` is ignored and does not change any identity hash. The callers are the [agent build tools](../../front/agent_terminal/INTERFACES.md).

## Sealing and recon packages

`ars scene seal <scene repository|recon folder|.arsrecon> --commit X [--out PATH] [--plan JSON or ID] [--trial-outcome FILE]` checks the asset contract, loads the scene on the CPU and writes a read-only `.arsscene`. For a scene repository, the recon package is saved beside it. The result has `rest {verdict, reason, findings, horizon_s}`: `pass`, `fail` (`findings` lists objects, values and limits) or `incomplete` (the fixed time was not reached). All three are sealed. A simulation that diverges is an error and is not sealed. Read the record with `sealed_scene.read_scene_rest(path)`; it is not part of `scene_file_id`.

`ars recon pack <scene repository|scene.json> --out FILE.arsrecon [--run-dir RUN]` adds an incremental Git bundle, the `.agent/` inputs and the `agent/` folder of each given run. `ars recon unpack RECON --out DIR [--save ID]` restores repository, inputs and sessions. Files of 64 KiB or more that are already in the Git history are not stored twice; `git/inputs.json` (`ars.recon-inputs.v1`) lists them, and unpack takes them from Git and checks their sha256. `agent/blobs/` is packed only with `--session-blobs` (see [README](README.md#session-records-in-a-recon-package)).

- `bundle.seal(..., validate=callback)`: the CLI passes in the asset check and scene compiler. `seal`, `import_robot`, `evidence_identity`, `same_physics` and `evidence_equivalent` take `robot_manager` from the caller.
- `load_project` accepts `.arsscene`, unpacks it to `<ArtifactRoot>/scenes/<ID>` and needs neither the recon package nor the repository.
- The canonical manifest is `ars.scene-manifest.v1`: `scene, commit, config_sha256, files{path: sha256}, links[{kind,id,sha256}], environment`. The id of the code link is the ARS commit. `environment.default_speed_fraction` is the speed fraction of robots that set none; a file without it uses 0.2.
- `scene_file_id` is the sha256 of the canonical manifest. Time and origin are not part of it; they are in `ars.scene-source.v1`. The same scene revision, assets, ARS code and dependencies give the same id.
- A sealed scene holds the content of every file in its manifest. If it has `identity/references.json`, those files are read from their source and checked by SHA-256.
- A plan with a binding to a successful trial needs `--trial-outcome`. The package then has `trial/` with the task, the result and the samples of every control step. Sealing checks the plan hash, the physical identity of the scene and the first step of success again.
- Sealing takes from the recon package only the Git history, and from `video/` the frames that evidence files refer to by path or frame_id. Each frame is checked by its sha256.

Opening a sealed scene reads only its `scene/` and `identity/` entries; plan media are not unpacked. The plan schema and its privacy levels are in the [README](README.md#illustrated-step-plan).
