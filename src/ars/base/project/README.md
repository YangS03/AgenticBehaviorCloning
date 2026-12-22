# ars.base.project

Reads explicit project configurations and their assets and returns immutable, resolved definitions for scenes and the runtime. It also manages scene repositories, content-addressed project stores, reconstruction packages (`.arsrecon`), sealed scenes (`.arsscene`), execution files (`.arsexec`) and illustrated step plans. It owns no physics state and no execution loop.

- The package is in the base group (rank 2) and does not import world. The caller passes in the `robot_manager` (`ars.world.robots.manager.RobotManager`) and asset checks that sealing, evidence comparison and robot import need.
- It does not scan folders, run arbitrary Python scenes or change the source project. A project that parses is not proven to be physically valid.

## Modules

| Module | Content |
|---|---|
| [loading.py](loading.py) | `load_project(path) -> (config, origins)`: merges profile, project and CLI layers and resolves v1/v2 robot packs, `objects[]`, attachments and mesh roots; also accepts `.arsscene` |
| [revisions.py](revisions.py) | `prepare_revision(path, context, index)` writes the resolved definition and field origins to the run; `prepare_position_revision` makes a position patch of a static entity for the editor |
| [scene_repo.py](scene_repo.py) | Scene repository: each scene edit is a revision in the scene's own Git repository, never in the ARS source checkout |
| [scene_merge.py](scene_merge.py) | Semantic three-way merge of scene repositories, which brings the scene line of a child session back |
| [store.py](store.py) | Content-addressed `ProjectStore` and SQLite packs: `pack`, `unpack`, `verify`, `migrate`, `PackReader` |
| [bundle.py](bundle.py) | Reconstruction packages `pack_recon`/`unpack_recon`, `seal`, `open_scene`, `import_robot`, and evidence comparison `evidence_identity`/`same_physics`/`evidence_equivalent` |
| [mesh_files.py](mesh_files.py) | Material lines of an OBJ mesh in a sealed scene, with the MTL file and the textures it names |
| [sealed_scene.py](sealed_scene.py) | Reads the records of a sealed scene without unpacking it: manifest, plan id, file references, rest check |
| [references.py](references.py) | Reads catalogue or asset library references of a sealed scene and checks their SHA-256 |
| [plan.py](plan.py) | Saves and reads illustrated step plans and checks their trial binding |
| [trial_evidence.py](trial_evidence.py) | Binds a recording to its trial plan and to the samples the verdict used |
| [stability.py](stability.py) | Precomputed stable start poses of rigid bodies for scene loading and sealing |
| [exec_file.py](exec_file.py) | `pack_exec`/`read_exec_manifest`/`unpack_exec`: packs finished episode runs into an execution file |
| [media.py](media.py) | `Video(path, size, fps=10, *, crf=22, preset='fast')`, an H.264 writer; `video_copy`, the AV1 copy of a plan's source video |

CLI commands, manifest schemas and reference rules are in [INTERFACES](INTERFACES.md).

## Illustrated step plan

`plan.save_plan(store, raw) -> plan_id` checks a plan and adds a version. Store the video, keyframes and simulation images first with `ProjectStore.put_bytes`. `plan.read_plan(store_or_pack_reader, plan_id)` reads it. `plan_id` is the SHA-256 of the canonical JSON.

Everything in `ars.recon-plan.v1` except `steps[].student_hint` is **privileged**: it is for the build session and the teacher, and the student never reads it.

| Field | Form |
|---|---|
| `schema, task` | `ars.recon-plan.v1`; task is not empty |
| `video` | `{sha256, fps}` of the original video |
| `steps` | Non-empty ordered list with unique `id` |
| `steps[].text` | Non-empty text |
| `steps[].keyframes` | `[{t_s, frame, sha256, camera}]` |
| `steps[].sim_shots` | `[{sha256, camera, state}]`: image, camera and trial state |
| `steps[].done_when` | `ars.task.v2` Goal JSON |
| `steps[].key_poses` | `[{robot, tcp_obj, gripper, frame, from_trial}]`; the TCP pose is `[x,y,z,qx,qy,qz,qw]` in the frame of the object; robot may be omitted if the scene has one robot |
| `steps[].evidence` | Evidence, for example `{"done_when": "inferred:kf-30"}` |
| `steps[].student_hint` | Optional string or null |
| `trial_binding` | Optional `{plan_id, task_sha256, outcome_sha256}`: the plan and files of the successful trial |
| `review` | Optional `{flags: [...]}` from the reconstruction agent; it does not block sealing |

- `validate_trial_plan(...)` compares the final plan with the plan of the trial. The final plan may add text, keyframes, simulation shots, poses and evidence, but may not change what the task means. If the ids differ, the binding is required.
- Each version is stored in `plans/<plan_id>/` with an AV1 copy of the video at the original resolution and frame times. `video.sha256` still names the original video.
- `ars scene seal ... --plan <JSON or ID>` puts the plan into the sealed scene. It does not change `scene_file_id`. The default file name is `<scene_file_id>-<plan_id>.arsscene`.

## Execution files

`ars exec pack SCENE.arsscene --run-dir RUN [...] --out RUN.arsexec` packs finished episode folders in the given order. Each folder holds one `episode-*-outcome.json`. Outcomes are stored unchanged; scene and plan are links. For a policy_agent folder with `rollout.json`, all attempts, outcomes, trajectories, samples and agent logs of the episode are stored. `exec_id` is the hash of the canonical manifest. Use `unpack_exec` or `ars project unpack` to restore the store.

## Session records in a recon package

`ars recon pack --run-dir RUN` puts the `agent/` folder of each run into `sessions-<id>/` (and `replays-<id>/` if there is a replay receipt). By default it packs session JSONL files, `persistence/` and small files, but **not `agent/blobs/`**. Blobs hold large content: file versions of the workspace, big arrays in tool results and images. Without them the unpacked session has only references (`missing: "not packaged"`). Add `--session-blobs` to include them. The run folder keeps its blobs.

Tests: [`test_scene_bundle.py`](../../../../tests/unit/test_scene_bundle.py), [`test_project_store.py`](../../../../tests/unit/test_project_store.py), [`test_scene_repo.py`](../../../../tests/unit/test_scene_repo.py), [`test_exec_file.py`](../../../../tests/unit/test_exec_file.py)
