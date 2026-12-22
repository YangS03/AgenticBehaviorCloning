# ars.base.records interface

Public signatures, versions and refusals. For usage see the [README](README.md). base.sim and world.physics check whether physics can be restored.

## Published states and frames

`state.save_state(context, name, state)` checks a state and writes it through the RunContext. `state.read_state(path)` returns checked host data. `validate_state` accepts:

| schema | Content and rules |
|---|---|
| ars.rigid-state.v1 | Body names, body_q/body_qd and config/world/generation/step/time |
| ars.articulated-state.v2 | Joints and explicit control/effector data |
| ars.world-state.v3 | Identical worlds with an identity each; global indices must not be mixed in |
| ars.particle-state.v4 | Published particles and rigid bodies |
| ars.rod-state.v5 | Body ranges of rods and joint arrays |
| ars.robot-state.v6 | Robot source, control meaning and indices; may have per-world fields |
| ars.robot-particle-state.v1 | Robots and particles together; not v6, without world_count/rod_spans/effectors |
| ars.deformable-topology.v1 | Middle surface, outer surface, tetrahedra, material and source; backend `newton-vbd` or `ars-fba` (`topology.validate_topology`) |
| ars.host-state.v1 | Host topology, internal displacement, backend and feedback; `publication_only=true` (`host_state.validate_host_state`) |

In `ars.deformable-topology.v1` each entity is a membrane, slab or volume. A slab has 2 x surface_count nodes. A membrane has no tets. For a volume (kind=soft), surface_count is the number of all nodes and mid_triangles is empty; kind=soft and volume always go together.

Unknown formats, identity or structure mismatches and invalid numbers are refused. Coordinates and units belong to the schema; the reader does not convert. The fourth component of a host Cosserat displacement is the twist. Published host velocities are differences of positions, not the velocity inside the integrator.

A state may hold `rule_events:[{rule_id,step}]`: ids are unique and not empty, step is in `[1, state.step]`. The record of rigid cutting has pieces (volume of each piece, m^3), kerfs (local cuts) and cut_history (rebuild events).

`frames.write_frame(context, sequence, state, *, request_id=None)` returns an `ars.frame-ref.v1` reference (file, SHA256, run, candidate, sequence, request_id and state identity). sequence tells apart several commands of the same step. The same sequence with the same content is reused; other content raises FileExistsError; symlinks are refused. `read_frame(path, expected=None)` checks structure and state of `ars.frame.v1`; with `expected` it also compares reference and content hash. `read_record(path)` needs `ars.record.v1` with status COMPLETE; a failed write leaves the frames so far and INCOMPLETE. The CLI `ars frame <path>` reads one frame; `--record` checks references, frame count and cadence of a whole manifest.

## Executed control stream

header.json of `ars.samples.v1` may have the key `control` (`ars.control-stream.v1`); its arrays are `control/<name>.npy` in the same zip. `read_samples` reads only the entries listed in `keys`.

- Header: `robots`, `count`, `first_tick`, `last_tick`, `arrays`. Each robot has `instance`, `joint_target` (actuators driven by the control stack), `actuator_input` (the other actuators) and `effort_limit` (actuators that ever had an effort cap).
- `tick`, `generation`: int64 (T,). `tick` is the execution step at the start of the control tick; the sample after it has `step = tick + 1`. Only world 0 is recorded.
- Per robot k:
  - `r{k}.target` float32 (T,C): waypoint after limits
  - `r{k}.ramp` int32: ramp length in substeps
  - `r{k}.phase` int32: substep count of the ramp at the start of the tick; <= 0 means issued in this tick, negative is an action delay
  - `r{k}.issued` uint8: channels issued since the last tick
  - `r{k}.input` float32 (T,D)
- Events: `effort.{tick,row,robot,actuator,limits}` (limits (E,2) float64, NaN lifts the cap) and `speed.{tick,row,robot,fraction}`; `row` is the row they belong to.

`control_stream` functions:
- `empty(robots)`; `concatenate(parts)` joins parts of the same robots.
- `timeline(stream, before=None, since=None)` drops rows and events that a checkpoint restore replaced and events that repeat a value. `before` keeps tick < before; `since` keeps that generation and later ones.
- `contiguous(stream)` returns None or the reason why the stream has a gap.
- `write_entries(archive, stream)`; `read_control(path)` (None without a control stream, ValueError for a wrong schema); `summary(stream)`.
- `samples.write_columns(path, recorded, control=None)` writes a control stream with the samples.

## Coupling measurements

`coupling.write_measurement(context, name, value)` and `read_measurement(path)` share `validate_measurement` (v4 goes to `coupling_fba.validate`).

| Version | Meaning |
|---|---|
| ars.coupling-measurement.v1 | raw/processed/applied, reference point, time and sums at the host end points |
| v2 | Moments of point forces per host substep about a fixed world origin, applied with a delay and moved to the current center of mass |
| v3 | List `exchanges` with index, sampling, application and impulse of each interval |
| v4 | FBA: fixed source and dependencies, one world, several deformables, sample/pending/applied impulses and clocks per substep, moments about the world origin, delay of 1 substep. step=0 is an empty sample with valid=false. The delay order, zero feedback of one_way, row moments and sums per object are checked; unknown fields are refused |

Reference point, time interval, units and capability marks are required. Point forces of contact_points already include the integration weight; pos_b on the rigid side is marked as approximate. A measurement is not an exact continuous impulse, a momentum proof or a state to restore.

## RGB-D observations

`camera_observation.read_camera_observation(path)` accepts an `ars.camera-observation.v1` manifest (origin=worker_newton_tiled) or a finished `observe_cameras` receipt (`ars.command-result.v1`). It returns `{metadata, cameras: {id: {rgb, depth, intrinsics, world_from_optical}}}`. It checks local references, SHA, unpacked size, channels, dtypes and sizes, rigid extrinsics, the common frame and the receipt clock. Bad input raises ValueError; IO errors pass through. The full contract is in the [camera guide](../../../../docs/specs/multicamera-rgbd.md) and the [camera contract](../contracts/render/README.md#cameras).

## Operation journal

`OperationJournal(context)` creates `operations.sqlite` in the run; an existing file is refused. request ids are case-sensitive and sequence rises. `start_interval`/`finish_interval` record play intervals; a start without a finish is an unfinished end, and no lost physics state is guessed.

**Durability:** each journal has one connection (`check_same_thread=False`, serialized by an RLock) in WAL mode with `synchronous=NORMAL`, and one transaction per command. `open` starts it; interval closing and the PENDING entry of `begin` are inside; `complete` stores COMPLETE and the digest after the receipt file is written, and commits. A failure before execution calls `abort`; a failure of the recording calls `settle`, which commits what exists (PENDING means an unknown result). **A power loss may lose the last committed commands but never damages the database.** A crash of the process loses no committed transaction. Receipt files are not synced one by one; the journal holds their SHA-256, so a torn file is found and not trusted. `close()` can be called again; it commits PENDING, checkpoints the WAL and closes. Other processes can read committed transactions while the worker runs. When you copy a run folder, copy the `-wal`/`-shm` files too or close first.

`inspect_journal(path)` runs an integrity check, read-only, and returns `ars.operation-journal-summary.v1`: identity, request counts, intervals, unfinished_intervals, complete, `coverage=OPERATIONS_ONLY`, `continuous_frames=false`. complete only means that the stored record is closed; read the physical result from finish.status and the run manifest.

## Checkpoint files, index and export

Each RunContext has one `checkpoints/` root (format v3): `index.sqlite` (`ars.checkpoint-index.v3`: checkpoints, branches, identities, refs), `config.json`, `identity/<sha256>.json` (identity JSON, written once per run), `blobs/<id>.npz` (`ars.scene-checkpoint-file.v3`), `receipts/<kind>-<request>.json`, `exports/<id>/`. Other versions are refused.

`checkpoint.write_checkpoint(...)` writes an immutable NPZ: `__manifest__` (file schema, identity sha, provider table, name/dtype/shape/bytes/sha256/encoding of each field) and one member per field. It writes a temporary file, syncs, renames, and then registers identity and checkpoint in one transaction. kind is operation, boundary or evaluation. If the transaction_id is already committed, the same content returns the old record and other content is refused. `verify` reports files that are not registered. `write_config` and `write_receipt` write below the same root.

`read_checkpoint(path, *, scene_start=False)` returns `(SceneCheckpoint, manifest)`. The file must be registered with the same SHA. Members, NPY headers, sizes, types and the sha of each field are checked before memory is allocated; pickle is off. The core and physics providers check whether it can be restored.

- Budgets ([constants](../contracts/checkpoint.py)): 64 MiB of numeric fields per checkpoint; 1 MiB of JSON fields; 256 MiB kept in memory, oldest dropped first; 1 GiB per `checkpoints/` root, above which new checkpoints are refused with a hint to `ars checkpoint prune`.
- Retention: `add_ref(root, id, holder)` registers a reference, for example of an episode outcome. `keep_checkpoints()` reads `--keep-checkpoints`/`ARS_KEEP_CHECKPOINTS` (none, referenced, all; default referenced). `prune` and `retain` delete files without a reference and update the index. Editor runs are not cleaned automatically.
- Tool: `ars checkpoint {inspect,verify,diff,prune,export}`. It reads metadata only (except prune and export) and imports no physics engine.

`register_branch(context, branch, *, parent_path=None)` registers a parent checkpoint in the same or another run. It restores no connection or lease.

`query_checkpoints(...)` returns `ars.checkpoint-page.v2`, newest first. Each row has step, branch, transaction_id, kind, label, fields (count) and identity{config,device,graph}. limit is 1-200, start and end step are inclusive, cursor has at most 256 characters and is bound to root, branch and range, ancestor depth is at most 256. History after a fork is left out. Missing ancestors, cycles and invalid ranges are refused. The result says `coverage=CHECKPOINTS_ONLY`, `block_validation=NOT_PERFORMED`, `leases_restored=false`. For the commands see the [runtime protocol](../../app/runtime/INTERFACES.md).

`export_checkpoints(...)` checks configuration, SHA and numeric blocks, keeps the chosen range and the ancestors it needs, and publishes `checkpoints/exports/<id>/` (index.sqlite, blobs, identity, configs.json) with an `ars.checkpoint-export.v2` manifest (metadata at most 32 MiB, at most 10000 rows). A failed export keeps `failure.json`. With an embedded definition, procedural mechanisms can be rebuilt cold (`asset_policy=PROCEDURAL_ONLY`); a configuration with model_robots or an imported surface or volume is refused. `COMPLETE_CHECKPOINT_ARCHIVE` only means that the archive was written; coverage stays `PARTIAL_CHECKPOINTS_ONLY`, with continuous_frames and complete_event_operation_links missing.

## Project store (ars.base.project)

- A folder bundle has `bundle.json`, `objects/<sha256>`, `records.jsonl`, `saves.jsonl` and one writer. Objects are immutable and stored once per content. Records are canonical JSON objects; the index only grows and seq counts from 0.
- The `persistence/` folder of an agent session uses the same store: AgentSession, sample State, turn-samples and StepLink. A record id is the SHA of its canonical record.
- A save manifest lists file chunks, the hash of each whole file and new records; parent is the save before it. Chunks and manifest are written first and the save index last, so a crash keeps the old head.
- Broken JSON index lines are skipped with a torn_lines warning.
- A SQLite pack is `ars.project-pack.v2`: tables meta, objects, records and saves, DELETE journal. Each object has a `codec` (`zlib` = level 6, empty = as is). Suffixes in `COMPRESSED_SUFFIXES` and objects that would shrink by less than 1/16 stay as they are. Objects are unpacked only when read. A v1 pack is refused; upgrade it in place with `python -m ars project migrate <pack...>`.
- Each save is one transaction. Adding to a pack is refused if the project or the common history differs. `PackReader` opens read-only; unpack keeps the original index bytes.
- `save(sources, *, label, carry=False)`: a source name may contain `/`. carry keeps the entries of the last save that are not below any source prefix. `materialize(save_id, dest, *, only=None)`: only is a tuple of names or prefixes to unpack.
- CLI: `python -m ars project pack <bundle> <out.arsrecon|out.arsscene|out.arsexec>`, `unpack <pack> <dest>`, `verify <bundle|pack>`, `migrate <pack...>`.

## Asset library files (library_files)

Location of your own asset library, local cache and read-only ssh transfer (`cat`, `sha256sum`, `tar -c`, each file compared with the SHA-256 on the host). `ars.world.assets.library.records` and `ars.base.project.references` read files through it, so project does not import assets.

## Python entries

```python
# base/project/store.py
ProjectStore.create(path, kind, *, durable=True) -> ProjectStore; ProjectStore.open(path, *, durable=True) -> ProjectStore
ProjectStore.put_bytes(data: bytes) -> str; ProjectStore.read_object(sha: str) -> bytes
ProjectStore.put_record(type: str, body: dict) -> str; ProjectStore.get_record(rid: str) -> dict
ProjectStore.save(sources: dict, *, label: str = "", carry: bool = False) -> str; ProjectStore.saves() -> list[dict]
ProjectStore.head() -> str | None; ProjectStore.manifest(save_id: str) -> dict
ProjectStore.records(save_id: str) -> list[str]; ProjectStore.materialize(save_id: str, dest, *, only=None) -> Path
PackReader(path); PackReader.saves() -> list[dict]; PackReader.head() -> str | None
PackReader.manifest(save_id) -> dict; PackReader.read_object(sha) -> bytes
PackReader.read_file(save_id, name); PackReader.get_record(rid) -> dict; PackReader.close() -> None
pack(bundle, out) -> dict; unpack(pack_path, dest) -> Path; verify(path) -> dict; migrate(path) -> dict
# library_files.py
settings(environ=None) -> dict; cached_file(config, path) -> Path | None; fetch(config, paths) -> dict[str, Path]
cache_dir(config) -> Path; remote(config, command, timeout) -> bytes; file_sha(path) -> str; LibraryError
# state.py / topology.py / host_state.py
validate_state(value); save_state(context, name, state); read_state(path)
validate_topology(value); validate_host_state(value)
# frames.py
validate_frame(frame); reference(path, frame)
write_frame(context, sequence, state, *, request_id=None); read_frame(path, expected=None); read_record(path)
# coupling.py / coupling_fba.py
validate_measurement(value); write_measurement(context, name, value); read_measurement(path)
coupling_fba.validate(value)
# camera_observation.py
read_camera_observation(path)
# operation_journal.py
encoded(value)
OperationJournal(context); OperationJournal.lookup(rid); OperationJournal.begin(command, sequence)
OperationJournal.complete(rid, digest); OperationJournal.start_interval(value); OperationJournal.finish_interval(key, value)
OperationJournal.open(); OperationJournal.abort(rid); OperationJournal.settle(); OperationJournal.close()
[property] OperationJournal.closed; [property] OperationJournal.in_transaction
inspect_journal(path)
# checkpoint/store.py
register_branch(context, branch, *, parent_path=None)
query_checkpoints(run_path, branch, *, limit=100, cursor=None, start_step=0, end_step=None)
export_checkpoints(context, branch, *, start_step=0, end_step=None)
write_checkpoint(context, checkpoint, *, transaction_id, branch, parent, kind='operation', label=None, description=None); read_checkpoint(path, *, scene_start=False)
# checkpoint/packaged.py
copy_settled_store(receipt, directory)
# png.py
encode_rgb(width, height, pixels)
```

validate_* returns the checked dict and raises ValueError for a wrong structure, version or number. save_state returns a Path; read_* returns dicts; write_measurement returns a reference (file, sha256, step, generation). `encode_rgb` returns PNG bytes and needs positive sizes and exactly 3 x width x height bytes. File and SQLite errors pass through. `OperationJournal.lookup` returns (command, state, digest, sequence) or None.
