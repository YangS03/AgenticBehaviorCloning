# ars.base.records

Decides where run artifacts are stored, and writes, checks and reads published states, frames, samples, coupling measurements, RGB-D observations, operation journals and checkpoints. It owns no physics loop. The offline readers do not start Newton or Warp.

## Scope

- The package is in the base group (rank 1) and depends only on base.contracts. The readers of states, frames, measurements and metadata use the standard library only. Checkpoint arrays import NumPy when they are read or written; RGB-D reading imports NumPy and Pillow when needed.
- Published states, topology and host sidecars are not checkpoints. A readable file does not mean that physics can be restored: base.sim and world.physics check that.
- A checkpoint query returns `CHECKPOINTS_ONLY`: the numeric blocks were not checked. An export checks blocks, configuration and ancestors and returns `PARTIAL_CHECKPOINTS_ONLY`.

## Modules

| Module | Content | Used by |
|---|---|---|
| [artifacts.py](artifacts.py) | Artifact root and paths: `RunContext.create`, `checked_root`, `artifact_home`, Warp kernel cache root | Every CLI run, training, evaluation, pipeline |
| [state.py](state.py) | Published states (rigid, articulated, world, particle, rod, robot): save, check, read without a GPU; rule events `rule_events`. `source_revision` of an imported robot is a Git SHA1 or the SHA256 of a local_robot file list | app.runtime.media.run, command service, CLI read |
| [host_state.py](host_state.py) | Reads the published host sidecar `ars.host-state.v1` (not a checkpoint) | state.py |
| [topology.py](topology.py) | Checks the deformable topology `ars.deformable-topology.v1` | state.py |
| [frames.py](frames.py) | Immutable state frames and references with a content hash; links a frame to its control step and command | app.runtime.media.record, CLI frame |
| [samples.py](samples.py) | Ordered samples `ars.samples.v1`: columns per key in one zip, numbers exact as float64/int64, other keys stored only when they change. `write_recording` also writes the scene link `-scene.json` (`ars commands --samples`, `ars video --actions`) | Episode samples, replay reports, trajectories, sealing |
| [control_stream.py](control_stream.py) | The control that was really executed, `ars.control-stream.v1`: per robot and control tick the waypoint after limits, ramp, phase, new commands, direct actuator inputs, effort limit and speed fraction events; stored as `control/*.npy` in the samples zip | Trial recording, `app.evaluation.control_replay`, `ars eval run --dry-run` |
| [coupling.py](coupling.py) / [coupling_fba.py](coupling_fba.py) | Checks coupling measurements v1-v3 and the delayed FBA exchange v4 (end points, impulses, intervals; not a state to restore) | run/record, light readers |
| [camera_observation.py](camera_observation.py) | Reads a synchronous RGB-D manifest or command receipt (`read_camera_observation`); camera contract in [render](../contracts/render/README.md) | v2 `observe_cameras` |
| [operation_journal.py](operation_journal.py) | Request identity and automatic play intervals of the operation mode (`operations.sqlite`, no continuous frames) | Command service |
| [episode_commands.py](episode_commands.py) | Exports a portable command segment of an episode from the worker journal | app.evaluation.episode_replay, editor |
| [checkpoint/store.py](checkpoint/store.py) | Checkpoint format v3: one `checkpoints/` folder per RunContext (NPZ blocks, SQLite index, branch queries, range export) | app.runtime.session.checkpoint, editor, offline readers |
| [checkpoint/packaged.py](checkpoint/packaged.py) | Copies the checkpoint of a settled start into `dependencies/` of the scene; its identity names files by content | Sealing, `ars settle-start`, scene tools |
| [library_files.py](library_files.py) | Location of your own asset library (`ARS_ASSET_LIBRARY`, or ars-env.json of the environment) and file reading; remote files are copied over ssh to a local cache | Asset tools, Blender settings |
| [example_assets.py](example_assets.py) | Assets of the example scenes shipped in the repository (`content/examples/<scene>`, checked with `SHA256SUMS`) | Examples, scene loading |
| [png.py](png.py) | RGB8 PNG encoder without dependencies | Evidence images |

Signatures, versions and refusals are in [INTERFACES](INTERFACES.md).

## Environment variables

| Variable | Effect |
|---|---|
| `ARS_ARTIFACT_ROOT` | Artifact root; the default data and cache roots are below it |
| `ARS_DATA_ROOT` / `ARS_CACHE_ROOT` | Root of run folders / of caches. An explicit argument wins; an empty value is refused. If the variable points into an experiment data store (a folder whose `registry.json` has a `datasets` or `entries` table), the artifact root is used instead with a warning; an explicit argument into a data store is refused |
| `ARS_SHARED_KERNEL_CACHE` | `1` uses one Warp kernel cache for the whole machine (default off) |
| `ARS_KERNEL_CACHE_ROOT` | Root of the shared kernel cache (default `<artifact root>/kernel-cache`) |
| `ARS_KERNEL_CACHE_SEED` | Read-only seed cache (agent sandbox): missing modules are first copied into the cache of this process |
| `ARS_KEEP_CHECKPOINTS` | Which checkpoints are kept (`--keep-checkpoints` wins, default `referenced`; see `KEEP_MODES` in checkpoint/store.py) |
| `ARS_ASSET_LIBRARY` | Asset library settings (library_files.py) |

`ars dev check` checks the import limits: only listed array functions of records may import NumPy locally.
