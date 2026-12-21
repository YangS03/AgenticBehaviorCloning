# ars.base.contracts.recording

Contracts for recording streams, replay bindings and expert trajectories. They depend on no array library and no simulation engine. Recording, robot replay and the learning data export (`app.learning.init_state.trajectories`) use them.

| Module | Content |
|---|---|
| [streams.py](streams.py) | Versioned recording streams |
| [replay_mapping.py](replay_mapping.py) | Replay binding v2: maps a recording stream to robot actuators |
| [trajectory.py](trajectory.py) | Expert trajectory `ars.trajectory.v1`: a JSON header with `ars.samples.v1` samples beside it |

## Streams and replay bindings

`streams(recording)` returns v2 stream views by name, including the initial vector of each stream that has one.

A replay binding applies an affine transform to each sample. A mobile base can also take poses relative to the heading of the first frame, or integrate planar velocity over the sample times.

## Trajectories

`trajectory.py` defines the format only. Reading and export are in app.learning.init_state.trajectories.

- **Identity:** `trajectory_id` is the SHA-256 of the canonical JSON without that field. Identity hashes are required; only plan_id may be null.
- **Checks:** hashes of header and samples, simulated time that rises from zero, one body order.
- **`source`:** kind, tier, role, usage, episode_id. A tier or role that was not recorded is null.
- **Outcome:** state, reason, step, goal_results (null if not recorded). outcome.state may be subgoal, but the default success filter accepts only succeeded.
- **Optional `segment`** (may be null):
  - kind (full/subgoal/trace)
  - source (identity of the episode, attempt or trace)
  - range (step_start/end, sample_start/end, t_start_s/end_s): starts are not negative and each end is greater than its start. Samples keep their original time_s; t_s in the header counts from the start of the segment.
  - start_origin, curator, label, reason, end_evidence, hints, student (session/fresh)
- **Other optional header fields:** agent_log (file/sha256), health, initial.

Tests: [`tests/unit/test_recording_v2.py`](../../../../../tests/unit/test_recording_v2.py)
