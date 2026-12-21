# Simulation bus

`SimBus` (`src/ars/app/runtime/session/bus.py`) is the only path between the thread that owns the physics and everything else. Commands wait in its queue until the owner thread runs them, and the owner publishes state samples to all readers. For signatures see the [sim interface](../../src/ars/base/sim/INTERFACES.md); for the worker protocol see the [runtime interface](../../src/ars/app/runtime/INTERFACES.md).

## Frames and physics steps

A frame may be late, but it must belong to one step. "Frame" means any sample on the bus: a published state, a streamed image or a camera observation.

1. **One frame comes from one physics step.** Bodies, joints, particles and controls in a frame are never mixed from different steps.
2. **Every frame carries `generation` and `step`**, and a generation for each world when there are several.
3. **A slot that is being read is never overwritten.** If there is no free slot, the frame is dropped and counted. Physics never waits.
4. **Static scene and moving state must match.** They are paired by generation. If they cannot be paired, no frame is shown.

## Publishing and reading

- `publish` takes ownership of the sample: nobody changes it afterwards. To check this, set `ARS_BUS_FREEZE_CHECK=1` or `SimBus(freeze_check=True)`.
- `snapshot`, `wait_for_publish` and `wait_for_step` return a copy that belongs to the reader.
- `encoded(after=None, timeout=0.)` returns `(sequence number, JSON bytes)`. Each sample is encoded once and the bytes are shared by all readers. Encoding happens outside the bus lock, so the owner does not wait.
- Only the newest sample is kept. A slow reader skips samples, which are counted in `coalesced`.

## Channels

The published sample is divided into channels, defined in `src/ars/base/contracts/protocol/bus.py`:

| Channel | Rate | Fields |
|---|---|---|
| `state.identity` | every publish | schema, world_id, world_count, config_sha256, worker_session_id, articulations |
| `state.poses` | every publish | body_names, body_q, rod_spans |
| `state.velocities` | every publish | body_qd |
| `state.joints` | every publish | joint_q, joint_qd, effectors |
| `state.robot` | every publish | solver, model_robots, tcp_goals |
| `state.particles` | every publish | particle_q, particle_qd, particle_spans, particle_regions (share of the active particles, volume in mL and fill level of each container) |
| `state.interaction` | on change | particle_boundaries, static_poses, rigid_drags, body_drag |
| `session.playback` | on change | playback, history_version, environment_version, checkpoints, paced_step |
| `session.health` | on change | health |

`generation`, `step` and `time_s` are in the header of every sample. The header also holds the channel name and version, the sequence number, the health (`valid`, `stale`, `fault`) and the time of production.

Adding a field keeps the channel version; removing a field or changing its meaning raises it. Every field has a tag from `front/agent_terminal/backend/tags.py`, which decides the agent tiers that may see it. The gateway applies the filter; the bus does not know about tiers.

### Subscribing

`SimBus.subscribe(needs, consumer=)` works from any thread of the worker process. For each `Need` it returns a `Grant` or a `Refusal` with one of these reasons:

| Reason | Meaning |
|---|---|
| `UNKNOWN_CHANNEL` | no such channel |
| `VERSION_UNSUPPORTED` | the channel version is not in `Need.versions` |
| `FIELD_UNKNOWN` | the channel has no such field |
| `DEVICE_UNSUPPORTED` | only `host` samples are available |
| `MODE_UNSUPPORTED` | only the mode `latest` is available |

`Subscription.latest(after=, timeout=)` returns a `Frame` whose channels all come from the same publish. The payload is a read-only mapping that is shared with other readers.

There are no channels for the static scene or for data on the GPU, and no subscription across processes: the editor reads the complete display sample.

## Commands

- The thread that first calls `pump` or `publish` becomes the owner. `call` runs directly on the owner thread; calls from other threads wait in the queue.
- Commands run strictly in the order of arrival. A request with an id that is already waiting joins the existing request.
- Each command belongs to a class: `control`, `edit`, `lifecycle` or `query` (`COMMAND_CLASS` in `app/runtime/session/commands.py`). The class is used for the statistics only.
- A command that times out in the queue is cancelled with `outcome=not_executed`. A command that is running answers `RUNNING` every 30 s with its `request_id` and progress; ask again with the same id for the result.
- When the bus closes, all waiting callers get `BusClosed`.

## Statistics

`SimBus.stats()` returns `ars.bus-stats.v2` from any thread. The worker operation `bus_stats` and the `manifest.json` written at shutdown contain the same numbers. The counters are always on and cost nothing in a physics step.

- `channels.state`: `published`, `readbacks` (publishes that had to read the state), `reads`, `coalesced`, `read_age_us_log2`, `encodes`, `encoded_bytes`, `encode_cache_hits`.
- `commands.<class>`: `queued`, `inline`, `serviced`, `errors`, `queue_expired`, `running_replies`, `closed`, `queue_us_log2`, `service_us_log2`.
- `progress_age_s`: seconds since the last pump, step or publish.

Histograms have 16 buckets in microseconds: bucket 0 is below 1 µs, bucket b covers 2^(b-1) to 2^b µs, and the last bucket has no upper end.
