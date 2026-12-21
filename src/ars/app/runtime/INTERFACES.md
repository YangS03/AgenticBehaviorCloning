# Interfaces of ars.app.runtime

This page describes parameters, receipts, protocols and side effects. See the [README](README.md) for commands and modules, [base.sim](../../base/sim/INTERFACES.md) for state arrays and units, [physics](../../world/physics/INTERFACES.md) for solvers, and [render](../../world/render/INTERFACES.md) for renderers.

Units are metres, seconds and kilograms; Z is up; quaternions are `xyzw`.

## Ownership

- The thread that creates `Execution` is its only owner. `CommandService` and playback run on this thread. `SimBus` only carries requests and publishes copies.
- The runtime does not change physical parameters. A fallback to another execution mode is reported. If a native substep graph with a host exchange cannot be captured, the run fails; it does not fall back to eager.
- FBA needs eager execution; the compiler refuses `use_cuda_graph=True`.
- `RunContext` resolves the data and cache roots. It refuses relative paths and paths inside the repository. The order is: explicit argument, `ARS_DATA_ROOT` and `ARS_CACHE_ROOT`, then `data` and `cache` under `ARS_ARTIFACT_ROOT`. Without any of them the user's application data directory is used, with a warning.
- `session/` is the worker side and `reload/` the editor side. `reload/` may import `session/`, not the other way round.

## Default parameters

| Entry | Defaults and required values |
|---|---|
| `media.run.run` | `device` and `steps` required; graph on; checkpoints and scene code off |
| `media.record.record` | `device`, `steps`, `every`, `use_cuda_graph` required. The first state, every `every`-th step and the last step are saved |
| `run_commands` | `device`, `use_cuda_graph` required |
| `ars run` | `--steps 50` |
| `CommandService` | `capacity=10000`, `realtime=False`, `recording_policy='commands'`; starts paused with speed 1; the speed range is 0.1 to 4 |
| `WorkerProcess` | `stall_s=600`, counted from the last progress: a new start-up stage, new log text or a compiled kernel module. The time does not run while a kernel compiles. The upper limit is `total_s=7200` |
| `worker.serve`, `WorkerClient` | 30 s queue time, 30 s timeout |

`run`, `record` and `run_commands` write the configuration, states, receipts and a manifest. An error during the run writes `failure`, marks the run `INCOMPLETE` and is raised again.

## Commands and worker

`CommandService.execute(command)` returns a receipt (`ars.command-result.v1`). Names and payloads are defined in [contracts](../../base/contracts/protocol/README.md).

- An unknown target, an old generation or a reused `request_id` with other content is refused.
- The same `request_id` with the same content returns the stored receipt; the physical action does not run twice. If only the recording failed, a retry repeats only the recording.
- Receipts are kept for a limited number of commands. A crash of the worker ends this guarantee.

**Worker.** `ars worker` listens on a random port of `127.0.0.1` and needs an access token. The connection that changes physics must hold the lease (`acquire`). When it disconnects or releases the lease, the simulation pauses and temporary particle constraints and drags end; permanent constraints stay. After a timeout, connect again, acquire the lease and query the same `request_id`. Never repeat a request in another worker session.

Messages are JSON lines of at most 8 MiB (`ars.worker-*.v1`); requests of the page are limited to 64 KiB. Duplicate fields, non-finite numbers and expired sessions are refused.

**`WorkerProcess(interpreter, revision, context, *, device, index, ...)`** starts one worker and owns its process tree.

- It compares the ARS source digest of client and worker.
- If the worker stops before it is ready, the exception contains the reason from its error log.
- The worker ends when its owner ends: at once if it can, after 60 s at the latest.
- `command(name, *, generation=0, payload=None, request_id=None)` sends a command. Pass the current generation. The default 0 does not follow resets.

**`SparePool`** keeps at most one prepared process that has imported the modules but no scene. A reload can use it and start faster. It is discarded if its source digest, interpreter or device differs.

**`InProcessWorker(service, bus, session_id)`** gives the same message interface without a separate process. **`RevisionWorkers(...).start(config, index)`** prepares a scene revision and starts its worker.

### Scene reload

`SceneReloader` starts a second worker with the changed scene and carries the state over. `carry_export` pauses the old worker and exports the state. `scene_carry` applies it to the new one and reports what happened to each entity:

| Class | Meaning | What is carried |
|---|---|---|
| `unchanged` | Same model, same pose | Joints, actuator inputs, joint targets, TCP goals |
| `moved` | Same model, new pose in the scene file | Joints and controls; a free body takes the new pose |
| `changed` | Other model, or a deformable body | Nothing |
| `new`, `removed` | Only in one of the scenes | Nothing |

Velocities become zero. Joint values are clamped to the new limits and reported. Particle state, control history and checkpoints are not carried. Runs with checkpoints or several worlds refuse the carry. A change of texture or material files does not count as another model.

### Bus counters

The read operation `bus_stats` returns the counters of the [simulation bus](../../../../docs/architecture/bus-contract.md); the manifest stores them at the end. Commands are counted in the classes control, edit, lifecycle and query. The class does not change the order.

## Control, display and observation

**History.** `ControlHistory` handles undo and redo of control inputs. Undo of a control input does not turn back physical time. A command that changes the state directly is a boundary for undo.

**`tcp_target`** takes an optional `tcp` (default `default`). IK writes only the channels of the selected arm. It starts from the last accepted target. During playback or an interaction, restarts have a budget of 30 ms. `ik.max_residual_m` refuses a solution with a larger position error. The receipt reports backend, restarts, warnings and time.

**Motions with several steps.** TCP and joint targets advance exactly the requested number of control steps, unless they are interrupted. Control may return before the arrival. `settle=true` plans the earliest stop within the same number of steps. `settled` means that every named joint is within 0.001 rad (or m) of the target and slower than 0.001 rad/s (or m/s).

**`robot_motion{instance, tcp, targets, steps, max_step_delta, stop_if?}`** interpolates all joints of a TCP group from the measured state. The simulation must be paused.

- `max_step_delta` limits the change of the target per control step, in rad or m. It does not guarantee the measured speed or a path without collisions.
- Targets are clamped to the joint limits. If a joint cannot arrive within the limit, the motion stops there and `reached` is false.
- `stop_if` conditions are tested after each physics substep in the given order. The first one that is true ends the motion, and the receipt gives the measured value. A guard on a shape pair alone is tested once per control step and also works with cloth and FBA.
- If the final measurement is not finite, `final_q` is null and the status is `STOPPED`.

**`controller_run{source, sha256, max_steps, ...}`** runs a controller in a child process that has only the standard library. Its commands pass the same checks as `actuators` and `tcp_target`. It ends by its own request, a watcher, an interrupt, an error, a refused command or a time limit.

**`interrupt`** stops a running `step`. It must name the connection and the request that are running. The receipt of the step then gives the number of steps done.

**Particles.** `pin`, `move`, `release` and `ride` select particles in local rest coordinates. Overlapping active sets are refused. Release restores the original mass and keeps the last velocity. Permanent constraints come back after a reset.

**Read-only commands**

| Command | Result |
|---|---|
| `contact_forces{max_contacts}` | Contact forces of rigid bodies; see [physics](../../world/physics/README.md) |
| `cloth_state{name, sets, leaves}` | Shape and contacts of a cloth, values of Goal leaves |
| `frame_tree{geoms}` | All frames of bodies, robots, sites and cameras |
| `robot_fk{instance, tcp, q}`, `robot_ik{instance, tcp, target_pose_in_base, seed}` | Kinematics without changing the simulation |
| `robot_files{instance, folder}` | Writes URDF, MJCF and collision meshes |
| `observe_cameras`, `observe_designated_cameras`, `observe_lidar` | Images and scans of the current state |
| `display{after, timeout_s}` | The latest published state; with `after` it waits up to 10 s for a newer one |

**Trials.** `trial{action: start | usage | result | stop}` judges the Goal at every control step inside the worker. A recorded trial also stores the applied control stream. The trial belongs to the connection that started it and ends with it. While it runs, direct changes to cloth are refused.

**Published state.** A sample carries `worker_session_id`, `generation`, `step`, joint descriptions, `joint_q` and `joint_qd`. Robots with a mobile base have `base_pose` (x, y, yaw in degrees) and `base_twist` in the world frame. After a failure the last sample is marked as stale. Playback publishes at most 60 samples per second.

**Playback.** Steps follow a fixed schedule. One tick makes up at most four late steps; a longer delay is dropped. The step size never changes, so a slow scene runs behind real time.

**Visual resources.** Geometry for the page is stored by content under the cache, up to 1 GiB (`RESOURCE_CACHE_FULL` after that). There is no automatic cleanup.

## Checkpoints and branches

Checkpoints are off by default. The mode is set when the worker starts and stays the same.

| Mode | Start option | Use |
|---|---|---|
| Operations | `--checkpoints` | Every interaction in the editor first saves the whole scene. Undo restores it |
| Boundaries | `--boundary-checkpoints` | Save and restore at chosen points of a trial. No physical undo |

**Operations.** The scene is saved and written to disk before the interaction starts. If this fails, the simulation pauses and the same transaction can be tried again.

- Undo returns to the start of the last operation and opens a new branch. It keeps the playing state and the lease. There is no redo.
- `checkpoint_restore` pauses, starts a new generation and releases the lease.
- A reset starts a new branch without a parent. The older branches stay on disk.
- At most 300 operations can be undone.

**Boundaries.** `checkpoint_save{label}` works while the simulation is paused. `checkpoint_restore{path}` accepts a checkpoint of the same configuration, models, device, graph mode and source code, also in a new worker. Contact forces are not available until the next control step. Scene carry and body drags are refused in this mode.

`checkpoint_query` returns metadata, `checkpoint_export` an archive of the checkpoints, `checkpoint_capabilities` what the scene supports. The export contains no continuous frames and no external assets. See [the file format](../../base/records/INTERFACES.md).

## Recording of operations

With `recording_policy='operations'` the worker writes each command to `operations.sqlite`. Automatic playback is stored as intervals of at most 100 steps, not as single commands. For a replay, sort by `(step, sequence)`: the step that reaches step k comes before the commands with `before.step = k`. Reads of `history` are not recorded. If recording fails, playback stops.

This log contains no continuous frames and is not training data. For frames use `step_sample`:

- `CommandService(..., step_sample=callback)` calls the callback after every control step. `StepRecorder(execution, context, *, every, steps).sample` is such a callback; `render.observation.capture_many` can also be called in it to record images.
- `run_commands(..., samples=path)` writes `ars.samples.v1` and a link to the scene, ready for `ars video`.
- The video stream of the page may drop frames; do not use it as a recording.

## WorkerClient

`ars.app.runtime.session.worker_client.WorkerClient` uses only the standard library.

| Signature | Behaviour |
|---|---|
| `WorkerClient(access, *, timeout=30.)` | `access` is a dictionary or a JSON file (`ars.worker-access.v1`). Only `127.0.0.1` is accepted |
| `.exchange(kind, command=None, payload=None)` | Sends one message and returns `result`. Any error closes the connection |
| `.close()` | Closes the connection, not the worker. Also works with `with` |

A failed transfer does not mean that the command did not run. Connect again and query its `request_id`.

## Record a video

`recording.render_recording(source, out, *, scene=None, renderer='auto', cameras=None, fps=30, speed=1., size=(640, 400), start=None, end=None, device='cuda:0', ...)` renders a recording (`ars.samples.v1`, a file or a run directory) as H.264. The command is `ars video <source> --out x.mp4`.

- The scene is `scene`, or the one linked next to the samples. Its bodies must match the recording, otherwise `RECORDING_SCENE_MISMATCH`.
- `cameras` lists `overview` (a free view that frames the robot and the moving objects) and ids of scene cameras. `out` may be `{camera: path}` for one video each.
- `renderer` is `auto`, `check` or a name. `auto` chooses OVRTX or Nyx for the host and scene. A renderer that you name is never replaced: if it cannot be used, the call raises an error with a code such as `NYX_UNAVAILABLE`.
- `<out>.json` holds the source, the frame numbers and a measurement of each view. If more than half of the frames of a view are black or uniform, `status` is `FAIL` and the command returns 1.

## Designated cameras and LiDAR

`observe_designated_cameras{cameras: [...]}` renders the named cameras of the scene from one state. The answer has `camera`, `step`, `generation`, size and an image file with its hash. It does not contain the camera pose. The full receipt contains the state of the simulation, so pass only `data` to a policy.

`observe_lidar{lidars: [...]}` scans the named LiDAR sensors once (`<robot>_<binding>_<stream>`; an empty list means all) and writes one `.npz` file for each.

`capture_many` reads images, depth and state at the same step. It needs a single world, and every particle body needs a surface. See the [multi-camera guide](../../../../docs/specs/multicamera-rgbd.md).

The editor draws scene cameras as wireframes from `camera_poses[id].world_from_optical`. If the scene does not support this, the field says `unavailable: UNSUPPORTED_SCENE`, and the rest of the state is still published. Policies never see these poses.

## Release rules

For scenes with release rules, state and receipts contain `rule_events: [{rule_id, step}]`. With checkpoints, undo restores the constraint and the events. Without checkpoints, a release is a boundary for undo and redo.

## Prewarm

`prewarm.prewarm(*, repo=None, scenes=(), devices=(), defaults=True, render=True, force=False, background=False, neighbours=False, wait=0.)` compiles kernels into the shared cache.

- Each target runs in a new process: it compiles the scene, makes two steps and draws one picture on CUDA.
- The default targets are a falling object, a Franka arm and two generated scenes with common collision shapes.
- Finished targets are skipped until an installed package changes; `force` runs them again.
- `neighbours` also prepares the scene with some more boxes, because the kernels depend on the size of the model.
- Only one prewarm runs at a time; another one returns `BUSY`, or waits up to `wait` seconds.
- `ARS_PREWARM_NEIGHBOURS=1` lets the editor start this in the background after each load. It needs `ARS_SHARED_KERNEL_CACHE=1`.

## Python entry points

```python
# media/
run(config_path, context, *, device, steps, use_cuda_graph=True, profile=None, checkpoints=False, allow_ik_objectives=False)
record(config_path, context, *, device, steps, every, use_cuda_graph, checkpoints=False)
StepRecorder(execution, context, *, every, steps).sample()
# session/commands.py
CommandService(execution, context, *, capacity=10000, realtime=False, recording_policy='commands', step_sample=None)
CommandService.execute(command); .playback(); .publish_state(); .pause(reason); .tick(now=None); .close()
request(bus, service, command)
run_commands(config_path, commands, context, *, device, use_cuda_graph, checkpoints=False, allow_ik_objectives=False, samples=None)
# session/worker.py, session/process.py
serve(config_path, context, *, device, use_cuda_graph=True, queue_wait_s=30.0, visual_publication=False, checkpoints=False, allow_ik_objectives=False, trial=None, owner_stdin=False, startup_file=None)
WorkerProcess(interpreter, revision, context, *, device, index, stall_s=600, cancel=None, progress=None, use_cuda_graph=True, visual_publication=False, checkpoints=False, allow_ik_objectives=False, spare=None)
WorkerProcess.command(name, *, generation=0, payload=None, request_id=None); .close()
RevisionWorkers(worker_python, context, *, device).start(config, index)
InProcessWorker(service, bus, session_id).dispatch(message)
SparePool(interpreter, context, *, device).start(); .take(); .close()
# session/scene_carry.py, reload/
export(service, *, playing); carry_into(service, carry); entity_identities(config)
SceneReloader(startup, *, gate, holder, broadcast, switched, drop).reload(request_id, value, *, origin)
# session/history.py, session/checkpoint.py, session/segments.py
ControlHistory(*, session=None, capacity=300)
OperationCheckpoints(service).query(payload); .export(payload); .undo(expected_version); .restore(path)
save_segment(...); restore_segment(...)
# control/
describe_articulations(execution)   # ars.articulation.v1, single world
```

`CommandRecordingError` carries the receipt. It means that recording failed, not that the physics did not run. `tick` and `pause` may be called on the owner thread only.
