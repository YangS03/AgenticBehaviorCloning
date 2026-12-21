# ars.app.runtime

This package runs a scene. It contains the worker process, the command service, checkpoints and history, the reload of a changed scene, recording and video, and the precompilation of GPU kernels.

- Physics runs in `Execution` (`ars.world.physics.core.execution`). The thread that creates it is the only one that may touch it. Other threads send requests over the [simulation bus](../../../../docs/architecture/bus-contract.md) and receive copies of the state.
- Rendering is in [`ars.world.render`](../../world/render/README.md).
- The [editor](../../front/editor/README.md), the CLI, the agent tools and [evaluation](../evaluation/README.md) use this package. It must not import them.

Commands, receipts and limits are in [INTERFACES](INTERFACES.md).

## Commands

| Command | What it does |
|---|---|
| `ars run <scene> --device D [--steps 50] [--eager] [--checkpoints]` | Compiles a scene, steps it and saves the state |
| `ars record <scene> --steps N --every K` | Records state frames |
| `ars commands <scene> <script> [--samples]` | Runs a command file and writes a receipt for each command. `--samples` also records every control step, ready for `ars video` |
| `ars worker <scene>`, `ars request` | Starts a local worker, and sends commands to it |
| `ars video <run> --out x.mp4` | Renders a recording as an H.264 video. With `--scene` and `--actions` it runs an action file first; see [the CLI](../../front/cli/README.md#video-from-an-action-file) |
| `ars inspect` | Measures what the cameras of a recording see: visible fraction, occlusion, coverage |
| `ars dev prewarm` | Compiles the kernels of common scenes into the shared cache |

- A scene with its own Python code (behaviour scripts or IK objectives) runs only with `--allow-ik-objectives`. ARS stores a copy of the code with the run.
- Scenes with FBA need `--eager`.
- Checkpoints are off by default and cannot be switched on later; see [checkpoints](INTERFACES.md#checkpoints-and-branches).

## Modules

| Path | Content |
|---|---|
| `session/worker.py`, `process.py`, `spare.py`, `worker_client.py`, `bus.py` | The worker, its process, a prepared spare worker, the client and the bus |
| `session/startup_wait.py` | `StartupWait`: the one time limit for the start of a worker. It waits as long as there is progress, and its error says what it waited for |
| `session/commands.py`, `command_classes.py`, `stepping.py` | The command service and the only function that advances physics |
| `session/history.py`, `checkpoint.py`, `segments.py`, `playback_intervals.py` | Undo and redo, scene checkpoints, segments of a trial |
| `session/trial_requests.py`, `start_state.py`, `check_world.py` | Trials, sampled start states, a second world for checks |
| `session/hand_queries.py`, `observation.py`, `visual.py`, `visual_resources.py` | Contacts and hands, published state, geometry for the page |
| `session/scene_carry.py`, `reload/` | Load a changed scene in a new worker and keep the state where possible |
| `control/robot_motion.py`, `timed_motion.py`, `base_motion.py`, `gripper.py`, `hand_groups.py` | Motions of joints, mobile bases, grippers and hands |
| `control/controller.py`, `controller_child.py`, `controller_sandbox.py` | Run a controller written by an agent in a separate, isolated process |
| `control/policy.py`, `control_targets.py`, `articulation.py` | Actions of a policy, control targets, descriptions of joints |
| `control/set_state.py`, `explore.py` | Set or restore states for debugging |
| `observe/` | Frames of the scene, state of cloth |
| `media/` | Runs, recordings, video, measurements on camera images, robot previews |
| `prewarm.py`, `prewarm_feature.py` | Kernel compilation |

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `ARS_ARTIFACT_ROOT`, `ARS_DATA_ROOT`, `ARS_CACHE_ROOT` | none | Where runs and caches are stored |
| `ARS_SHARED_KERNEL_CACHE` | off | `1` shares compiled kernels between runs |
| `ARS_PREWARM_NEIGHBOURS` | off | The editor compiles kernels for likely next edits |
| `ARS_RENDER_WARMUP` | on | Prepare the renderer at the start |
| `ARS_SPARE_WORKER` | on | The editor keeps a prepared worker, which makes a reload faster |
| `ARS_STEP_PACING` | `off` | `playback` shows the steps of a long command at playback speed |
| `ARS_BUS_QUEUE_WAIT_S` | 30 | Longest time a request waits in the queue, in seconds |
| `ARS_RUN_PROFILE` | on | `0` stops the counters in the run manifest |
| `ARS_BUS_FREEZE_CHECK` | off | Debugging: find code that changes published samples |

## Tests

`python -m unittest tests.unit.test_commands` needs no GPU. Tests with a worker are in `tests/integration` (`test_worker_lifecycle.py`, `test_scene_reload.py`, `test_scene_checkpoints.py`, `test_recording_video.py`); `ARS_TEST_DEVICE` selects the device.
