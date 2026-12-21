# Interfaces of the editor page

This page describes the browser side. The server is in [editor interfaces](../INTERFACES.md), the meaning of commands in [runtime](../../../app/runtime/INTERFACES.md).

## Targets and requests

`InteractionController` (`interaction/controller.mjs`) holds the state of each target. A target is identified by session, generation, configuration, world, kind, entity and part.

- `register(ref, adapter, label)` adds a target.
- `publish(key, {actual, accepted, binding, reason})` takes the state of the backend.
- `select`, `setTool` and `setOrientation` change the interaction. The tools are `select`, `translate`, `rotate` and `gripper`.
- `begin`, `update`, `end` and `abort` form one operation. `invalidate` drops drafts when the generation, the binding or the connection changes.

An adapter converts a pose into a command:

| Target | Command |
|---|---|
| Robot TCP | `tcp_target` |
| Rigid body | `rigid_drag` (a spring) |
| Particle region | `move_particles` (1 to 10000 control steps) |
| Static object | `static_position` |
| Link of an articulated object | `body_drag` (debug tool, off by default) |

Positions are in metres. The page shows XYZ Euler angles in degrees and sends normalised `xyzw` quaternions. "Arrived" means within 0.01 m and 0.05 rad of a TCP target; bodies and regions have no such test.

While the simulation is paused, input changes only the draft. While it runs, a drag sends its latest value and always its last value. `abort` does not turn back physics.

**`RequestQueue`** (`transport/requests.mjs`) keeps the order and has at most one open request. It merges only the intermediate updates of one operation. A request without an answer is sent again after 5 s with the same `request_id`, so an action never runs twice. `close` empties the queue.

## Defaults and keys

| Setting | Default |
|---|---|
| Tool, orientation | translate, world |
| Shown | Geometry and world grid; collision shapes and mesh lines are hidden |
| Steps per advance, steps per region move, speed | 10, 20, 1 |
| Camera | Perspective 45°, near 0.01 m, far 1000 m, Z up |
| Left and right panel | 260 px (200 to 420), 340 px (280 to 520), stored in the browser |

| Input | Action |
|---|---|
| Left button; middle button; Shift + middle button; wheel | Select or drag a handle; rotate; pan; zoom |
| G, R; then X, Y, Z; Shift + axis | Move, rotate; along one axis; in a plane (move only) |
| S, J | Gripper tool; joint tool |
| Ctrl; Shift while dragging | Snap to 0.01 m and 5°; fine movement (0.1) |
| Enter, Esc | Apply, cancel |
| Space; right arrow; Shift + right arrow | Play or pause; one step; N steps |
| Ctrl/Cmd + Z; with Shift | Undo; redo |
| `[`, `]`, numpad period | Undo and redo the view; focus on the target |
| Ctrl + K | Command palette |

A step command while the simulation runs first pauses it. Pausing keeps drafts; a reset discards them.

**Gripper.** The direction and range of each finger come from `gripper.fingers` of the robot description; nothing is fixed per robot. Dragging a handle sends one `actuators` command on release. The forced reset moves the TCP back by 3 cm and then sets the fingers to the commanded opening.

**Messages for a TCP.** `TcpBlockage` reports a target as blocked when the arm has not moved for 0.5 s of simulated time and is more than 1 cm away. `IkNotices` shows the warnings of the IK solution when they change.

## Histories

| History | Owner | Meaning |
|---|---|---|
| Control inputs | Worker | Undo and redo change control only; physics continues from the current state. Used without checkpoints |
| View | Page, 300 steps, lost on reload | Your camera only |
| Checkpoints | Worker, on disk | Undo restores the whole scene |
| Checkpoint browser | Worker index, one page of 50 | Looking does not restore |

The page reads the control history again when `history_version` in the state changes. Undo is not available during an operation, with an unconfirmed draft or with open requests. `pin`, `release`, `ride` and `reset` start a new part of the history. See the [history specification](../../../../../docs/specs/history.md#recoverable-history).

## Checkpoints

With checkpoints, `begin` is sent at the first input, before anything moves. The page keeps only the last input until the worker reports that the checkpoint is saved. `checkpointAction` does the same for single commands (gripper, pin, release).

`checkpoint_query`, `checkpoint_restore` and `checkpoint_export` go through the normal queue. The timeline shows at most 1000 checkpoints of the current branch. After an explicit restore the page must take control again; an undo keeps control and the playing state. `checkpoint_capabilities` says what the scene supports; unknown values are shown as unknown.

## Static objects, several TCPs, contacts

- `static_position{entity, position}` moves a static object that the backend lists in `editable_statics`. It does not rotate or resize it, does not change the scene file and is not possible with checkpoints.
- Every TCP of a robot is its own target. An `actuators` command clears the accepted TCP targets of that robot.
- For SuperDex soft bodies a button reads contact samples once. The number of contacts does not mean that a grasp holds.

## Resources

`SceneLoader` loads the visual manifest and its data, and checks length and SHA-256. A failed download can be repeated and does not restart physics.

| Limit | Value |
|---|---|
| Manifest page, manifest | 128 KiB, 32 MiB |
| One resource, one response | 128 MiB, 1 MiB |
| Arrays in the browser | 192 MiB |
| Parallel requests, timeout | 4, 30 s |

If a required resource is missing, the page can watch but not control. After a reconnect the page does not take control by itself, except after a reload by an agent tool (`lease.policy: "regrant"`).

## Renderer in the viewport

`StreamView` (`viewport/stream.mjs`) sends the camera as `ars.render-view.v1` and draws the frames (`ARSF`). The list of renderers and their options comes from `capabilities.render_stream` of the manifest.

- A new camera is sent at most every 50 ms and only if it changed.
- Frames of another session and older frames are dropped.
- Until the first frame arrives, the browser view stays. A progress card shows `PREPARING`.
- On a refusal or failure the page goes back to the browser view.
- One worker serves one page at a time. Rendering does not change control or history.

Formats: [render contracts](../../../base/contracts/render/README.md). Worker side: [render](../../../world/render/INTERFACES.md).

## Cloth and joints

- FBA cloth with `surface_thickness` is drawn with two faces and an edge. This is display only; contact uses the radius of the backend.
- **Joint tool (J).** For articulated objects that are not robots. The page reads `articulation_info` once and shows a ring for a hinge or an arrow for a slider. Dragging sends `body_drag`: a spring pulls the link, and physics decides whether it moves. Joints with several degrees of freedom have no handle. The properties show value, limits and what stops the joint. Leaving the tool releases the spring.
