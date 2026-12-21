# Editor design

This page explains the ideas behind the browser editor and the rules for changing it. For its use see the [editor README](../../src/ars/front/editor/web/README.md), and for keys, messages and default values the [editor interface](../../src/ars/front/editor/web/INTERFACES.md).

## Principles

- The page shows the state and sends input. The server passes messages on. The worker process is the only owner of the physics.
- People and agents use the same commands, the same control lease and the same error results.
- A control is active only if the scene really supports it. Otherwise the page says why it is disabled.
- What you see in the page (view, layout, visible layers) never changes the simulation or the project.

<a id="unified-interaction"></a>
## Targets and operations

Everything you can move is a target: the TCP of a robot, a free rigid body, a region of a soft object, or the position of a static object. You select targets in the viewport, the outliner or a menu; all of them share one selection.

| Target | What a drag does |
|---|---|
| Robot TCP | Sets a TCP target. Inverse kinematics and the motors of the robot follow it |
| Free rigid body | Pulls the body with a spring of limited force |
| Soft region | Moves a declared region after you have attached it |
| Static object | Moves its position in the scene |

The page keeps three values for each target: the **draft** you are editing, the last target **accepted** by the worker, and the **actual** pose. The gizmo shows the draft. "Accepted" does not mean "reached".

A drag, a number you type and a keyboard command all follow the same path: `begin`, any number of `update`, then `end` or `abort`.

- Intermediate updates can be merged, but the last value before `end` is always sent.
- Losing the pointer or the focus aborts the operation. Esc stops further input; motion that already happened stays.
- While the simulation is paused, a drag changes only the draft until you apply it.
- After a reset, a restore, a reconnect or a loss of control, old drafts and late answers are dropped.
- With [checkpoints](history.md#operation-start-checkpoints) on, the scene is saved at `begin`.

<a id="interaction-workspace"></a>
## Workspace

```text
+-----------+-------------------------------+--------------+
| Outliner  | tools                 renderer| Inspector    |
| search    |                               | target pose  |
| tree      |           viewport            | actual /     |
|           |                               | accepted /   |
| layers    | axes                          | draft        |
+-----------+-------------------------------+--------------+
| play, step, speed                            undo, redo  |
| checkpoint timeline                                      |
| status line                                              |
+----------------------------------------------------------+
```

- The left, right and terminal panels fold into narrow strips (keys T, N and Ctrl+`). Widths are remembered in the browser only. Below 960 px the side panels become drawers.
- The viewport has one main view. It draws in the browser; if you switch to a server renderer, the browser picture stays until the first new frame arrives.
- The timeline shows checkpoints. One click shows the data of a checkpoint, a double click restores it after a confirmation.
- Ctrl+K opens the command palette. It runs registered actions only, not code.

<a id="blender-alignment"></a>
## Blender conventions

The look and the keys follow Blender 4.5 where the meaning is the same; ARS does not contain Blender code or icons.

- X is red, Y is green, Z is blue; Z points up.
- G moves, R rotates. X, Y or Z locks an axis; Shift+X, Y or Z locks the plane. Shift is precise, Ctrl snaps to 0.01 m and 5°. Enter confirms, Esc or the right button cancels.
- The middle button orbits, Shift+middle pans, the wheel zooms. A click on an end of the axis widget looks along this axis.
- "World" and "Local" set the direction of the gizmo. Its centre is the TCP, the anchor of the body, or the centre of the region.
- S opens and closes a gripper. There is no scale tool, because size changes mass and contact.

<a id="scene-startup-delivery"></a>
## Scene start and resources

The page opens before the physics is ready and shows the stage of the start: configuration, assets, model, GPU setup, resources. A failed start keeps the page open with the error.

The worker then publishes an immutable manifest of the scene. The page loads meshes one by one over HTTP and checks their hashes; positions arrive over the WebSocket. Old frames may be dropped, but answers to commands never are. Until all required meshes are loaded, you can look around in the page but not write to the scene.

Several pages can watch the same run. Only the page with the control lease can write. The server listens on 127.0.0.1 and refuses requests from other hosts and origins.

<a id="frontend-code-boundary"></a>
## Code boundary

All code that runs in the browser is in `src/ars/front/editor/web/`:

| Directory | Content |
|---|---|
| `main.mjs`, `index.html`, `style.css` | Start-up. `app.js` is the bundle that `tools/build.mjs` writes; do not edit it |
| `interaction/`, `interaction/targets/` | Selection, drafts, operations, one adapter for each kind of target |
| `viewport/` | Camera, gizmo, picking, geometry |
| `ui/` | Panels, toolbar, timeline |
| `transport/` | WebSocket, manifest, resource loading |
| `assets/icons/`, `theme/`, `vendor/` | Icons, colours, third-party files with their licences |

Do not add physics, robot-specific code or example names there. A new physics command starts in the [runtime](../../src/ars/app/runtime/README.md) and its contracts; the page then uses it. The server serves a fixed list of paths and never the whole repository.
