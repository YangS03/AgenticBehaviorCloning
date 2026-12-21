# Panels of the page

The panels only show data that `main.mjs` gives them. They hold no second copy of the targets.

| File | Content |
|---|---|
| `workspace.mjs` | Layout, tabs, scene list, commands |
| `inspector.mjs` | Properties: actual, accepted, draft and difference |
| `playback.mjs` | Play and pause |
| `timeline.mjs`, `checkpoints.mjs` | Timeline and stored checkpoints |
| `palette.mjs` | Command palette (Ctrl+K). It runs only registered commands |
| `articulation.mjs` | Joint tool |
| `notices.mjs`, `ik-notices.mjs` | Messages, event log, IK warnings |
| `loading.mjs`, `scene-reload.mjs` | Progress of the start and of a reload |
| `agent.mjs` | Agent sessions |

- **Layout.** Scene list on the left, 3D view in the middle, properties on the right, playback, timeline and status at the bottom.
- **Play button.** It shows the real state of the worker. While a request is open it is grey.
- **Messages.** A new success clears the old error of the same target only. All messages are also in the event log.
- **Cameras.** Scene cameras have their own group in the scene list. The properties show position, orientation, intrinsics and mount. You cannot edit them here.
- **Timeline.** Looking at a checkpoint does not change the 3D view.

See [INTERFACES](../INTERFACES.md).
