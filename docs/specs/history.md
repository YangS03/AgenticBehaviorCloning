# Checkpoints and history

ARS keeps three kinds of history. They are independent of each other:

| History | What it restores | Where |
|---|---|---|
| Undo and redo | the last control targets | editor, `ars_undo`, `ars_redo` |
| Checkpoints | the physics state of the whole scene | runs started with `--checkpoints` |
| View history | the camera of this browser page | editor |

For fields and commands see the [runtime interface](../../src/ars/app/runtime/INTERFACES.md) and the [editor interface](../../src/ars/front/editor/web/INTERFACES.md).

<a id="recoverable-history"></a>
## Checkpoints

- A run has checkpoints either on or off for its whole life. The default is off. Start with `--checkpoints` to switch them on. A scene with a physics backend that cannot save its state is refused at the start; see [known gaps](../known-gaps.md).
- A checkpoint holds the complete scene: positions, velocities, solver history, controllers, task state and the state of every active backend. A visible frame or a list of joint positions is not a checkpoint.
- Files live under `checkpoints/` in the run directory: an SQLite index (`index.sqlite`), one immutable `blobs/<id>.npz` for each state, and receipts. The file format is `ars.scene-checkpoint-file.v3`.
- By default the editor keeps the checkpoints that are still referenced. `--keep-checkpoints` or `ARS_KEEP_CHECKPOINTS` changes this.
- A restore pauses the simulation, releases the control lease and starts a new branch. The old future stays in the history. A failed restore never leaves a half-restored state.

A state is valid only for the same scene, the same assets and compatible code. After a change of the scene, compile again and replay the actions.

<a id="operation-start-checkpoints"></a>
## When a checkpoint is taken

With checkpoints on, ARS captures the scene at the start of every operation, for example when you begin to drag a target:

1. The page sends `begin`. The worker captures the state at the next control step, before the operation has any effect.
2. The worker answers `ready`. Only then do the actions of this operation take effect.
3. `end` closes the operation. Cancelling an operation does not roll the scene back; restore the checkpoint if you want that.

Writing to disk happens in the background from a copy. An operation can therefore be `ready` before its checkpoint is durable; the interface reports both. Changing only the browser view does not create a checkpoint.
