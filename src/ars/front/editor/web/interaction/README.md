# Interaction state

This directory holds the state of the interaction: selection, tool, target poses, operations and histories. It does not use the DOM, Three.js or Python.

| File | Content |
|---|---|
| `controller.mjs` | `InteractionController`: selection, tool, orientation, and `actual`, `accepted` and `draft` of each target |
| `history.mjs` | `OperationHistory`: a copy of the control history of the worker |
| `checkpoints.mjs` | `CheckpointHistory`: one page of the stored checkpoints |
| `checkpoint-action.mjs` | Single commands that must wait for a checkpoint |
| [targets](targets/README.md) | From a target pose to a command |

Rules:

- The worker decides what is true. The page shows its published state and does not invent results.
- `begin` fixes the reference pose and the orientation of an operation.
- While paused, a draft must be applied. While running, intermediate values are merged and the last value is kept.
- After a reset, a lost connection or lost control, old input is dropped. A late refusal does not cancel a newer operation.
- Cancelling does not turn back physics.
- With checkpoints, no command is sent before the worker confirms that the checkpoint is saved.

See [INTERFACES](../INTERFACES.md) and the [frontend specification](../../../../../../docs/specs/frontend.md#unified-interaction).
