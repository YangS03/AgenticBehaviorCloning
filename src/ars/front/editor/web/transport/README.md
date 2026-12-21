# Requests and loading

This directory sends commands to the server, receives the answers and loads the scene.

**`requests.mjs`: `RequestQueue`**

- At most one request is open. The next one is sent as soon as the answer arrives; inputs within one animation frame are merged.
- Only intermediate updates of the same operation are merged. `begin`, `end`, `abort` and the last value keep their order.
- A request without an answer after 5 s is sent again unchanged, with the same `request_id`. The worker then returns the stored result.
- After a lost connection the old queue is dropped.

**`loading.mjs`: `SceneLoader`**

- Loads the manifest and the geometry of one connection and checks type, shape, length and SHA-256.
- Uses 4 parallel requests with blocks of 1 MiB. All limits are in [INTERFACES](../INTERFACES.md#resources).
- A failed resource can be loaded again.

**Messages.** The page greets with `ars.editor-hello.v2` and sends `ars.editor-request.v1`. Commands are `ars.command.v1`, or `ars.command.v2` with checkpoints. After a scene reload the server sends `scene_changed`, and the page connects again.
