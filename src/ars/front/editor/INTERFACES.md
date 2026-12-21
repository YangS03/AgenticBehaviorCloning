# Interfaces of ars.front.editor

Messages to the worker and rules for commands are in [runtime](../../app/runtime/INTERFACES.md). The visual manifest and its limits are in [base.contracts](../../base/contracts/README.md).

## Python

| Signature | Behaviour |
|---|---|
| `serve(config, context, *, worker_python, device, port=8090, editor_root=None, use_cuda_graph=True, checkpoints=False)` | Binds `127.0.0.1` and blocks. The port must be in 1024 to 65535. Writes `editor-http-ready.json`, then starts the worker |
| `create_app(editor_root, startup)` | The aiohttp application without a port |
| `EditorStartup(config, context, interpreter, device, port, ...)` | Owns the worker. `begin()`, `run(attempt)`, `snapshot()` (`ars.editor-startup.v1`), `url()`, `close()`. A failed start writes `startup-failure-NNNN.json` |
| `AttachedStartup(access, session_id, ...)`, `AttachedStartup.of(worker, context)` | For tests: uses a worker that the caller owns. `close()` does not stop it |
| `startup.episode.start(task, preserve_sessions=())` | Starts an episode. `startup.episode.outcome` is the result |
| `startup.episode.request_revision(episode_id, reason)` | Ends a running reconstruction trial as failed. Success, a physical failure and a budget end have priority |
| `startup.reloader.reload(request_id, value, origin=...)` | The same as `POST /scene/reload` |

## Routes

Every request must have a local `Host` and a matching `Origin`; otherwise the answer is 403. There is no other access protection: every process on the machine can connect. Changing physics also needs the control lease.

| Route | Behaviour |
|---|---|
| `GET /startup` | State of the start. The scene is ready when the state is `READY` |
| `POST /startup/cancel`, `/startup/retry` | Body `{attempt_id}`. 409 for an old attempt; retry only after `FAILED` or `CANCELLED` |
| `GET /manifest/{id}/pages/{index}` | One page of the scene description. 409 if the manifest is old or the page is damaged |
| `GET /manifest/{id}/resources/{resource_id}?offset=N` | Geometry data in blocks of 1 MiB. The client checks the hash |
| `POST /scene/reload` | Body `{carry?, expected_config_sha256?}`. Answers when the reload has ended |
| `POST /step/interrupt` | Body `{session_id, client_id, request_id}`. Stops the running `step` of the page that holds the lease |
| `POST /episode/start` | Body `{task}`. Returns `episode_id`, `state`, `cadence_s` |
| `GET /ws` | WebSocket of the page |

The start has a limit of 600 s. Closing a page does not stop the worker; closing the server does.

## WebSocket

- The page sends `ars.editor-hello.v2`. It receives `startup` messages until the scene is ready, then a hello with the manifest.
- At most 8 pages, 120 requests per second and page, 64 KiB per request. `view` has its own limit of 30 per second.
- After a reconnect the page must acquire the lease again. After a timeout it asks for the same `request_id`.
- **`state`**: the server sends each new state as soon as the worker publishes it. A slow page skips to the newest one.
- **`view`**: asks the worker to render the camera of the page. Frames arrive as binary `ARSF` messages. `render_stream` messages report `PREPARING`, `FAILED` and `RELEASED`. Old frames are dropped. See [render contracts](../../base/contracts/render/README.md).
- **`project_edit`**: moves a static object with the command `static_position`; the worker is not rebuilt. The request is refused if the scene has changed in the meantime.
- **`episode`**: `{state, reason, coord, usage}`.

## Scene reload

The page (`scene_reload`) and `POST /scene/reload` use the same function. It always reads the scene file again.

1. A second worker starts with the new scene. The old one keeps running.
2. The old worker pauses and exports its state, and the new one takes it over ([rules](../../app/runtime/INTERFACES.md#scene-reload)). `carry: "none"` skips this.
3. The editor switches and sends `scene_changed`. Pages connect again and load the new geometry.
4. The old worker closes in the background.

If anything fails before the switch, the old worker continues at its former speed. If only files changed that the worker does not read, it is kept.

The receipt `ars.scene-reload.v1` contains `status`, `from`, `to`, `carry`, `lease`, `timing` and `resumed`:

| `status` | Codes |
|---|---|
| `RELOADED` | |
| `FAILED` | `SCENE_INVALID`, `WORKER_FAILED`, `PUBLICATION_INVALID`, `CARRY_FAILED`, `RELOAD_FAILED` |
| `REJECTED` | `STALE_REVISION`, `CHECKPOINTS_UNSUPPORTED`, `RELOAD_UNAVAILABLE` |
| `BUSY` | Another reload is running |

The lease does not move to the new worker, so a page must acquire it again. After a reload by an agent tool, the page that had control does this by itself (`lease.policy: "regrant"`).

## Files of an episode

| File | Content |
|---|---|
| `episode-<id>-task.json` | The task |
| `episode-<id>-outcome.json` | Result, reason, step and usage. The verdict is not sent to the agent |
| `episode-<id>-samples.npz` | One row for each control step (`ars.samples.v1`), if recording is on |
| `episode-<id>-scene.json` | Which scene revision was used |
