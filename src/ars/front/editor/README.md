# ars.front.editor

The local editor: an HTTP and WebSocket server on `127.0.0.1` and a web page. Physics stays in the worker of [`ars.app.runtime`](../../app/runtime/README.md). The editor carries messages, manages who has control and shows the scene.

## Usage

Start it from a checkout with the launcher, `tools/scripts_linux/editor.sh` or `tools/scripts_win/Start-Editor.ps1`; see the [page README](web/README.md). The command behind it is:

```
ars editor CONFIG --worker-python PY --device cpu|cuda:N --candidate SHA [--port 8090]
           [--checkpoints | --boundary-checkpoints] [--allow-ik-objectives] [--eager]
           [--editor-root D] [--output-root D] [--cache-root D]
```

From Python, call `serve(config, context, worker_python=..., device=..., port=8090)`. A small client can read the state with `WorkerClient(access_file).exchange("display")`. To change something it must first acquire the control lease.

## Modules

| Path | Content |
|---|---|
| `server.py` | Routes, start and retry of the worker, scene reload |
| `episode.py` | Episodes: the worker judges the Goal, the editor handles the task, the agent sessions and the result |
| `web/` | The page; see its [README](web/README.md) |

The routes and messages are in [INTERFACES](INTERFACES.md). The optional agent panel is in [agent_terminal](../agent_terminal/README.md).

## Behaviour

- **Start.** The page opens before the scene is ready and shows the progress. "Server ready", "scene ready" and "geometry loaded" are separate steps.
- **Reload.** After a change of the scene file, the editor builds a second worker, carries over the state of unchanged objects and switches. The page stays open.
- **Episodes.** `POST /episode/start {"task": <ars.task.v2>}` starts one. The worker tests the Goal at the start and after every control step, independent of the page. The first result (success, budget used up, or error) pauses the simulation, stops the agent sessions and is written to `episode-<id>-outcome.json`. Recorded episodes also write `episode-<id>-samples.npz` for replay and video.
- **Budgets.** `usage` counts simulated steps, wall time, output tokens and turns. Input tokens are recorded but do not count.
- A scene cannot be reloaded by a user during an episode. If the generation changes, the episode ends with an error.

## Limits

- Only pages and tools on the same machine can connect. There is no public API.
- Camera views need a single world.

## Tests

`python -m unittest discover -s tests/unit -p 'test_editor_*.py'`; page tests are in [tests/editor](../../../../tests/editor/README.md).
