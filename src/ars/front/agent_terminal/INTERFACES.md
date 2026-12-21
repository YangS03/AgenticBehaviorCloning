# Interfaces of ars.front.agent_terminal

This page describes the protocols, the enforcement of tiers and the files of a session. Parameters and results of each tool are in [agent tools](../../../../docs/specs/agent-tools.md); what each tier may see is in [agent tiers](../../../../docs/specs/agent-tiers.md). The [README](README.md) gives an overview.

The routes below exist only with `ARS_AGENT_TERMINAL=1`.

| Tier | Id | Meaning |
|---|---|---|
| `build` | 1 | All tools, including changes of the scene |
| `privileged` | 2 | Reads the whole world and controls the robot; no scene changes, no control of time |
| `policy` | 3 | Controls the robot under a policy file (`ars.agent-policy.v1`); sees only robot sensors and designated cameras |

Settings and requests accept the name or the number. Events use the number.

## Events: `ars.agent-event.v1`

Every event has `schema`, `seq` (rising), `t` (Unix seconds), `kind` and `session` (number from 1). Ignore kinds and fields that you do not know.

| Kind | Main fields |
|---|---|
| `session` | `state`: starting, idle, busy, closed, failed; `tier`, `role`, `backend`, `info` (model, effort, directory, sandbox, approval) |
| `message` | `id`, `role`: user, assistant, reasoning; `delta` while streaming, then `text` with `final` |
| `tool_call` | `id`, `tool` (`shell`, `ars/<name>`, ...), `title`, `status`: running, completed, failed, declined, abandoned; `output` (last 64 KiB), `exit_code`, `hint` |
| `file_change` | `changes[{path, kind, diff}]`, `status` |
| `approval_request` | `id`, `action`: command, file_change, ars_tool; `title`, `detail`, `options` |
| `approval_resolved` | `id`, `decision`, `by`: user, backend, timeout, allowance |
| `allowance` | A tool that the user allowed for this session: `state`: granted, revoked |
| `policy` | A new policy file: `version`, `state`: pending, applied; `source` |
| `input` | State of a message sent by the user or a teacher |
| `compaction` | The CLI compressed the context of the session |
| `done` | End of a turn: `status`: completed, interrupted, failed; `usage` (input, cached input, output tokens; total of the session) |
| `error` | `code`, `message`, `hint`, `retrying` |

Error codes are `START_FAILED`, `BACKEND_ERROR`, `BACKEND_EXITED`, `UNSUPPORTED_REQUEST`, `CONFIG_READ_FAILED`, `ARS_TOOLS_UNAVAILABLE`, `API_FALLBACK` and `API_UNAVAILABLE`. The history keeps at most 4000 events; streamed parts are removed when the final event arrives.

The panel hides raw arguments and results. The switch for debug content in its title bar shows everything.

## `GET /agent/status`

Returns `ars.agent-terminal-status.v1`: `enabled`, `backends` (name, available, reason, images), `policy` (default settings), `sessions` (number, state, tier, model, policy, allowances, diagnostics) and `seq`. At most two sessions run at the same time, each with its own process, token and approvals.

## `WS /agent/ws`

After the connection the server sends `{type: "snapshot", status, events}`, then `{type: "event", event}` for each event. Each request gets `{type: "reply", id, ok, error?}`. With two sessions, name the `session` in each request.

| Request | Fields | Effect |
|---|---|---|
| `start` | `backend`, `model?`, `tier?`, `policy?` (absolute path) | Starts a session. At most one `privileged` and one `policy` session |
| `send` | `text` (up to 32768 characters), `image?` (PNG or JPEG data URL), `client_id?` | Starts a turn, or adds the text to the running turn |
| `interrupt`, `stop` | | Ends the turn, or the session |
| `approval` | `approval`, `decision` | Answers a request: `accept`, `accept_session` or `accept_tool_session`, `decline`, `cancel` |
| `revoke` | `tool?` | Withdraws an allowance |
| `models`, `model` | `backend?`; `model` | Lists the models, or changes the model from the next turn on |
| `view`, `capture_result` | | The page reports its camera and answers a request for a picture |

Limits: 4 connections, 20 requests per second each, 4 MiB per message. A connection that falls 4096 events behind is closed; the page connects again and gets a new snapshot.

**Messages during a turn.** The text goes into the running turn if the CLI accepts it, otherwise it waits for the next turn. The `input` event shows `requested`, `accepted`, `committed`, `queued`, `rejected` or `unknown`. After `unknown` nothing is sent again automatically. A change of model or policy takes effect in the next turn.

## Backend

```python
class AgentBackend:
    name: str; label: str; images: bool
    @classmethod
    def locate(cls, environ): ...            # (argv, None) or (None, reason)
    def __init__(self, config, argv, emit, ars=None): ...   # emit(kind, **fields) writes an event
    async def start(self); async def send(self, text, image=None); async def interrupt(self)
    async def steer(self, text, images=None, *, client_id)  # accepted, queued or unknown
    async def respond(self, approval, decision); async def close(self)   # close ends all processes
    def diagnostics(self) -> dict
```

## ARS MCP server

- **Endpoint.** `POST /agent/mcp`, MCP over HTTP with plain JSON answers. It supports `initialize`, `ping`, `tools/list` and `tools/call`. Requests are limited to 1 MiB.
- **Token.** Each session gets a random token in `ARS_AGENT_MCP_TOKEN` of its process. The token decides the session and its tier; an agent cannot claim another tier. A wrong or old token gives 401.
- **Codex.** ARS sets its server, switches off all other MCP servers and plugins for this thread, and passes its rules as developer instructions. If the CLI cannot connect, the event `ARS_TOOLS_UNAVAILABLE` appears.
- **Results.** Text results are compact JSON of at most 24000 characters; images are image blocks. A refused or failed call has `isError: true` and the reason as text.

### Registry

Tools are registered in `tools.TOOLS` as `ToolSpec(write, description, schema, session_allowable=True, auto_approve=None, cls=None, fields=None, gated=None)`.

| Field | Meaning |
|---|---|
| `cls` | Capability class (`tags.CLASSES`), for example `scene-read`, `robot-write`, `sim-time` |
| `fields` | A tag for every field of the result, for example `proprio`, `world`, `image-designated`. The longest matching path counts |
| `gated` | Arguments that need another class. Sessions without it do not see them |
| `auto_approve` | Whether a call with these arguments needs no approval |

Each tool also has one concurrency class in `tools.CONCURRENCY`: `exclusive` (changes the scene), `control` (one at a time), `read` (in parallel) or `free`. A unit test fails if a tool or a result field has no tag.

### Enforcement of tiers

- `tools/list` shows only the tools and arguments of the tier. `tools/call` checks again.
- Fields with a tag that the tier may not see are removed. Fields without a tag are also removed, except for `build`.
- Error texts have a tag too. If the tier may not see the text, it gets a general message.
- A `policy` session has no shell and no web search, except the private shell of `ars eval run`.
- A teacher (`privileged` with a running `policy` session) cannot move the robot; the student holds it.

### Writes

1. The tool checks the arguments and whether a page holds the control lease.
2. The panel asks for approval, unless `auto_approve` applies or the user allowed the tool for this session.
3. The command goes through the connection of the page, as `ars.command.v1`, and appears in the undo history.

Writes are refused when the editor runs with `--checkpoints`. If nobody answers within 840 s, or the turn ends, the action does not run, and the text says that this was not a refusal by the user.

`ars_step` and motions with `steps` also return the measured change of the joints, torques and tracking error.

### Scene revisions

In build mode the scene is a Git repository, separate from the ARS source. Each change is one commit ([scene repository](../../base/project/INTERFACES.md)).

- **Conditions.** The editor started from a scene repository, no uncommitted changes, no checkpoints.
- **Order of a change.** Build and check the files; lock the repository; write and commit; load the new scene.
- **Deferred loading.** By default a change is only committed (`status: "DEFERRED"`). The next tool that needs the running scene loads all changes at once. `reload: true` loads immediately.
- **Failure.** If the scene cannot be loaded, a new commit reverts the changes, the old scene keeps running, and the tool returns the error with both commits.
- **No reload** for files that the worker never reads, such as `log.md` and `evidence/final/` (`status: "COMMITTED"`).
- **Start state.** Joint positions of the running simulation are never written to the scene. Set them with `ars_scene_set_params` (`"<joint>.initial"`) or `ars_scene_set_robots` (`initial_joints`).
- **Input files** are in `.agent/` of the scene repository, the working directory of the agent, which Git ignores. Its limit is 1 GiB. The shell of the agent can write only there.
- **Undo** a scene change with Git, then load the scene again.
- **Parallel calls.** Changes wait for each other; reads run together. After 900 s of waiting the call returns `BUSY`. At most two GPU programs run for each editor.

`ARS_PYTHON` in the shell of the agent is the Python of the worker, so that `"$ARS_PYTHON" -I -m ars assets check ...` works. It is a prepared process and starts quickly; `ARS_WARM_PYTHON=0` switches this off. Policy sessions do not have it.

### Images

| Tool | Picture | Tiers |
|---|---|---|
| `ars_view_capture` | What the user sees now | build, privileged |
| `ars_view_render` | A camera that the agent places | build, privileged |
| `ars_camera_capture` | Designated cameras of the scene | all |

- The page draws the first two; without a page the worker does. A page has 8 s to answer. At most 8 pictures are taken in 4 s.
- A picture never shows an older state than the one at the time of the call. If the page is late, `note` says so.
- `ars_camera_capture` returns only the camera id with the picture, not its pose.
- Pictures are not part of the events. The panel loads them from `GET /agent/image/<session>/<digest>`.

### Guards and observations in motions

`ars_tcp_target` with `steps`, `ars_robot_motion` and `ars_robot_waypoints` accept:

- `stop_if`: 1 to 16 conditions, tested after every physics substep in the given order. Examples: `{"max_force_N": 5, "links": ["wrist"], "against": "wall"}`, `{"entity": "box", "displacement_m": 0.01}`, `{"entity": "box", "tilt_rad": 0.1}`, `{"actuator": "drive", "effort_fraction": 0.9}`. Displacement and tilt are measured from the start of the call. The result `stop` gives the condition, the substep and the measured value.
- `observe`: 1 to 16 names of objects or bodies. The result gives their pose and velocity and a summary of up to 32 contact pairs.

Both need the MuJoCo solver, one world, a paused simulation and no coupling with FBA.

`ars_actuators` accepts `target_force` to limit the force of a gripper within its range, and `release_steps` to open it slowly. A reset or the next normal command restores the full range.

`ars_robot_waypoints(instance, waypoints, ...)` accepts 1 to 32 world poses `[x, y, z, qx, qy, qz, qw]`, each with optional `speed` (rad or m per control step, default 0.01), `tolerance_m` (0.01), `tolerance_rad` (0.05) and `gripper`. It checks each segment for collisions before moving and holds the last target for 30 steps.

## Teacher and student

- `leak.check(message, context)` returns `{ok, hits, text}`. It blocks values of the world (within 2 %, all units), names inside the scene and step-by-step motion orders. Names of the robot and words of the task text are allowed. A blocked message is not sent.
- `leak.format_semantic_review(messages, context)` writes a prompt for a later review of the messages by an agent.
- `budget.Budget(budgets=None)` counts messages, characters, turns, policy writes and output tokens. Defaults are in [budgets.json](../../base/contracts/agent/budgets.json), section `session`. Above a limit both sessions stop with `EPISODE_BUDGET_EXCEEDED`.
- A new policy file from the teacher (`ars_student_policy_write`) is checked and takes effect in the next turn of the student.

## Files of a session

`<run>` is the run directory of the editor.

```text
<run>/agent/session-NNN/rpc.jsonl      messages of the CLI in both directions
<run>/agent/session-NNN/events.jsonl   events as above
<run>/agent/session-NNN/tools.jsonl    every tool call with arguments, result and time
<run>/agent/session-NNN/files.jsonl    versions of the files in the working directory
<run>/agent/session-NNN/stderr.log
<run>/agent/session-NNN/persistence/   records that link turns to simulation states
<run>/agent/blobs/<sha256>             images and file contents
```

- Files are only appended. A log starts a new part after `ARS_AGENT_LOG_BYTES` (default 200 MiB); read all parts with `ars.base.contracts.agent.log_codec.records(path)`.
- The configuration of the CLI and its credentials are not stored.
- File versions are taken when a turn, a command or a change ends. Versions in between are not stored.
- `ars agent export <run> --out <dir> [--session N]` copies a session with its blobs and an index.
- The review tools read only runs below `ARS_AGENT_REVIEW_ROOT` (default: the runs directory of the editor).
