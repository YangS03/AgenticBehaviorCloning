# ars.front.agent_terminal

This package connects coding agents to ARS. It runs the agent command line program (CLI), shows its session in the editor, and offers all ARS tools (`ars_*`) to it over MCP. It does not run physics: every read and write goes through the worker of the editor.

- How to use each tool: [agent tools](../../../../docs/specs/agent-tools.md)
- Roles and what each may see: [agent tiers](../../../../docs/specs/agent-tiers.md)
- Protocols, events and records: [INTERFACES](INTERFACES.md)
- The workflows that use these sessions: [agent workflows](../../../../docs/architecture/agent-workflows/README.md)

## Switch it on

| Variable | Effect |
|---|---|
| `ARS_AGENT_TERMINAL` | Shows the agent panel in the editor. Off by default; see [SETUP](../../../../SETUP.md) |
| `ARS_AGENT_MCP` | Offers the ARS tools. On when the panel is on; `0` switches them off |

All switches are in `session/config.py`. They are read once at the start, and a wrong value is an error. You install the agent CLI and sign in yourself. Codex and Antigravity (`agy`) are supported.

## How it works

```
agent CLI (codex app-server, or agy acp)
   |  backend/: one adapter for each CLI
   v
events ars.agent-event.v1      session/events.py
   |  session/service.py: at most 2 sessions for each editor
   v
/agent/status, /agent/ws       session/routes.py, 127.0.0.1 only
   v
editor page                    ../editor/web/ui/agent.mjs

ARS tools:
agent CLI -- POST /agent/mcp with a token --> session/mcp.py --> tools/
   read:  own connection to the worker, no lease needed
   write: through the page that holds control, as ars.command.v1
```

## Modules

| Path | Content |
|---|---|
| `session/service.py`, `agent_session.py`, `routes.py`, `events.py`, `config.py` | Sessions, HTTP and WebSocket, events, settings |
| `session/mcp.py`, `headless.py` | The tool server, also without an editor (`ars eval run`, `ars.env`) |
| `session/eval_*.py`, `workspace.py` | Tools, shell and private directory of an agent under evaluation |
| `session/delegate*.py` | Child sessions that work in parallel on their own Git line, and the merge |
| `session/budget.py`, `session_log.py` | Limits and the record of a session |
| `backend/` | Adapters for the CLIs, tier tags, policy file, leak check, blocked paths |
| `tools/core.py` | Tool registry; state, IK and FK, targets, actuators, play, step, undo |
| `tools/scene.py`, `scene_behavior.py`, `robot.py`, `cloth.py` | Build a scene: objects, robots, cameras, rules, cloth |
| `tools/vision.py`, `frame.py`, `lidar.py`, `contacts.py`, `grasp.py` | Images, coordinate frames, LiDAR, contact forces, grasps |
| `tools/watch.py`, `controller.py` | Values sampled in every step, and controllers written by the agent |
| `tools/knowledge.py`, `docs.py` | Knowledge tree, capability tree and instructions |
| `tools/plan.py`, `policy.py`, `annotate.py` | Tools of a teacher for its student |
| `tools/calls.py`, `warm_python.py` | Long calls, and a prepared Python interpreter for short start times |

## Behaviour

**Roles.** A session has the tier `build`, `privileged` or `policy`. A policy session sees only what a real robot can measure. It needs a policy file unless a privileged session controls it.

**Permissions.** By default the agent may write to its workspace, and you approve each command and file change in the editor: allow, allow for this session, refuse, or refuse and stop.

**Life of a session.** The session belongs to the editor. A page reload or a second tab shows the same session. Closing the editor ends the CLI process. Codex threads do not appear in your Codex history.

**Isolation.** The tool token is random for each session and never written to a file. Other MCP servers, plugins and app connectors of your Codex configuration are off inside the session; your configuration is not changed. The shell of the agent has no `git`.

**Your view.** With the camera button next to the input, each message includes a picture of your current viewport and the camera position.

**Teacher and student.** Messages of a teacher pass `leak.check`, which blocks names and values that the student must not know. Messages, tokens and time are limited by [budgets.json](../../base/contracts/agent/budgets.json); the limits count output tokens.

**Add another CLI.** Write a subclass of `AgentBackend` that produces the same events and add it to `BACKENDS` in `session/service.py`. The page needs no change.

## Rules for the tools

- Tools and parameters contain no names of robots or objects. The agent reads the names with `ars_scene` and `ars_articulations`.
- The agent moves objects only through the robot: `ars_tcp_target`, `ars_actuators`, `ars_robot_motion`, then `ars_play` or `ars_step`. There is no tool that sets joint positions in a trial. `ars_set_state` and `ars_explore_snapshot` are for building and debugging only.
- Writes need the control lease of a page and can be undone. Undo restores the control target; bodies stay where the physics left them.
- A write is approved at most once. Motions with a fixed number of steps, such as `ars_robot_motion`, need no approval.
- An IK result outside the tolerance is applied and reported. With `max_residual_m` it is refused.
- In build mode each change of the scene is a Git commit in the scene repository. If the editor cannot load it, the commit is reverted and the old scene keeps running. See [scene revisions](INTERFACES.md#scene-revisions).
- Joint torques come from the MuJoCo solver. Other solvers report them as unavailable. Motor currents are not modelled.
- A call of more than 600 s first returns `RUNNING` and a `call_id`; the same call with this id fetches the result.

## Limits

- At most two sessions for each editor, plus the child sessions of a build.
- If you start the editor over ssh on Windows, shell commands of the Codex sandbox may time out (`timed out ... connecting runner pipe-in`). Start the editor from a desktop session.
- If the Windows sandbox fails, the panel shows a hint what to do.

## Tests

`python -m unittest discover -s tests/unit -p 'test_agent_*.py'`. The page is tested in `tests/editor/agent.test.mjs`.
