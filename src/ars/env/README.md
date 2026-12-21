# Single task environment

```python
from ars.env import EnvConfig, open_env
scene = "examples/playground/rl-reach/scene.json"
task = "examples/playground/rl-reach/task.json"
with open_env((scene, task), EnvConfig(device="cpu")) as env:
    spec = env.spec()
    observation, status = env.reset()
    start = env.checkpoint()
    result = env.step({"name": "step", "payload": {"count": 5}})
    images = env.render(spec["cameras"])
    observation, status = env.restore(start)
```

Pass a sealed scene with an embedded task, or pair a scene with its task file. A seed selects the task instruction and, when the task declares `start_state`, draws the start of the episode; without one the scene start is fixed. Reward is 1 on success and 0 otherwise. Native commands retain their worker step counts. A policy `act` applies a bounded action and advances one tick. Camera values are encoded image bytes. Set `EnvConfig(camera_renderer='nyx_fast')` on CUDA for particle splats. The default is the scene renderer; `'auto'` picks the best one of the host and scene, and `env.camera_use()` tells which one drew. Boundary checkpoints require a backend with checkpoint support.

## Headless MCP

For a solver session, call `reset()`, then use `async with attach_mcp(env) as endpoint` from `ars.front.agent_terminal.session.headless`. Send MCP requests to `endpoint.url` with the session bearer `endpoint.token`. Place controller modules in `endpoint.workspace`, or pass the agent directory as `workspace=`. The endpoint takes the checked robot policy from `EnvConfig.policy`.
