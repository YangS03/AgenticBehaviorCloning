# Package layers

The packages under `src/ars` form five groups. A package may import from lower groups, and inside its own group from packages with a lower rank. Packages with the same rank do not import each other. `ars dev check` enforces this; the lists are `GROUPS` and `PACKAGES` in [`src/ars/front/cli/dev.py`](../../src/ars/front/cli/dev.py).

~~~text
base    contracts 0 = process 0 < records 1 = sim 1 < project 2 < tasks 3
world   assets 0 < robots 1 < physics 2 < scene 3 = render 3
app     runtime 0 < evaluation 1 < learning 2          (the public package ars.env counts as evaluation)
agent_workflows_verified    depends on base.contracts and base.process only, plus a few light readers
front   agent_terminal 0 < editor 1 < cli 2
~~~

## What each package does

| Package | Responsible for | Does not |
|---|---|---|
| `base.contracts` | shared declarations, specs, messages, versions, validation | initialise the GPU or pick a robot |
| `base.process` | subprocess tools: stall watchdog, progress lines, cleanup | import other ARS packages |
| `base.records` | writing, reading and converting recordings and checkpoints; output paths (`RunContext`) | initialise physics when it only reads |
| `base.sim` | low-level execution state: checkpoints, health, readback | read task files or know the editor |
| `base.project` | project files, versions, transactions, asset references | write running poses back into the initial scene |
| `base.tasks` | task model, parser, sampling of initial states | run a simulation |
| `world.assets` | import, materials, feature and mesh measurements | discover tasks |
| `world.robots` | robot packs, loading, inverse kinematics, action mapping | assume a particular arm, two arms or a parallel gripper |
| `world.physics` | backends, coupling, effects, the control stack, Newton model builders | read task files |
| `world.scene` | turning a scene declaration into an executable scene | create the user interface |
| `world.render` | renderers, camera and LiDAR observation, viewport stream | change physics state |
| `app.runtime` | sessions, command execution, state publishing, video capture | manage project versions |
| `app.evaluation` | running a fixed task with a policy: environment, fleets, goals, results | change the environment to help a policy |
| `app.learning` | reset sets, vectorised tasks, PPO, distillation, model-based RL, render randomisation | relax physics or attach objects to the robot |
| `agent_workflows_verified` | the reconstruction workflows, their checks and tools, teacher/student collection, knowledge and capability trees | import Newton or Warp; it drives physics through injected ports |
| `front.agent_terminal` | the embedded agent: sessions, tools, backends | define its own command semantics |
| `front.editor` | HTTP and WebSocket server, web client | define its own command semantics |
| `front.cli` | the `ars` command; puts the parts above together | |

Inside `app.learning`, the methods (`ppo`, `distill`, `mbrl`) do not import each other, and tasks do not import methods.

## Light packages

`base.contracts`, `base.process`, `base.records` and `base.tasks` must not import `newton`, `warp` or `numpy` at module level. This keeps the readers and the server start fast and usable without a GPU. The few functions that need arrays import NumPy inside the function. The agent workflows may import a short list of light readers (`LIGHT_READ_EDGES` in `dev.py`), whose own imports must be light too.

## How physics stays independent

- `world.scene` builds the executable scene and passes hooks, boundaries and checkpoint owners into `Execution` (`world.physics.core.execution`). `Execution` does not import scenes or robots.
- The agent workflows start simulations through a worker port that `front.cli` injects. A separate worker process owns the physics.
- When a project bundle needs a robot, the caller passes in the `RobotManager`.

## Other checks of `ars dev check`

- `src/ars` contains only the groups above, and each group only its own packages.
- No import cycles between packages.
- Modules named in strings (`python -m ars...`) exist and follow the same layers.
- Every document and module that the capability tree refers to exists.
- Modules that only re-export another module are refused.
- Limits on file count, file length and private imports (`tests/unit/flat_files.json`, `tests/unit/structure_ratchets.json`) may only go down.
