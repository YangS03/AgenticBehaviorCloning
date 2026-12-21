# Architecture

The rules that ARS code follows: what counts as generic, where a parameter belongs, who owns the state, and how commands reach the simulation. The package layers and what each package does are in [layers.md](layers.md).

![Package layers](diagrams/01-layer-architecture.svg)

The [capability tree](diagrams/04-capability-tree.svg) lists what the framework can do; agents search it when they build a scene.

## Generic code and specific data

Code is generic if it depends only on explicit inputs and works for other instances. A name such as `panda` or `cloth` says nothing about that.

| Kind | Where it goes | Example |
|---|---|---|
| Mechanism | `src/ars` | command bus, inverse kinematics, recording |
| Physics algorithm | a physics backend or effect | cloth mesh, rod centreline |
| Robot description | a robot pack, loaded explicitly | joint names, TCP, finger mapping |
| Placement in a scene | the scene file | base pose of the robot at a table |
| Control and physics settings | versioned settings of the pack or scene | gains, contact settings |
| Task logic | the task directory | a folding target, a path around one pole |

`src/ars` never imports from `examples/`: physics must build and run without that directory.

## Robots

- **Three separate records.** `RobotDefinition` holds the model, joints, TCP, actuators and hardware limits. `RobotInstance` holds the base pose and the effector ids in one project. `ControlProfile` holds the controller type, gains and speeds. Changing the gripper means binding the TCP and the collision model again.
- **Not every end effector is a gripper.** `GripperSpec` describes a parallel jaw only. Suction cups and dexterous hands declare their own actuators and action schema; an unsupported capability returns an error.
- **Address by id.** Tasks bind roles such as "work arm" to an `effector_id`. Code does not guess an arm from left/right, list order or index 0, and an id out of range is an error.
- **No assumed workbench.** World, support, robot base and TCP frames are stored separately. If a mounting relation is missing, ARS asks for it instead of guessing.
- **Explicit loading.** Robot packs are read from `content/robots/<category>/<pack>/` (`manifest.json`, `semantics.json`, model files). Reading a pack does not execute Python, and nothing is discovered by scanning the checkout.

## Physics and multiple worlds

![Physics stack](diagrams/03-physics-stack.svg)

- A backend declares which bodies, joints and particles it owns. [`world/physics/core/registry.py`](../../src/ars/world/physics/core/registry.py) refuses combinations that do not work together.
- Every contact is computed by exactly one engine.
- Native backends and external engines keep their own time stepping.
- A reset restores the state inside the external engine as well.
- Indices, observations, contacts, randomisation and goal state are separate for each world.
- Numeric comparisons on the GPU use measured tolerances, because CUDA runs are not bit-identical by default.

## State and commands

![Processes and files of a run](dataflow.svg)

| Object | Holds | Changed through |
|---|---|---|
| Project | initial scene, content references, tasks | project transactions |
| Session | current model and control state | the worker's command queue |
| Evaluation job | fixed scene, policy, goal and sampling plan | the evaluation runner |

- The pose of an object in a running session never changes the project by itself. "Use the current state as the initial state" is an explicit edit.
- The editor, the MCP server and the Python API send the same commands through the same dispatcher.
- A control command names the session, generation, effector or entity, frame, units and `request_id`. An edit command names the project, the base revision and the patch.
- Sending a command again with the same `request_id` does not apply it twice. A timeout does not mean that the command was not executed: ask for its result.
- After a reset or a rebuild, queued commands of the old generation are refused or cancelled.
- Recordings keep three kinds of action apart: scene edits, observation tools, and robot control. Editing an object to its target place is not a success of the robot.

The simulation thread owns the physics state and publishes it over the [simulation bus](bus-contract.md).

## Dependencies

The `ars` package itself has no required dependencies. Contracts, project files and recordings can be read without Newton or Warp; physics, inverse kinematics and renderers need the main environment ([SETUP.md](../../SETUP.md)). Optional extras are listed in [pyproject.toml](../../pyproject.toml).

## Paths and settings

- Outputs go to `<data root>/runs/<task_id>/<run_id>/`. `ARS_DATA_ROOT` and `ARS_CACHE_ROOT` set the roots; by default they are `data/` and `cache/` in the artifact root. Relative paths and paths inside the checkout are refused.
- Settings are applied in this order: schema defaults, a named profile, the project or task, the command line.
- Environment variables set paths, devices and credentials, never physics parameters.
- Unknown fields in a scene or task file are errors.

## Adding to ARS

- Run `ars dev check --repo .` before you send a change. It checks the package layers, dependencies, file locations and the links of the capability tree, and prints JSON with each problem.
- `ars dev new task <name> --output <dir>` creates a task from a template.
- `ars dev smoke` and `ars dev verify` run short physics checks.
- Third-party code and assets keep their licence and a record of their source.

See also [adding a reinforcement learning task](new-rl-task.md) and [scenes, objects and tasks](../specs/extension.md).
