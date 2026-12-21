# Extending ARS

You can add most things to ARS as data: a file in `content/` or in your own scene. This page lists the entry points and the rules that apply to all of them.

| You want to add | Do this | Check it with |
|---|---|---|
| A rigid or articulated object | Build an object pack from a mesh or an MJCF file; see [assets](../../src/ars/world/assets/README.md) | `ars assets check`, `ars assets drop-check` |
| A robot | Import a URDF or MJCF, or compose an arm, a hand, a base and sensors; see [robots](../../src/ars/world/robots/README.md) | `ars robots check`, `ars robots playtest` |
| A scene | Write `scene.json`, or let the agent build it with the `ars_scene_*` tools; see [agent tools](agent-tools.md) | `ars run`, `ars render-view` |
| A task | Write `ars.task.v2` with Goals; see [tasks](../../src/ars/base/tasks/README.md) | `ars eval run` |
| A policy | Use the Gymnasium environment or a controller; see [evaluation](../../src/ars/app/evaluation/README.md) | `ars eval run` |
| An RL task | See [new RL task](../architecture/new-rl-task.md) | `ars train` |
| A physics effect | Write an effect plugin; see [effects](../../src/ars/world/physics/effects/README.md) | its own physics test |
| A capability or a piece of knowledge | Add a leaf to the capability tree or the knowledge tree | `ars tree` |

## Rules

- **Use data first.** A new object, scene or task needs no Python. If it does, it is probably a missing general feature.
- **Keep one physics path.** Rigid and articulated objects become MJCF and run in MuJoCo. Do not add a second loop next to it.
- **Keep the state in the framework.** Timers, random numbers and checkpoints belong to ARS. Your own functions should depend on their inputs only.
- **Load explicitly.** ARS does not search directories for code. A scene names every file and plugin it uses.
- **Refuse clearly.** If something cannot be simulated, stop with an error that names the field. Never replace it silently by something simpler.
- **Do not name a robot, object or example in framework code.** Put special values into its pack.

## Objects in a scene

An entry of `objects` in `scene.json` names an object pack, a pose, and whether the base is fixed or free. Mass and inertia come from the pack; state the source or the density you assumed.

Tree-shaped mechanisms with hinge, slide and fixed joints are supported, with limits, damping and friction. Closed loops, equality constraints and tendons run, but test them for your mechanism. Ball joints in the kinematic chain, MuJoCo plugins and mocap bodies are refused.
