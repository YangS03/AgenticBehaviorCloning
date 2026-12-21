# ars.base.contracts

Pure Python contracts shared by scenes, the runtime, rendering, learning and agents: configuration, commands, cameras, coupling descriptions, checkpoint data and JSON validation. The package does not start Newton or Warp, does not scan for plug-ins and owns no physics state.

## Scope

- This is the lowest layer (rank 0 of the base group, see [layers](../../../../docs/architecture/layers.md)). It imports neither `newton`, `warp` and `numpy` nor base.sim, world and app.
- Each document type has its own version (scene `schema_version`, robot pack v1/v2, command v1/v2, state records). The versions are not interchangeable.
- Optional extensions that a scene does not declare (FBA, objects, solver_options and so on) are not serialized, so they do not change its fingerprint.
- Checkpoints are off by default. The configuration preflight only names the guards it needs; the built owner decides whether a scene can be restored. Published states and host sidecars are not checkpoints.
- Format, unit and value errors raise `ValueError`. The caller handles file read errors.

## Subpackages and modules

| Entry | Content | Main users |
|---|---|---|
| [scene](scene/README.md) | Scene configuration, fingerprint, release rules, behavior sidecar, repository references | base.project, world.scene.compiler, app.runtime |
| [protocol](protocol/README.md) | Commands, host channels, editor requests, visual transport, JSON line protocol | worker, CLI, editor server |
| [render](render/README.md) | Cameras, appearance and materials, render scene, viewport streaming, image content checks | world.render and its backends |
| [robots](robots/README.md) | Robot packs, parts, sensors, control stack settings, playtest thresholds | robot packs, reconstruction checks, RL reset sets |
| [physics](physics/README.md) | Physics seam, physics effects, coupling description, mechanism rules | Execution (world.physics.core.execution), world.scene.compiler |
| [recording](recording/README.md) | Recording streams, replay bindings, expert trajectories | recording, robot replay, learning data export |
| [learning](learning/README.md) | RL task (ars.rl-task), reset sets, randomization, task backend protocol | app.learning |
| [agent](agent/README.md) | Agent budgets (`budgets.json`), policy session settings, log codec, reconstruction exceptions, usage, Codex backend choice | agent_workflows, front.agent_terminal, base.project.bundle |
| [checkpoint.py](checkpoint.py) | Checkpoint data values, size limits, configuration preflight `assess_configuration` (see [physics](physics/README.md#checkpoint-data-and-admission)) | Execution, base.records.checkpoint, app.runtime |
| [solvers.py](solvers.py) | Solver rows `SOLVERS` / `ITERATIONS` (plain data, no engine import) and scene range checks (`require`, `check_rules`, `check_*`), see [physics](physics/README.md#solvers) | scene contracts, `assess_configuration`, world.physics.core.registry |
| [validate.py](validate.py) | Shared field checks: unknown fields, finite numbers, vectors, identifiers, JSON parameters, reads that reject duplicate keys | every contract module |
| [env.py](env.py) | Location of the dependency environment of this interpreter (runtime.json of the launch overlay, or ars-env.json of a dev venv) | Codex backend, asset library, Blender settings, `ars dev` |
| [world_frame.py](world_frame.py) | Axes, units, xyzw quaternions, environment map direction; `tcp_pose_in_base`, `cloth_corner` | scenes, rendering, robots, learning |

## Coordinates and parsing

`world_frame.py` defines meters, Z up, xyzw quaternions, the environment map direction and the TCP-to-base transform. Every render backend converts from it. Parsing a scene configuration returns an immutable value; `SceneConfig.sha256` is the fingerprint of its canonical JSON.

`ars dev check` checks the layers and import limits of the whole package.
