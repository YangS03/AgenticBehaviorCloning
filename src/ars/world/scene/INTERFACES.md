# ars.world.scene interface

```python
compile_scene(config: SceneConfig, *, device, use_cuda_graph, cache,
              num_worlds=None, progress=None, checkpoints=False, checkpoint_context=None, warmup=True, worlds_mode='batched')
```

Source: [compiler.py](compiler.py), [engine.py](engine.py). Fields, defaults and units of the config are in [contracts](../../base/contracts/README.md).

| Argument | Meaning |
|---|---|
| `device`, `use_cuda_graph`, `cache` | Required. `cache` must be outside the repository |
| `num_worlds` | `None` returns a single `Execution`; a positive integer, also 1, returns a `WorldExecution` |
| `worlds_mode` | `'process'` returns `ProcessWorlds` ([process_worlds.py](process_worlds.py)); `device` may then list one device per world |
| `progress` | Callback `progress(stage, **details)` |
| `checkpoints` | `False` installs no checkpoint support |
| `checkpoint_context` | Fixed-state owner given by evaluation; refused if checkpoints are off |

A scene with `initial_checkpoint` always runs without a CUDA graph and with `checkpoints='boundaries'`.

## Assembly and side effects

- Building runs under `physics.core.execution.execution.device_lock` on the target device. `engine.warp_initialized(cache)` takes the lock, sets the kernel cache and calls `wp.init()`. The lock is held until building ends.
- **Kernel cache:** the default is `<cache>/warp/<warp-lang version>`. With `ARS_SHARED_KERNEL_CACHE=1` it is `<ARS_KERNEL_CACHE_ROOT or <artifact root>/kernel-cache>/warp-<warp>_newton-<newton>`, and one line on stderr names the folder. If `ARS_KERNEL_CACHE_SEED` is set, missing modules are first copied from there. Values other than empty, `0` or `1` raise ValueError. The cache location is not part of config, checkpoint or source identity.
- **Forward only:** `engine.compile_forward_only()` runs before `wp.init()` and turns `wp.config.enable_backward` off for the whole process. Kernels load faster and forward results are the same bit for bit. Code that needs Warp gradients in this process writes `enable_backward=True` on its own kernels.
- **Kernel helper:** `kernel_helper.assisted(...)` wraps the build of a single CUDA world. At the first module that is not in the cache it starts a helper process, which builds the scene once more without running its kernels, so it knows all modules after a few seconds. A group of processes then compiles them, largest first, into the same cache. Files in `ars-kernels-*/` of the system temporary directory mark which side compiles a module; they are removed at the end. If the path of that directory is too long for the CUDA compiler, no helper starts and one line says so. The start waits while the compile processes make progress. When no module is finished and less than 1 s of processor time is used in 20 s, it stops the helper and compiles by itself (after 240 s where processor time cannot be read).
  - The number of processes is the smallest of the free cores minus one, what the free memory allows (including a cgroup limit) and 8. With less than 5.5 GiB of RAM or 6 GiB of GPU memory free, no helper starts.
  - The helper ends with the build or with the starting process. An error in it only costs the speed-up.
  - Several worlds, rebuilds after a cut, builds with a `checkpoint_context` and CPU builds do not use it. On Windows it is off unless `ARS_KERNEL_HELPER=<n>` is set.
- **Build order:** ground, statics, bodies, `world.robots.build.add_robot`, `model_robots` (`adapters.newton.add_instances`), `objects` (the same with `passive=True`), rods and particles, Host rods. The order fixes the shape, body and joint indices and is part of the model identity.
- `config.objects` use `RobotManager.prepare(..., passive=True)` and get no control binding.
- `builder.gravity` is set again after builders are merged. VBD and OneWay scenes are colored. After finalize the target, coordinate, DOF, actuator, site and world indices are bound.
- `particle_spans` lists cloth, then soft bodies, then inactive rod particles if there is a Host. Native rods are ranges of bodies.
- Physics effects are built by `world.physics.core.registry.build_effects` and passed to Execution as `effects=` (table in [contracts/physics](../../base/contracts/physics/README.md#physics-effects)). Checkpoint parts come from `world.scene.checkpoints.CheckpointProviders`.
- If Execution cannot start, an already built Host is closed.

Progress stages: `engine_initialization`, `model_assembly`, `asset_preparation`, `model_finalization`, `physics_initialization`, `execution_initialization`. Entries per entity have completed, total and entity. Exceptions reach the caller.

## Refusals and modes

- `num_worlds` must be a positive integer. Batched worlds with cloth, soft bodies or rods raise ValueError.
- Several CPU worlds are stepped by `mujoco.batch` ([cpu_worlds.py](../physics/backends/mujoco/cpu_worlds.py)); each world equals a single-world run bit by bit. Particles, OneWay, FBA, sleeping, observables and a kinematic root raise `CpuWorldsUnsupported`. `set_world_params` needs CUDA.
- Combinations of entities, solver, Host and OneWay follow the rules in contracts. Missing engine packages raise ImportError.
- With `checkpoints=True`, `base.contracts.checkpoint.validate_profile` checks device, graph, worlds and components first and raises ValueError on any issue. CPU needs `use_cuda_graph=False`. After building, the actual state decides what can be restored. Whole-world checkpoints of a WorldExecution need XPBD with identical rigid worlds and explicit joints.
- If a normal CUDA graph cannot be captured, the scene runs without it and reports this. A failed capture for the exchange graph or checkpoints is an error.

## FBA backend

- With `config.fba`, `use_cuda_graph=True` and `num_worlds` are refused. `soft_contact_max` is `config.fba.contact_capacity`.
- Names in `shape_particle_radius` (ground, static, body, imported robot) stand for all shapes of that entity; flexible groups stand for particle ranges (`world.physics.backends.fba.integration.assembly.resolve_options`).
- The topology has the mark `backend=ars-fba` and the same record format as other backends.

The returned object belongs to the thread that made it and to the same device lock. For step, reset, read, close and failures see [base.sim](../../base/sim/INTERFACES.md); for Host and OneWay timing see [physics](../physics/INTERFACES.md). Published states are for observation; full restore uses checkpoints.

## Axis constraints and release

`compile_scene` resolves the joints and bodies in `constraints`, adds coaxial connect pairs and builds the `SceneRules` effect (world.physics.effects.common.scene_rules.rules). It needs one world with rigid MuJoCo. With `behavior`, `physics.effects.common.scene_rules.behavior.build_behavior` first adds named equalities and drives. The format is in [contracts](../../base/contracts/scene/README.md#modules).

## Cutting

- Scenes with `cuttables` return a `CuttingExecution`, scenes with cuttable cables (`cut_force_n`) a `CableCuttingExecution` ([cable_cutting.py](cable_cutting.py)). Both have one world.
- Checkpoints store the cutting history. `restore_checkpoint` with another topology rebuilds the pieces and a new execution first, and replaces the current one only after a successful restore.
- A cut rebuilds the Newton model and solver arrays. Plastic rest positions, actuator states and the states of uncut bodies are kept. On CUDA, a new problem size may need a short kernel compilation.
