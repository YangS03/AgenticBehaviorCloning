# ars.world.scene

`compile_scene` turns a checked SceneConfig into a running object: Newton model, resource bindings, materials, solver, physics effects and one Execution or WorldExecution. The package finds no tasks, runs no policy and holds no second simulation loop.

## Scope

- Input comes from project, runtime, CLI and evaluation. The result is stepped by [world.physics](../physics/README.md).
- Scene fields choose the physics backend, see [physics capabilities](../physics/README.md#capabilities-and-how-to-select-them).
- Not supported: batched worlds with cloth, soft bodies, rods or FBA (VBD and native FBA can use process worlds, see below), CUDA graphs with FBA, and free combinations of all domains.

## Usage

```sh
ars run tests/fixtures/drop.json --device cpu --steps 100 --output-root <output folder> --cache-root <cache folder>
```

Both folders must be outside the repository.

## Modules

| Module | Role |
|---|---|
| [compiler.py](compiler.py) | `compile_scene`: build order, worlds, solver, collision and Execution. Bodies are built in `world.physics.core.builders` and `world.robots.adapters.newton`, FBA in `world.physics.backends.fba.integration.assembly` |
| [engine.py](engine.py) | Starts Warp: kernel cache and device lock. `ARS_SHARED_KERNEL_CACHE=1` turns on a shared cache; `ARS_KERNEL_CACHE_SEED` names a read-only cache to copy from. Kernels are compiled without gradient code |
| [kernel_helper.py](kernel_helper.py) | First start of a single CUDA world: a helper process lists the kernel modules of the scene and compiles them on several cores into the same cache. `ARS_KERNEL_HELPER=0` turns it off, a number is the most compile processes |
| [checkpoints.py](checkpoints.py) | `CheckpointProviders`: gives the checkpoint parts of physics and robots to `base.sim.checkpoint.composer.SceneCheckpoints` |
| [process_worlds.py](process_worlds.py) | `compile_scene(..., num_worlds=K, worlds_mode='process')`: K single worlds, one process each. Each can be reset and stepped on its own. Works with the dict API of FleetEnv, without batched control or checkpoints. Only for solvers that declare `process_worlds` (VBD and native FBA). The calling script needs `if __name__ == '__main__'` |
| [cutting.py](cutting.py) | Cutting in one world (`cuttables`, `blades`): splits bodies at control step boundaries and rebuilds the model, keeping joint and body states |
| [cable_cutting.py](cable_cutting.py) | Cuttable cables: rebuilds the model with the cut segments |
| [adaptive_launch.py](adaptive_launch.py) | Smaller thread blocks for small matrix kernels on CUDA |
| [mounts.py](mounts.py) | `compare_mounts`: compares mounting poses by TCP reach and obstacles |
| [native_scene.py](native_scene.py) | `native_scene(scene) -> NativeScene`: plain MuJoCo copy of the scene for kinematics, reach, clearance and path planning in agent scripts. For geometry only, not for grasps or dynamics; see the [guide](../../agent_workflows_verified/refs/motion.md#native-mujoco-planning) |

## Behavior

- SceneConfig alone defines the start state. Builders exist only during compilation.
- Checkpoints are off by default. When they are on, the scene is checked before and after building.
- `warmup=False` skips the warm-up control step for rendering and checks. It works for one world without checkpoints and without a CUDA graph.
- Axis constraints and release rules work in one world with rigid MuJoCo only, see [INTERFACES](INTERFACES.md#axis-constraints-and-release).
- For debugging, set `ARS_ADAPTIVE_BLOCK_DIM=0` before the process starts to use Warp's default thread blocks.

Signatures, build order and refusals are in [INTERFACES](INTERFACES.md).
