# ars.world.physics.backends.fba

FBA is an optional solver for cloth and soft bodies that ships with ARS. It runs on the official Newton and Warp of the main environment ([versions](../../../../../../README.md#dependency-versions)).

- The numerical core comes from `PranaLabs/newton@13d5371a4fe98b705f5cddfb1ef5fac53b346e94` and was changed by ARS (Apache-2.0, see [LICENSE](LICENSE.md) and the SPDX headers).
- No Newton fork is installed. Importing this package loads neither Newton nor Warp.

## Usage

- Cloth, tetrahedra, static obstacles and free rigid bodies: `solver: "fba"` and `fba: {}`.
- With imported robots or rigid bodies: `solver: "mujoco"`, `fba: {}` and `fba_coupling: {"direction": "two_way"}`. With `"one_way"` the soft body does not push back.
- Run it with the normal CLI and `--eager`.

## Files

| File | Role |
|---|---|
| `integration/assembly` | Resolves entity names (`resolve_options`) and builds SolverFBA within the memory budget |
| `integration/coupling` | `FBACoupler`: exchange with MuJoCo, one substep late |
| `integration/effect` | `FBA`, the effect called by Execution; `ExtendedFBA` also calls material extensions |
| `integration/reactions` | Reads the final contact rows |
| `integration/extension` | `FbaExtension`, see below |
| `integration/boundaries`, `integration/checkpoint` | Node constraints; checkpoint part `fba` |
| `contact/` | Overlapping shapes of one body, face contact, compliant contact, self contact |
| `solver`, `rigid/`, `kernels/`, `linear/` | Numerical core |

## Limits

- Not supported: several batched worlds, a CUDA graph over the whole control step, native rods, v1 robots, strong coupling within a substep, differentiable simulation.
- FBA cannot be combined with `host`, `one_way` or VBD `self_contact`.
- Cloth is never attached to a gripper; grasps hold by contact and friction only.

## Interface

`FbaExtension` ([integration/extension.py](integration/extension.py)) adds a material law. `core/registry.py` lists the classes in `fba_extensions()`. The current one is `FillCompaction` for stuffing (SoftGrid `plasticity`), in [effects/fba/plasticity.py](../../effects/fba/plasticity.py).

| Point | Called |
|---|---|
| `before_control(soft)` | At the start of each control step; `soft` is SolverFBA |
| `after_control(soft, state, dt)` | At the end of each control step |
| `reset()` | At reset |
| `diagnostics() -> dict` | For diagnostics, under the name of the extension |
| `history() -> {field: wp.array}` | For checkpoints, stored as `fba.history.<name>.<field>` |
| `validate_history({field: ndarray})` | Before a restore |

Timing, materials and checkpoints are in [INTERFACES](INTERFACES.md).
