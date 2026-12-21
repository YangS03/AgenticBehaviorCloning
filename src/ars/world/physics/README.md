# ars.world.physics

Physics backends: builds the Newton solver, couplings and effects from scene fields, and provides read-only measurements and checkpoint parts. Stepping, state buffers, clock and life cycle belong to `Execution` (`WorldExecution` for several worlds) in `core/execution/`.

- Config types and their checks are in [contracts/scene](../../base/contracts/scene/README.md). `world.scene.compiler` calls this package to build a scene.
- CLI, runtime and editor use physics only through Execution.
- `compile_scene` checks combinations before it builds a model (`registry.COMBINATIONS`). Unsupported combinations raise an error.
- Signatures, units and timing are in [INTERFACES](INTERFACES.md). Acceptance limits are in [physics acceptance](../../../../docs/testing/physics-acceptance.md).

## Usage

Choose the backend in the scene JSON and run it:

```sh
ars run tests/fixtures/cloth.json --steps 100 --device cpu
```

## Capabilities and how to select them

| Capability | Select with | Status and limits |
|---|---|---|
| XPBD rigid bodies | `solver: "xpbd"` (default) | Rigid bodies and simple mechanisms |
| MuJoCo rigid bodies | `solver: "mujoco"` | Main path for imported robots and MJCF objects. CPU uses MuJoCo C, CUDA uses MuJoCo-Warp. Options in [`solver_options`](INTERFACES.md#current-source-defaults) |
| Several CPU worlds | MuJoCo on CPU with more than one world | Parallel; not with `one_way` or `fba_coupling` |
| Suction, plastic springs, spools, damped cables | Declared in the MJCF | Spools and damped cables on CPU only |
| MuJoCo flex (cable ties, thin strips) | Flex in the MJCF | On CUDA call `mjwarp_flex_bending.install()` before the first step, see the [cable tie example](../../../../examples/playground/cable-tie/flex_gpu_settings.py) |
| Cables | `cables`, MuJoCo with `mujoco_integrator: "discrete"` | With rigid bodies, robots and statics only, see [cables](#cables) |
| VBD cloth, soft bodies, rods | `solver: "vbd"` with `cloths`, `softs`, `rods` | Static obstacles allowed; no robots; no checkpoints ([known gap](../../../../docs/known-gaps/vbd-checkpoints-newton19.md)) |
| Self contact of VBD cloth | `self_contact: {}` | Off by default |
| One-way coupling | MuJoCo with `one_way: {}` and cloth or soft bodies | Rigid bodies move VBD cloth; the cloth does not push back |
| Net force of cloth on bodies | `cloth_coupling: "net_force"` with `one_way` | One substep late; one world, no fixed node sets, no checkpoints |
| NeDO learned cloth solver (experimental) | `vbd_backend: "nedo"` | Linux only; needs newton-neural, torch and weights named by `ARS_NEDO_CHECKPOINT`. The weights are for research use only and are not part of ARS. Not deterministic, no checkpoints |
| libuipc cloth and adhesive films | MuJoCo with `cloth_uipc: {...}` | Cloth and films act on rigid bodies and back; creases, peeling, tearing, embroidery. Needs CUDA and `uipc`. Not with Newton cloth, rods, Host, OneWay or FBA |
| FBA cloth and soft bodies | `solver: "fba"` with `fba: {}`, or MuJoCo with `fba` and `fba_coupling` | One world, no CUDA graph; see [FBA](backends/fba/README.md) |
| SuperDex Host | `host: {...}` | One shell, tetrahedral body or rod in one world; needs the extra `[superdex]` |
| Liquids and grains | MuJoCo with `particles: [...]` | Water, milk, sand, rice, honey, dough and others; see [particles](core/particles/README.md) |
| Cutting | `cuttables` and `blades` | One MuJoCo world; checkpoints work across cuts |
| Peeling | `peeling` | One MuJoCo world: peel cut from a rigid ellipsoid, or skin glued to a fixed fruit |
| Writing and key displays | `writing` | One world; see [writing](effects/common/writing/README.md) |
| Heat, gas, porous bath | `thermal`, `gas`, `porous_bath` | One world; one temperature per object |
| Passive fasteners | `passive_forces` | One MuJoCo world |
| Wiping and stains | `contaminated_surfaces` | One world; see [stains](#surface-stains) |
| Surface materials | `surface_materials` | Look and friction together; see [materials](#surface-materials-and-polishing) |
| Buoyancy and drag | `solver_options.density`, `viscosity`, `wind`; `fluid` | MuJoCo; see [fluids](#fluids) |
| Axis constraints, release rules, object behavior | `constraints`, `rules`, `behavior` | One MuJoCo world; see [behavior](INTERFACES.md#object-behavior-sidecar) |
| Robot control stack | Automatic with imported robots | Action mapping, IK, interpolation, joint controller ([control/](control/__init__.py)) |
| Motor heat and protection | `motor_model` on a robot entry | Off by default; Wuji Hand 2 only. One world on CPU, several on CUDA; see [motors](#motor-heat-and-protection) |

## Folders

| Folder | Content |
|---|---|
| `core/` | Independent of engines: `execution/`, [`builders/`](core/builders/README.md), [`particles/`](core/particles/README.md), `render_export.py`, `registry.py` (combination rules, order of effects) and `assembly.py` (builds the solver) |
| `backends/<engine>/` | Engines: [`mujoco`](backends/mujoco/README.md), `vbd`, `nedo`, [`fba`](backends/fba/README.md), [`uipc`](backends/uipc/README.md), `superdex`, `pbf`, `mpm`. They import no effects |
| [`effects/`](effects/README.md) | Effects for one engine (`uipc`, `mujoco`, `fba`) or for all (`common`) |
| `coupling/` | Exchange between engines: `wrench_feed.py`, `liquid_shell.py`, `one_way/`, `filled/` |
| `control/` | Robot control stack |
| `probes/` | Read-only measurements: joint torque, contact force and slip, penetration, motion, frames, TCP Jacobian, cloth contact |
| `manipulation/` | Dragging in the editor |

Effects reach an engine through its extension points; see the README of [uipc](backends/uipc/README.md#interface), [mujoco](backends/mujoco/README.md#interface) and [fba](backends/fba/README.md#interface).

## Cables

Each entry of `cables` ([fields](../../base/contracts/scene/cables.py)) is a straight cable: start, direction, length, segments, radius, mass, young, and optional damping, friction and anchors (ball joints at the ends). It is a 1D MuJoCo flex with fixed segment length, elastic bending and capsule contacts. Grippers hold it by contact only. It runs on CPU and CUDA and supports checkpoints. It has no twist, works in one world and not together with cloth, soft bodies, rods or particles.

**Cuttable cables** have `cut_force_n` and `cutters` (one or two bodies, such as the blades of scissors). When every cutter body presses on the same place with at least this force, the cable splits into `<name>/<n>`. Snapshots list `pieces` and `cut_history`; Goals can use `piece_count` and `piece_length`. Example: [rope-shears](../../../../examples/articulated/special-objects/rope-shears/README.md).

## Read-only rigid contact forces

`probes.contact_forces.read_contact_forces(execution, state, *, max_contacts=256, substep=None)` returns contact points, normals, forces and torques of the last substep. Call it inside `execution.read_state()`. The worker command is `contact_forces`, the agent tool `ars_contact_forces`; policies cannot use it. `probes.contact_slip` gives the relative speed. See [INTERFACES](INTERFACES.md#read-only-rigid-contact-forces).

## Surface stains

Each entry of `contaminated_surfaces` has a name, a shape and `tools` (rigid bodies, FBA or VBD soft bodies, or `cloth_uipc` cloth), and optional regions, mask, color and `liquids`. Tools remove the stain where they slide with enough force. Liquids can leave a stain (`deposit`) or wash it away (`rinse`). Nyx and newton_warp draw stains. See [INTERFACES](INTERFACES.md#surface-stains).

## Surface materials and polishing

A row of `surface_materials` selects `shapes` and gives them a `class` such as rubber, metal, knurled_metal or ice ([table](../../base/contracts/scene/surface_materials.py)). The class sets both look and friction. `roughness` and `relief` change both; `friction` sets the friction coefficient. `regions` divides a shape into slices of different materials.

In MuJoCo, the shape with the higher priority decides the friction of a contact, and at equal priority the larger value. A shape with a declared material wins over one without.

**Polishing:** add `polish` (`roughness` [matte, shiny], optional `metallic`, `friction`) to an entry of `contaminated_surfaces` and rub with a tool of class `polisher`. The look changes per texel, friction with the average of the whole surface. The Goal `surface_polished` checks the result. Example: [panda-polish](../../../../examples/cleaning/panda-polish/README.md).

## Motor heat and protection

`"motor_model": {}` on a robot entry simulates the current and the temperature of its motors, and the protection of the real drive. Optional fields: `start_temperature_c` (default: the steady temperature without load) and `ambient_c` (default: from the record of the pack). Without the switch nothing is built, and physics and speed stay the same.

- **Method.** The current follows from the actuator torque, the heat is resistance times current squared, and it flows from the winding to the joint, the neighbouring joints, the body and the room. Above a first temperature the allowed current falls; above the fault temperature the joint stops with a fault code. It works again when it has cooled down and is enabled.
- **Interface.** `ControlStack` has `motor_spec`, `motor_state`, `motor_arrays` and `enable_motors`. Recordings, replay, checkpoints and reset include the motors.
- **Requirements.** The data comes from `controller.json` of the pack; missing rows are an error. Each actuator must drive one joint directly and have a torque limit. All motors of one robot must be of the same kind.
- **Accuracy.** Only the Wuji Hand 2 has the data (left and right, with and without glove, also on an arm). The model is fitted to three recordings of a real hand with light load and agrees with them to 0.4–0.8 °C (RMS). There is no recording with heavy load: at full torque the time until a motor overheats is uncertain by a factor of 2 to 3. The limits of the protection come from the maker and were not triggered on a real hand. The winding temperature is an estimate that the real hand does not report.

## Fluids

- **Medium:** `solver_options.density` (kg/m^3), `viscosity` (Pa*s) and `wind` (m/s) give drag on every rigid body. `fluid.ellipsoids` uses the more exact ellipsoid model for the listed entities.
- **Buoyancy:** `fluid.liquids` lists boxes of liquid at rest; the top of `region` is the surface. Buoyancy and drag act in each substep. The liquid itself does not move.

## Tests and known gaps

Tests are in `tests/unit/test_physics_*.py`, `tests/integration/test_physics_*.py` and one file per effect. NeDO tests are skipped without newton-neural or `ARS_NEDO_CHECKPOINT`.

Host checkpoints work for one tetrahedral body with one thread, not for shells and rods. More gaps are in the [deformable specification](../../../../docs/specs/deformable.md) and in the list of [known gaps](../../../../docs/known-gaps.md).
