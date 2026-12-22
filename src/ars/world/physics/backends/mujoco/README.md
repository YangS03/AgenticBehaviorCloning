# ars.world.physics.backends.mujoco

MuJoCo engine: adapts Newton's SolverMuJoCo, runs several CPU worlds, adds sleeping and collision masks, moves static objects, and provides health readings and the checkpoint `mujoco`. Effects that only run with MuJoCo (suction, plasticity, cables, spools, fluid, surface contact, cut meshes) are in [effects/mujoco/](../../effects/mujoco/__init__.py) and join through the extension points below. This package imports no effect.

## Usage

Use `solver: "mujoco"` in the scene. `core/assembly.py` builds the solver and passes the effects.

| File | Role |
|---|---|
| `fingertip_pads.py` | Selects collision faces from `contact_pads.regions[].geoms` of a hand pack. Contact starts at the drawn surface; `thickness_m` and `shore_a` or `modulus_pa` set the stiffness of the soft layer inside |
| `extension.py` | `SpecMutator`, `compose`, `CheckpointPin`, `checkpoint_owners` |
| `checkpoint.py` | `MuJoCoCheckpoint`: integration state, step count, extra MuJoCo-Warp state |
| `bvh.py`, `cpu_worlds.py`, `cuda_codec.py`, `sleep.py` | Bounding volumes, CPU worlds, MuJoCo-Warp state, sleeping |
| `newton_collision_masks.py`, `mjwarp_multiccd.py`, `mjwarp_flex_bending.py`, `mjwarp_sort_width.py`, `mjwarp_ccd_scratch.py` | Patches of upstream code, checked by fingerprint |
| `static_positions.py`, `health.py` | Moves declared static objects; health data and contacts of the last substep |

## Interface

**SpecMutator** ([extension.py](extension.py)): `SpecMutator(name, applies(model, config), mutate(base, model, config))` is for effects that change how the MuJoCo model is built, updated or reset. A mutator returns a subclass of the current solver class. `compose(base, mutators, model, config)` stacks them in a fixed order: adhesion, plasticity, spools, cables, fluid, then CPU worlds, then cut meshes.

**Checkpoint owner:** a class whose state fits into the MuJoCo checkpoint declares `ars_checkpoint_pin = CheckpointPin(name, sha256, over, rank)`. The hash names the reviewed source file; `over` lists the classes it may be stacked on. The checkpoint refuses classes without a valid pin, for example fluid, spools and CPU worlds. Existing pins are in `effects/mujoco/pins.py`: `cut_meshes`, `cables`, `adhesion`, `plasticity`.

**Sleeping:** a class that cannot use the compact sleeping solver sets `ars_compact_sleep = False` (cables). Driven bodies never sleep.
