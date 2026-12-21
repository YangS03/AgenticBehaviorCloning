# Filled shells

![A beanbag shaped by the load on it](images/rgb.jpg)

## Usage

On CUDA, set `ARS_CACHE_ROOT`, then run

```sh
../venv-ars/bin/python examples/fluids-granular/beanbag/demo.py drag --clip drag.mp4
```

The modes are `seat`, `drag`, `fluff`, `back`, `sack` and `pouch`. Each starts from its own scene; `scene.json` belongs to `fluff`.

Declare one `particles` row with material `filled_shell` and `particle_options.coupling: "two_way"`, or use the agent tool `ars_scene_set_liquids`. The shell is generated closed, without an opening.

| `fill` field | Meaning |
|---|---|
| `position`, `size` | Base centre and outside dimensions in m |
| `shape`, `cells` | `round`, `chair` or `sack`; mesh cells per side |
| `shell` | `canvas`, `nylon`, `cotton`, `jute`, `film` or `latex` |
| `contents` | `beads`, `rice`, `beans`, `sand` or `flour` |
| `fill_fraction`, `mass` | Filled fraction from below; mass of the contents in kg, without fabric |
| `fabric` | Friction between fabric, grains and bodies |
| `firmness`, `bead_friction` | Optional overrides: cohesion in Pa and internal friction |
| `proxy_stiffness`, `load_relaxation` | Body tracking spring in N/m; fraction of the new grain load used per control step |

The shell is a libuipc cloth with IPC contact, and the contents are Newton implicit MPM. They push on each other, and the shell pushes back on rigid bodies.

To pinch a fold, press the open jaws into the fabric before you close them. The grip depends on slack, approach and mesh resolution.

## Measurements

`ars_state.beanbags` and `beanbag_shape` return, in metres:

- the centroid of the grains, `loft` (height), `dent` (depth of the middle below the shoulders) and `rim` (height difference between the two shoulders);
- `drape`, the height of the underside above the lowest shell vertex;
- the largest penetration of grains through the shell and the number of leaked grains.

`particle_load` is the contact force of the shell on a body, positive downwards.

## Limits

- One world and one filled shell. No liquids inside, no tearing, no knots, no single grains.
- Film and latex are thin shells without gas pressure.
- Half the particle spacing costs about eight times as many particles.
- Check penetration and leaks after a change of mass, spacing or control rate. A sudden pull on a heavy sack can make the solve unstable.
- Replays on CUDA can differ after a checkpoint restore.
