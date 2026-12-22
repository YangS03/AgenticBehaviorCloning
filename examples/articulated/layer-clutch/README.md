# Fixed-core layer clutch

![A 3x3 cube with its top layer partly turned](images/rgb.jpg)

Twenty-six free box cubies form a 3×3 cube. Two pads turn one face by contact, and the layer clicks into the next quarter turn.

```sh
../venv-ars/bin/python examples/articulated/layer-clutch/render_turns.py          # R then U, three cameras
../venv-ars/bin/python examples/articulated/layer-clutch/render_turns.py --free   # moving core
```

`scene.json` holds the core fixed. In `free-scene.json` the clutch's `core` names a free body, so the whole cube can also move. `push.py` moves the two pads.

## Declare a clutch

Add a `layer_clutches` entry to the `ars.object-behavior.v1` sidecar. It names 26 free, axis-aligned boxes in lexicographic (x, y, z) slot order, without the core. The slot pitch must be uniform.

| Field | Meaning |
|---|---|
| `capture_angle` (rad) | A layer this close to a quarter turn snaps in |
| `unlock_cone` (rad) | Half-angle of the torque cone that starts a turn; default: `capture_angle`. The most loaded layer inside its cone turns. For off-axis fingers on a free core, start with 0.5 for unlocking and 0.1 for capture |
| `play` (rad) | Backlash of the blocked layers, about 0.017–0.035 on speedcubes |
| `switch_window` (rad) | Corner cutting, about 0.1–0.2 and below π/4 |
| `detent_stiffness` (N·m/rad), `detent_damping` (N·m·s/rad) | Soft click instead of a snap, about 0.2–1 N·m/rad |

The last four rows are off when unset, and the clutch is then rigid. The example uses 0.0045 N·m dry friction and a 0.0455 N·m detent peak. These are engineering estimates; the friction and damping scale follow the [RoboGym cube model](https://github.com/openai/robogym/blob/master/robogym/assets/xmls/rubik/rubik_perpendicular.xml).

## Read the state

- `cube.solved` is 1 in the solved state. `cube.face` is the turning face in URFDLB order, or −1 at rest. `cube.angle` is its angle in radians about the outward normal.
- `cube.cubie_i` is the cubie in slot i. `cube.U1` to `cube.B9` are facelet colours, row by row as seen from outside.
