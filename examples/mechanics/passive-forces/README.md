# Passive selector

![A dial knob with a scale](images/rgb.jpg)

A dial with detents: turn it less than half a click and it returns, turn it further and it moves to the next position.

Open `scene.json` with the scene loader; the motor stands for a hand. Check the dial with a `relative_pose` goal on `knob/dial` in the frame `knob/housing`.

Write `passive_forces` in the scene, or pass it to `ars_scene_set_rules`. An empty object removes all elements.

| List | Fields | Force |
| --- | --- | --- |
| `magnets` | `body_a`, `body_b`, `force_at_clamp` (N), `clamp_distance` (m), `exponent` (default 4) | Attraction F_c [r_c / max(r, r_c)]^n along the line between the centres of mass |
| `linear_springs` | `body_a`, `body_b`, `stiffness` (N/m), `rest_length` (m) | Attraction k(r − L) |
| `torsional_springs` | `joint`, `stiffness` (N·m/rad), `rest_angle` (rad, default 0) | Torque −k(q − q₀) |
| `detents` | `joint`, `pitch`, `peak`, `offset` (default 0) | −peak sin(2π(q − offset)/pitch); rad and N·m for a hinge, m and N for a slide |

Each element acts on both bodies with equal and opposite force. Magnets have no orientation and no hysteresis; the exponent 4 is the law of two dipoles on one axis ([MIT, §3.4.1](https://www.nasa.gov/wp-content/uploads/2016/01/miller_2011_phi_electromagnetic_deployment_tagged.pdf)). The values of this dial are chosen for the example.
