# Slip at contacts

![Two blocks on an incline, one sliding and one at rest](images/rgb.jpg)

Two boxes stand on a 20° slope. The left one has friction 0.6 and stays. The right one has friction 0.15 and slides, and its measured slip speed follows g(sin α − μ cos α)·t.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-slip-sensing/run.py --out <directory outside the checkout> [--device cuda:0] [--render cuda:0]
```

## Contact fields

`read_contact_forces` (agent tool `ars_contact_forces`) gives these fields for every contact. They describe the second body relative to the first, in the world frame.

| Field | Meaning |
|---|---|
| `slip_velocity_world_mps`, `slip_speed_mps` | Tangential velocity and its size |
| `normal_velocity_mps` | Velocity along the normal; positive means separating |
| `angular_velocity_world_radps` | Relative angular velocity |

The values equal those of the MuJoCo contact sensors, but the model needs no sensor. They are taken before the last substep, like the contact forces.

## Limits

- Contacts of flex bodies raise `UnsupportedSlip`.
- After about 0.6 s, at 1.2 m/s, the sliding box starts to rock. The slip speed then swings by about 0.15 m/s around the mean. This comes from the solver, so the example stops at 0.6 s.
