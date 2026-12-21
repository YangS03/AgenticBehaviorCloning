# Physics acceptance

These checks decide whether a change of the physics is good enough. They run a tabletop scene: a Franka arm at a desk with two stacked books, blocks, a cylinder, a can, a ring, a glass, a bowl, a cup with saucer, and a tray with two metal balls. Control runs at 100 Hz with 2 substeps.

```bash
ARS_TEST_DEVICE=cuda:0 python -m unittest tests.integration.test_physics_tabletop_acceptance -v
```

`ARS_TEST_DEVICE=cpu` tests MuJoCo C, `cuda:0` tests MuJoCo-Warp; a change must pass on both. `ARS_PHYSICS_ACCEPTANCE_OUT=<file>` writes the measured values as JSON.

| Scenario | What happens | What is measured |
|---|---|---|
| rest | Nothing moves. 1 s to settle, then 2 s | Drift, speed and penetration of every free object |
| sweep | The TCP passes 12–22 cm above the objects at 0.5 m/s | Contacts between robot and objects (must be 0), motion of the objects |
| press | The closed gripper presses about 300 N on the stacked books for 3 s | Penetration, sliding, and shaking of the hand |
| health | The whole run | No NaN, no fault, no overflow of contacts or constraints |

## Limits

[`acceptance.json`](../../tests/fixtures/physics_tabletop/acceptance.json) holds the limits; the test compares against that file. "Measured" is the worst value of all runs. CUDA runs differ slightly from each other, so their worst value is larger.

| Metric | Unit | Limit | Measured CPU | Measured CUDA | Why |
|---|---|---:|---:|---:|---|
| `rest.drift_mm` | mm | 0.1 | 0.0045 | 0.0045 | Objects at rest must not creep |
| `rest.rot_drift_deg` | deg | 0.1 | 0.0019 | 0 | Finds slow tipping |
| `rest.lin_speed_mm_s` | mm/s | 1 | 0.057 | 0.006 | Objects must come to rest |
| `rest.ang_speed_deg_s` | deg/s | 1 | 0.081 | 0.001 | Same for rotation |
| `rest.penetration_mm` | mm | 0.05 | 0.027 | 0.027 | Contacts at rest must be stiff |
| `rest.bounce_events` | count | 0 | 0 | 0 | No object may lose its support or jump |
| `sweep.object_drift_mm` | mm | 0.1 | 0.0058 | 0.0058 | A moving arm must not disturb objects it does not touch |
| `sweep.object_rot_drift_deg` | deg | 0.1 | 0.0025 | 0 | Same for rotation |
| `sweep.robot_object_contacts` | count | 0 | 0 | 0 | The path is free by design |
| `sweep.bounce_events` | count | 0 | 0 | 0 | As at rest |
| `press.finger_book_penetration_mm` | mm | 2.5 | 1.24 | 1.20 | Fingers must not sink into the book |
| `press.book_book_penetration_mm` | mm | 2.5 | 0.98 | 2.18 | Pressed books must not pass through each other |
| `press.book_table_penetration_mm` | mm | 1.3 | 0.53 | 0.72 | The contact values declared for the desk must be used |
| `press.second_book_on_book_mm` | mm | 2.1 | 0.91 | 1.47 | The stack stays a stack |
| `press.book_slide_mm` | mm | 20 | 5.9 | 12.3 | The stack stays in place |
| `press.hand_jitter_um` | µm | 250 | 3.3 | 178 | The hand must not shake in contact |
| `press.hand_creep_mm_s` | mm/s | 6 | 0.76 | 3.3 | The hand must not slide on the book |
| `press.press_force_n` | N | at least 50 | 277 | 291 | Proves that the robot really presses |

The default contact settings of ARS meet these limits: Newton solver, elliptic cone, `impratio` 10, `solref` of (2 x substep, 1) and `solimp` of (0.95, 0.99, 0.001). With the softer defaults of MuJoCo the pressed books sink about 8.7 mm into each other.

If you change a default value or the scene, measure again and update the file and this table together. Never widen a limit to make a change pass.

## Rolling friction of balls

MuJoCo gives a ball no rolling resistance by default, so on a tray made of convex pieces it creeps about 0.45 mm in 2 s. Declare the contact of the ball geom:

| Attribute | Value | Meaning |
|---|---|---|
| `condim` | 6 | Sliding, torsional and rolling friction |
| `friction` | `0.3 0.0001 0.001` | Metal on a painted tray; the last two are lengths in metres |
| `solimp` | `0.99 0.999 0.001` | Hard contact |
| `priority` | 1 | The values of the ball win over those of the tray |

The ball then moves 0.0045 mm. `condim` 6 alone does almost nothing: the effect depends on the ratio of rolling to sliding friction and on `solimp`.

## Drop and rest check of one object

```bash
ars assets drop-check MODEL_DIR --device cpu --seed 0 --drops 8
```

The command drops an object 8 times from 1 m with random orientations, then lets it rest in each stable pose it found. It prints a report (`ars.asset-drop-check.v1`) and returns 1 if a check fails.

| Check | Limit |
|---|---|
| Energy gained during a drop | 1 % of the potential energy at the start |
| Settling | Within 5 s: 10 steps in a row with support, below 1 mm/s and 1 deg/s |
| Jumps after settling | 0 |
| Drift, speed and jumps at rest | As in the table above |
| Penetration at rest | 0.05 mm; for a soft contact the width of its own `solimp` |
| NaN, overflow, faults | 0 |

An object fixed to the world is reported as `not a free object`. `--no-timing` skips the speed measurement.

## Other materials

- **Liquids.** [`test_particles_pbf.py`](../../tests/integration/test_particles_pbf.py) checks that a tank and a [pouring scene](../../examples/fluids-granular/liquid-pour/README.md) keep their volume and that no particle leaves the container. Thin walls need enough solver substeps: the example uses 10 for a 5 mm wall, and 2 substeps let particles through.
- **Cloth.** Limits for resting, sliding and dragging cloth are in [`physics_cloth/acceptance.json`](../../tests/fixtures/physics_cloth/acceptance.json).

A new physics test should follow the same form: a scene, a metric with its unit, a limit with a reason, and a control case that must fail.
