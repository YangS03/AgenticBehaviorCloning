# Metered flow

<img src="bottle/images/rgb.jpg" width="49%" alt="A gripper squeezes a bottle over a sponge"> <img src="tap/images/rgb.jpg" width="49%" alt="A tap fills a cup">

A valve or a squeezed bottle controls how much liquid comes out of a nozzle. Run on CUDA from the repository root.

```sh
../venv-ars/bin/python examples/fluids-granular/emitters/run.py tap <cache>     # or: bottle
```

The script moves the valve or the gripper and prints the volumes.

## Nozzle

Add an `emitter` to the `fill` of a `particles[]` row.

```json
{"name":"jet","material":"shampoo","fill":{"volume_ml":12,"emitter":{"body":"rig/bottle","pos":[0,0,-0.005],"radius_m":0.0026,"flow_ml_s":32,"joints":["rig/squeeze_l","rig/squeeze_r"],"closed":0.0005,"full":0.0016,"target_body":"rig/plate","target":[[-0.035,-0.025,-0.004],[0.035,0.025,0.013]]}}}
```

- `pos` (m) and `quaternion` (xyzw) are in the frame of `body`, or in the world frame without one. The nozzle flows along its local −Z axis. Place it outside collision shapes.
- Without `joints` the flow is constant. With one valve or a pair of spring plates, the mean travel between `closed` and `full` (m or rad) sets the flow from zero to `flow_ml_s`.
- `particle_options.coupling: "two_way"` returns the contact impulse to the bodies.
- `ars_state.liquids` gives `emitted_ml`, `remaining_ml`, `flow_ml_s` and `target_ml`. The target box is in the frame of `target_body`, and each particle counts once.
- Goal: `{"kind":"liquid_volume","subject":"jet","container":"@target","lower":0.01,"upper":12}`. Use `@emitted` for the released volume, or a container name for what it holds now.

## Cost and limits

- The full reservoir is allocated at the start and is not refilled. Volumes are rounded to whole particles.
- Fast particles can jump over a thin target.
- `water` uses PBF. `shampoo` (yield stress 16 Pa, viscosity 4 Pa·s) and `honey` (8 Pa·s, no yield stress) use implicit MPM. Liquids of different solvers do not mix.
- A sponge is not a container, so liquid on it counts as `spilled`.

## Transmission in Nyx

OVRTX refracts light in water and glass. Nyx estimates transmission in screen space, so objects outside the picture, occlusion edges and several glass layers can look wrong.

```sh
../venv-ars/bin/python examples/fluids-granular/emitters/transmission.py <cache> filled on 720 4 1
```

The arguments are the scene (`water`, `glass`, `filled` or `three`), transmission `on` or `off`, the height, the number of cameras (1 or 4) and the number of frames.
