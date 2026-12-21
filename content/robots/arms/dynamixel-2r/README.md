# Dynamixel 2R

A planar arm with two Dynamixel servos, for control experiments.

## Interface

- `arm`: 2 joint position targets (rad).
- TCP `default`: the model site `end`.
- Home keyframe: `default`.

## Limits

- Sensors of the source model give no output.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `hold`.

## Use

`ars robots prepare content/robots/arms/dynamixel-2r/manifest.json --source-root third_party/mujoco_menagerie --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

A complete scene: [dynamixel-2r.json](../../../../examples/mobile-robots/multi_robots/scenes/dynamixel-2r.json).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/dynamixel_2r) `dynamixel_2r/dynamixel_2r.xml`, used without a copy; the [manifest](manifest.json) and [semantics.json](semantics.json) add the interface. [Licence](../../../../third_party/mujoco_menagerie/dynamixel_2r/LICENSE).
