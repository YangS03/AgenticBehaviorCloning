# ALOHA 2

The two-arm ALOHA 2 station ([source model](../../../../third_party/mujoco_menagerie/aloha/README.md)). Its grippers differ from those of the first ALOHA and of Mobile ALOHA: for these use [trossen-vx300s](../../arms/trossen-vx300s/README.md).

## Interface

- `left`: 6 joint position targets (rad).
- `left_gripper`: gripper command in the units of the model, not normalised.
- `right`: 6 joint position targets (rad).
- `right_gripper`: gripper command in the units of the model, not normalised.
- TCP `left`: site `left/gripper`; TCP `right`: site `right/gripper`.
- Home keyframe: `neutral_pose`.

## Limits

- Sensors of the source model give no output.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `actuation.rest`, `actuation.return`, `hold`.

## Use

`ars robots prepare content/robots/assemblies/aloha/manifest.json --source-root third_party/mujoco_menagerie --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

A complete scene: [aloha.json](../../../../examples/mobile-robots/multi_robots/scenes/aloha.json).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/aloha) `aloha/aloha.xml`, used without a copy; the [manifest](manifest.json) and [semantics.json](semantics.json) add the interface. [Licence](../../../../third_party/mujoco_menagerie/aloha/LICENSE).
