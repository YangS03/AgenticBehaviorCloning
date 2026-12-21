# Trossen WidowX AI, two arms

Two 6-axis Trossen WidowX AI arms with parallel grippers. One arm: [trossen-wxai](../../arms/trossen-wxai/README.md).

## Interface

- `left`: 6 joint position targets (rad).
- `left_gripper`: gripper command in the units of the model, not normalised.
- `right`: 6 joint position targets (rad).
- `right_gripper`: gripper command in the units of the model, not normalised.
- TCP `left`: site `left/ee_gripper_link`; TCP `right`: site `right/ee_gripper_link`.
- Home keyframe: `left/`.

## Model

At `home` both arms are in the rest pose of the single arm.

## Limits

- Sensors of the source model give no output.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `sweep`.

## Use

`ars robots prepare content/robots/assemblies/trossen-wxai-biarm/manifest.json --source-root third_party/mujoco_menagerie --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

A complete scene: [trossen-wxai-biarm.json](../../../../examples/mobile-robots/multi_robots/scenes/trossen-wxai-biarm.json).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/trossen_wxai) `trossen_wxai/wxai_follower_biarm.xml`, used without a copy; the [manifest](manifest.json) and [semantics.json](semantics.json) add the interface and the changes above. [Licence](../../../../third_party/mujoco_menagerie/trossen_wxai/LICENSE).
