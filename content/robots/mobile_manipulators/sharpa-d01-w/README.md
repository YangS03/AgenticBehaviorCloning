# Sharpa North D01-W

A wheeled robot with two 7-axis arms, a 5-axis lower body, two 22-joint Wave W01 hands and a 3-axis neck on a base with four steered wheels.

- Without end effectors: [sharpa-d01-w-nohand](../sharpa-d01-w-nohand/README.md)
- End effector only: [sharpa-d01-hand-left](../../hands/sharpa-d01-hand-left/README.md), [sharpa-d01-hand-right](../../hands/sharpa-d01-hand-right/README.md)

The base moves in every direction by wheel forces (`physics/swerve`). The vendor files have placeholder colours; the pack sets materials after product photos. Channels and TCP frames: [semantics.json](semantics.json).

## Limits

- Verified physics timestep: 1.25 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.strafe.wheel_load`, `drive.turn.wheel_load`.

## Use

`ars robots prepare content/robots/mobile_manipulators/sharpa-d01-w/manifest.json --source-root content/robots/mobile_manipulators/sharpa-d01-w --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[sharpa_north_description](https://github.com/SharpaRobotics/sharpa_north_description), Apache-2.0.
