# Sharpa North D01-W, bare wrists

[Sharpa North D01-W](../sharpa-d01-w/README.md) without its end effectors. Base, torso, head and both arms are the same. Use it to put other grippers or hands on the robot.

- Ports `left_flange` and `right_flange`, standard `sharpa:d01-w-wrist`. The vendor part is the [left](../../hands/sharpa-d01-hand-left/README.md) and [right](../../hands/sharpa-d01-hand-right/README.md) Sharpa D01 hand.
- Mass: 104.01 kg.

## Limits

Verified physics timestep: 1.25 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.strafe.wheel_load`, `drive.turn.wheel_load`.

## Use

Compose it with end effectors by `ars robots compose-tree`; how: [robot library](../../README.md). To compile it as it is:

`ars robots prepare content/robots/mobile_manipulators/sharpa-d01-w-nohand/manifest.json --source-root content/robots/mobile_manipulators/sharpa-d01-w-nohand --cache-root <cache>`

## Source and licence

[sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/d01/ha2.0/d01-w-w01), Apache-2.0, copyright Sharpa Group.
