# Galaxea R1 Pro, bare wrists

[Galaxea R1 Pro](../galaxea-r1-pro-whole/README.md) without its end effectors. Base, torso, head and both arms are the same. Use it to put other grippers or hands on the robot.

- Ports `left_flange` and `right_flange`, standard `galaxea:r1-pro-wrist`. The vendor part is the [Galaxea G1Z gripper](../../grippers/galaxea-g1z-gripper/README.md).
- Mass: 92.129 kg.

## Limits

Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.turn.wheel_load`.

## Use

Compose it with end effectors by `ars robots compose-tree`; how: [robot library](../../README.md). To compile it as it is:

`ars robots prepare content/robots/mobile_manipulators/galaxea-r1-pro-whole-nohand/manifest.json --source-root content/robots/mobile_manipulators/galaxea-r1-pro-whole-nohand --cache-root <cache>`

## Source and licence

[userguide-galaxea/robot_descriptions](https://github.com/userguide-galaxea/robot_descriptions/tree/a19269bcff8c7924dbdf205184f2934f835d60b8/r1pro_description/r1pro_g1z_2026_description), `package.xml` says BSD; the repository has no licence file.
