# Galbot One (G1 Golf), bare wrists

[Galbot One (G1 Golf)](../galbot-one-golf/README.md) without its end effectors. Base, torso, head and both arms are the same. Use it to put other grippers or hands on the robot.

- Ports `left_flange` and `right_flange`, standard `galbot:g1-wrist`. The vendor part is the [Galbot One gripper](../../grippers/galbot-one-gripper/README.md).
- Mass: 95.106 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

Compose it with end effectors by `ars robots compose-tree`; how: [robot library](../../README.md). To compile it as it is:

`ars robots prepare content/robots/mobile_manipulators/galbot-one-golf-nohand/manifest.json --source-root content/robots/mobile_manipulators/galbot-one-golf-nohand --cache-root <cache>`

## Source and licence

[GalaxyGeneralRobotics/galbot_one_golf_description](https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description/tree/2d496b053f0d4e9e2688f59fac66022f447226be), Apache-2.0.
