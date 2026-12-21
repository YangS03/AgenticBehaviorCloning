# Galbot One (G1 Golf)

A wheeled robot of Galaxy General Robotics with two 7-axis arms, a 5-axis leg and waist, parallel grippers and a 2-axis head on an omnidirectional base.

- Without end effectors: [galbot-one-golf-nohand](../galbot-one-golf-nohand/README.md)
- End effector only: [galbot-one-gripper](../../grippers/galbot-one-gripper/README.md)

The base is a planar body driven by forces (`dynamic_planar/omni`); its wheels do not roll. Channels and TCP frames: [semantics.json](semantics.json).

## Limits

- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/mobile_manipulators/galbot-one-golf/manifest.json --source-root content/robots/mobile_manipulators/galbot-one-golf --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[galbot_one_golf_description](https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description/tree/2d496b053f0d4e9e2688f59fac66022f447226be), Apache-2.0. Files: [SOURCE.md](SOURCE.md).
