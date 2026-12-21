# Galbot One gripper

The end effector of the [Galbot One (G1 Golf)](../../mobile_manipulators/galbot-one-golf/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/galbot-one-golf-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `galbot:g1-wrist`.

Mass: 0.155 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/galbot-one-gripper/manifest.json --source-root content/robots/grippers/galbot-one-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[GalaxyGeneralRobotics/galbot_one_golf_description](https://github.com/GalaxyGeneralRobotics/galbot_one_golf_description/tree/2d496b053f0d4e9e2688f59fac66022f447226be), Apache-2.0.
