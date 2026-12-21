# Astribot S1 gripper

The end effector of the [Astribot S1](../../mobile_manipulators/astribot-s1/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/astribot-s1-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `astribot:s1-wrist`.

Mass: 0.655 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/astribot-s1-gripper/manifest.json --source-root content/robots/grippers/astribot-s1-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[Astribot-Dev/astribot_descriptions](https://github.com/Astribot-Dev/astribot_descriptions/tree/43ae343941ded1dfca12b4fa60ec1bbc43904a3c/astribot_s1), Apache-2.0.
