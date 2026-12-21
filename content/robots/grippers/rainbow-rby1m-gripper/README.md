# Rainbow Robotics RB-Y1M gripper

The end effector of the [Rainbow Robotics RB-Y1M](../../mobile_manipulators/rainbow-rby1m/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/rainbow-rby1m-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `rainbow:rby1m-wrist`.

Mass: 0.067 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/rainbow-rby1m-gripper/manifest.json --source-root content/robots/grippers/rainbow-rby1m-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/rainbow_robotics_rby1), Apache-2.0.
