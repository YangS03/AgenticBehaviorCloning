# AIRBOT G2 gripper

The end effector of the [AIRBOT MMK2](../../mobile_manipulators/airbot-mmk2/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/airbot-mmk2-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `airbot:play-wrist`.

Mass: 0.125 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/airbot-g2-gripper/manifest.json --source-root content/robots/grippers/airbot-g2-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[TJU-RCAC/DISCOVERSE](https://github.com/TJU-RCAC/DISCOVERSE/tree/d67f47c084aba0e0cf422a8725235f8b9238655a/models/mjcf/mobile_chassis/mmk2), MIT.
