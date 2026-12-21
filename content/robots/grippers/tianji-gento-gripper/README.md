# Tianji Gento gripper

The end effector of the [Tianji Gento Skye V4.0](../../mobile_manipulators/tianji-gento-skye-v4/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/tianji-gento-skye-v4-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `tianji:gento-wrist`.

Mass: 0.877 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`.

## Use

`ars robots prepare content/robots/grippers/tianji-gento-gripper/manifest.json --source-root content/robots/grippers/tianji-gento-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[tianjizn/robot-assets](https://github.com/tianjizn/robot-assets/releases/download/Skye_V4_URDF/Gento_Skye_V4.0_M6S_696_D405GA_Gripper.tar.gz), CC-BY-4.0, copyright tianjizn.
