# Tianji Gento Skye V4.0, bare wrists

[Tianji Gento Skye V4.0](../tianji-gento-skye-v4/README.md) without its end effectors. Base, torso, head and both arms are the same. Use it to put other grippers or hands on the robot.

- Ports `left_flange` and `right_flange`, standard `tianji:gento-wrist`. The vendor part is the [Tianji Gento gripper](../../grippers/tianji-gento-gripper/README.md).
- Mass: 222.947 kg.

## Limits

Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.strafe.wheel_load`, `drive.turn.wheel_load`, `drive.turn.yaw`.

## Use

Compose it with end effectors by `ars robots compose-tree`; how: [robot library](../../README.md). To compile it as it is:

`ars robots prepare content/robots/mobile_manipulators/tianji-gento-skye-v4-nohand/manifest.json --source-root content/robots/mobile_manipulators/tianji-gento-skye-v4-nohand --cache-root <cache>`

## Source and licence

[tianjizn/robot-assets](https://github.com/tianjizn/robot-assets/releases/download/Skye_V4_URDF/Gento_Skye_V4.0_M6S_696_D405GA_Gripper.tar.gz), CC-BY-4.0, copyright tianjizn.
