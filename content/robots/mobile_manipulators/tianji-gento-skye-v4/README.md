# Tianji Gento Skye V4.0

A wheeled robot with two 7-axis Tianji M6S arms, a 3-axis waist (lift, pitch, yaw), parallel grippers (80 mm) and a 2-axis head on a base with four steered wheels. Mass 224.7 kg; the manual states about 220 kg.

- Without end effectors: [tianji-gento-skye-v4-nohand](../tianji-gento-skye-v4-nohand/README.md)
- End effector only: [tianji-gento-gripper](../../grippers/tianji-gento-gripper/README.md)

## Model

- The base moves in every direction by wheel forces (`physics/swerve`). The tyres collide as spheres of 70 mm radius.
- Torque limits: arms 108, 44 and 21 N·m, waist pitch 194 N·m, gripper 30 N per finger. Gravity compensation is on for the arms and the upper body.
- TCP sites `tcp_left` and `tcp_right`: +Z along the fingers, +Y along the closing axis.
- The head camera D405GA is only a frame, without output.

## Limits

- The base is rigid, without suspension. When it starts to turn on the spot or to move sideways at full speed, one wheel can lift off for a moment.
- In some arm poses the static load on `waist_Joint2` is higher than its rated 194 N·m.
- Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.strafe.wheel_load`, `drive.turn.wheel_load`, `drive.turn.yaw`.

## Use

`ars robots prepare content/robots/mobile_manipulators/tianji-gento-skye-v4/manifest.json --source-root content/robots/mobile_manipulators/tianji-gento-skye-v4 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[robot-assets](https://github.com/tianjizn/robot-assets/releases/download/Skye_V4_URDF/Gento_Skye_V4.0_M6S_696_D405GA_Gripper.tar.gz) of tianjizn, CC-BY-4.0. Files: [SOURCE.md](SOURCE.md).
