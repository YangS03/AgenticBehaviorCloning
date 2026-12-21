# AIRBOT MMK2, bare wrists

[AIRBOT MMK2](../airbot-mmk2/README.md) without its end effectors. Base, torso, head and both arms are the same. Use it to put other grippers or hands on the robot.

- Ports `left_flange` and `right_flange`, standard `airbot:play-wrist`. The vendor part is the [AIRBOT G2 gripper](../../grippers/airbot-g2-gripper/README.md).
- Mass: 73.833 kg.

## Limits

Verified physics timestep: 1.25 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.turn.odometry.vy`, `drive.turn.vy`.

## Use

Compose it with end effectors by `ars robots compose-tree`; how: [robot library](../../README.md). To compile it as it is:

`ars robots prepare content/robots/mobile_manipulators/airbot-mmk2-nohand/manifest.json --source-root content/robots/mobile_manipulators/airbot-mmk2-nohand --cache-root <cache>`

## Source and licence

[TJU-RCAC/DISCOVERSE](https://github.com/TJU-RCAC/DISCOVERSE/tree/d67f47c084aba0e0cf422a8725235f8b9238655a/models/mjcf/mobile_chassis/mmk2), MIT.
