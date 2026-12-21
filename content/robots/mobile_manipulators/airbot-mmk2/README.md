# AIRBOT MMK2

A wheeled robot with two 6-axis AIRBOT Play arms, a 0.91 m lift, two G2 grippers and a 2-axis head on a differential-drive base. Mass 74.1 kg.

- Without end effectors: [airbot-mmk2-nohand](../airbot-mmk2-nohand/README.md)
- End effector only: [airbot-g2-gripper](../../grippers/airbot-g2-gripper/README.md)

The base drives by wheel forces (`physics/diff`) and cannot move sideways. Force limits: arm J1 to J3 24 N·m, J4 to J6 8 N·m, lift 300 N, gripper 40 N. Channels and TCP frames: [semantics.json](semantics.json).

## Limits

- The masses of the base with its column (56 kg), the lift carriage (8 kg) and the arm mounts (0.75 kg each) are missing in the source model. They are estimated from the vendor limit of 77 kg and the mesh sizes, as uniform boxes.
- Verified physics timestep: 1.25 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.turn.odometry.vy`, `drive.turn.vy`.

## Use

`ars robots prepare content/robots/mobile_manipulators/airbot-mmk2/manifest.json --source-root content/robots/mobile_manipulators/airbot-mmk2 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[DISCOVERSE](https://github.com/TJU-RCAC/DISCOVERSE/tree/d67f47c084aba0e0cf422a8725235f8b9238655a/models/mjcf/mobile_chassis/mmk2), MIT.
