# Elephant Robotics myCobot 280

A small 6-axis arm with the vendor's adaptive gripper. The pack covers the M5 and the Pi version. The G-shaped base plate is not included.

## Interface

- `arm`: 6 joint position targets (rad). Limits: J1 ±168°, J2 ±140°, J3 and J4 ±150°, J5 −155° to 160°, J6 ±180°.
- `gripper`: angle of the crank `gripper_controller` (rad); −0.78 is closed, 0.15 is open. The opening is 1.2 to 43.4 mm.
- TCP: in `gripper_base`, between the last 15 mm of the fingers, 7.5 mm behind the tips. Tool +Z is the approach direction, +X the opening axis.

Datasets of this arm often store degrees and a gripper value from 0 to 100. Convert them to radians first.

## Model

- Kinematics of the vendor M5 URDF. The Pi URDF places J2 8 mm higher and disagrees with the vendor DH table.
- Mass 0.85 kg for the arm and 0.11 kg for the gripper; the split over the links is inferred.
- The vendor publishes no servo torques. The limits are 1.5 times the largest static torque at the 0.25 kg rated load; the gripper gives twice the 1.47 N specification (inferred).

## Limits

Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/arms/elephant-mycobot-280/manifest.json --source-root content/robots/arms/elephant-mycobot-280 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[mycobot_ros](https://github.com/elephantrobotics/mycobot_ros/tree/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_description/urdf), BSD-3-Clause. Files: [SOURCE.md](SOURCE.md). Vendor data: [parameters](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/1-ProductInformation/2.ProductParameter/2-ProductParameters.html), [DH table](https://docs.elephantrobotics.com/docs/gitbook-en/2-serialproduct/2.1-280/Kinematics&Coordinate.html), [gripper](https://docs.elephantrobotics.com/docs/gitbook-en/2-serialproduct/2.7-accessories/2.7.3%20grip/2.7.3.1-ag.html).
