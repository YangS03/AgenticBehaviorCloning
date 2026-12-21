# Elephant Robotics myCobot 320 (2022)

A 6-axis arm with the vendor's adaptive gripper. The pack covers the M5 2022 and the Pi 2022, which share one URDF. The 2020 version looks different and is not modelled.

## Interface

- `arm`: 6 joint position targets (rad). The limits are the intersection of the vendor data (J1 to J5 ±165°, J6 ±175°) and the URDF (J2 ±2.35 rad, J3 and J4 ±2.53 rad).
- `gripper`: angle of the crank `gripper_controller` (rad); −0.7 is closed, 0.08 is open. The opening is 0.5 to 90.3 mm.
- TCP: in `gripper_base`, between the last 15 mm of the fingers, 7.5 mm behind the tips. Tool +Z is the approach direction, +X the opening axis.

## Model

- Mass 3.0 kg for the arm and 0.35 kg for the gripper; the split over the links is inferred.
- Torque limits are 1.5 times the largest static torque at the 1 kg rated load (inferred). The gripper gives twice its 9.81 N specification.
- The gripper is the newer adaptive gripper (0 to 90 mm), not the older grey one (20 to 100 mm).

## Limits

Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`, `sweep`.

## Use

`ars robots prepare content/robots/arms/elephant-mycobot-320/manifest.json --source-root content/robots/arms/elephant-mycobot-320 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[mycobot_ros](https://github.com/elephantrobotics/mycobot_ros/tree/c0d6fbe8f7d9b18b46a9fcb0b041e5bc2d66196b/mycobot_description/urdf/mycobot_320_m5_2022), BSD-3-Clause. Files: [SOURCE.md](SOURCE.md). Vendor data: [320 series](https://docs.elephantrobotics.com/docs/gitbook-en/2-serialproduct/2.2-320/), [versions](https://docs.elephantrobotics.com/docs/gitbook-en/2-serialproduct/2.2-320/New%20and%20old%20style%20description.html), [gripper](https://docs.elephantrobotics.com/docs/mycobot_320_m5_en/1-ProductIntroduction/1.4-AccessoriesTools/1.4.1-Gripper/1-AdaptiveGripper.html).
