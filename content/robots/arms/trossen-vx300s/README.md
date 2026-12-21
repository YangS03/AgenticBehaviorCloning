# Trossen ViperX 300 S

The 6-axis ViperX 300 S arm with its parallel gripper. Two instances reproduce the arms of ALOHA and Mobile ALOHA. For ALOHA 2 use [aloha](../../assemblies/aloha/README.md).

## Interface

- `arm`: `waist`, `shoulder`, `elbow`, `forearm_roll`, `wrist_angle`, `wrist_rotate` (rad).
- `gripper`: mean finger travel (m); 0.021 is closed, 0.057 is open, 15 to 87 mm between the pads. The replay mapping ([replay_bindings.json](replay_bindings.json)) maps a normalised opening of 0 and 1 to these ends and clips values outside; the replay result reports them as `clipped_commands`.
- TCP `default` and `pinch`: 0.1 m along +X of `gripper_link`.
- For ALOHA, place `left` at (−0.469, 0.5, 0) m facing +X and `right` at (0.469, 0.5, 0) m facing −X. This is the ACT simulation layout ([left](https://github.com/tonyzhaozh/act/blob/main/assets/vx300s_left.xml), [right](https://github.com/tonyzhaozh/act/blob/main/assets/vx300s_right.xml)), not a calibration.

## Model

- The servos are proportional only and have no gravity compensation, as on the real arm. The arm sags by a few milliradians to about 25 mrad at the elbow.
- Shoulder, elbow and wrist stiffness (114, 123 and 57 N·m/rad) are fitted to still frames of ALOHA data; the other joints are computed from the servo settings. Torque limits are the stall torques.
- Grip force 27.5 N per finger, from the ALOHA current limit; closing speed about 0.12 m/s.
- Total mass 3.74 kg from the URDF. The vendor publishes no mass.

## Limits

- The white ALOHA fingertips, the wrist cameras and the mobile base are not modelled.
- The pad friction of 1 is not measured.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`, `grasp`, `hold`.

## Use

`ars robots prepare content/robots/arms/trossen-vx300s/manifest.json --source-root content/robots/arms/trossen-vx300s --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/6da8b971844845de6ab27315aacc3a3fea4ddb8e/trossen_vx300s) and [Interbotix](https://github.com/Interbotix/interbotix_ros_manipulators/blob/main/interbotix_ros_xsarms/interbotix_xsarm_descriptions/urdf/vx300s.urdf.xacro), both BSD-3-Clause. [Vendor specification](https://docs.trossenrobotics.com/interbotix_xsarms_docs/specifications/vx300s.html).
