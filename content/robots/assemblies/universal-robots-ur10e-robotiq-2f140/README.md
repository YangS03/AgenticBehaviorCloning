# UR10e with Robotiq 2F-140

The 6-axis [UR10e](../../arms/ur10e/README.md) with the [Robotiq 2F-140](../../grippers/robotiq-2f140/README.md) gripper (140 mm).

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: one channel, as in the gripper pack.
- TCP: 0.17695 m along +Z of the gripper base, the centre of the pads when the gripper is open.

## Model

- The gripper sits on the real flange face, 116.7 mm after the origin of `wrist_3_link` ([UR DH parameters](https://www.universal-robots.com/articles/ur/application-installation/dh-parameters-for-calculations-of-kinematics-and-dynamics/)). The `attachment_site` of the source model is at 100 mm and would sink the coupling into the flange.
- The gripper mesh includes the 75 mm coupling, so there is no extra adapter ([Robotiq manual](https://s3.amazonaws.com/com-robotiq-website-prod-assets/website-assets/support_documents/document/2F-85_2F-140_General_PDF_20210623.pdf)).
- Total grip force 125 N, closing speed 250 mm/s. Gravity compensation is on for the arm.

## Limits

- Tactile fingertips and cameras of data collection robots are not modelled. The yaw of the gripper on such robots is not known.
- Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/universal-robots-ur10e-robotiq-2f140/manifest.json --source-root content/robots/assemblies/universal-robots-ur10e-robotiq-2f140 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

UR10e: MuJoCo Menagerie, BSD-3-Clause. 2F-140: BSD-3-Clause. Mount: [mount.json](mount.json).
