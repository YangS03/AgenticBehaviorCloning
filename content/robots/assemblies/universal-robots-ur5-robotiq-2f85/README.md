# UR5 (CB3) with Robotiq 2F-85

The 6-axis [UR5](../../arms/ur5/README.md) with the [Robotiq 2F-85](../../grippers/robotiq-2f85/README.md) gripper on the standard flange.

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: one channel for both fingers. The gripper opens along X of `tool0`.

The gripper mesh includes the 13.9 mm of the AGC-CPL-062-002 coupling, so there is no extra adapter ([manual](https://assets.robotiq.com/website-assets/support_documents/document/2F-85_2F-140_Instruction_Manual_CB-Series_PDF_20190227.pdf), figure 6-6).

## Limits

- Cameras and camera brackets are not modelled. The gripper may be turned by 180° on a given robot.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`.

## Use

`ars robots prepare content/robots/assemblies/universal-robots-ur5-robotiq-2f85/manifest.json --source-root content/robots/assemblies/universal-robots-ur5-robotiq-2f85 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

UR5: BSD-3-Clause. Robotiq 2F-85: BSD-2-Clause. The source of each mount value is in [mount.json](mount.json).
