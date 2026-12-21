# Robotiq 2F-140

A parallel gripper with 140 mm stroke and 125 N grip force. On the UR10e: [universal-robots-ur10e-robotiq-2f140](../../assemblies/universal-robots-ur10e-robotiq-2f140/README.md).

## Interface

- `gripper`: drive angle (rad); 0 is open, 0.7565 is closed.
- TCP: 176.95 mm above the mounting plane, the centre of the pads.

## Model

- One force-limited position servo drives both fingers by a tendon. It saturates about 1 mm before the target, so the grip force does not depend on the object width ([how the force setting works](https://blog.robotiq.com/knowledge/how-works-the-force-for-the-grippers-5-1736280826249)).
- The sum of both finger forces is 110 to 140 N over the stroke; the rated value is 125 N ±15 %. Closing speed up to 250 mm/s.
- The mass is scaled to 1.025 kg with coupling; its distribution is inferred.
- The pads follow the [manual](https://s3.amazonaws.com/com-robotiq-website-prod-assets/website-assets/support_documents/document/2F-85_2F-140_General_PDF_20210623.pdf): 27 × 65.5 × 7.8 mm, friction 1 with torsional friction.

## Limits

- Fingertips with tactile sensors or cameras are not modelled.
- A tall object can hit the inner links when it is grasped at the centre: at 66 mm width keep it below about 80 mm.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/robotiq-2f140/manifest.json --source-root content/robots/grippers/robotiq-2f140 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[ros2_robotiq_gripper](https://github.com/PickNikRobotics/ros2_robotiq_gripper/tree/a74d007d8f2f06dc6a503ad21038ba869d4999a6), BSD-3-Clause. Files: [SOURCE.md](SOURCE.md). Calibration: [provenance.json](provenance.json). [Product sheet](https://robotiq.com/hubfs/Product-sheets/Adaptive%20Grippers/Product-sheet-Adaptive-Grippers-EN.pdf).
