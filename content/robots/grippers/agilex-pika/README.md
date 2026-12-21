# AgileX Pika gripper

The robot version of the AgileX Pika parallel gripper (95 mm). The hand-held version is not included.

## Interface

`gripper`: travel per finger (m); 0 is open (94 mm), 0.047 is closed.

## Model

- Mass 0.69 kg (vendor). The URDF has no cameras and electronics; the difference is added to the base (inferred).
- Grip force 19.6 N per finger (2 kgf). Closing speed 0.1 m/s per finger (inferred; the vendor publishes none).
- Finger friction 0.7; contact values of the Menagerie Robotiq 2F-85.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/agilex-pika/manifest.json --source-root content/robots/grippers/agilex-pika --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[pika_ros](https://github.com/agilexrobotics/pika_ros), BSD-3-Clause. Files: [SOURCE.md](SOURCE.md).
