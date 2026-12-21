# KUKA LBR iiwa 14 with Robotiq 2F-85

The 7-axis [KUKA LBR iiwa 14](../../arms/kuka-iiwa-14/README.md) arm with the [Robotiq 2F-85](../../grippers/robotiq-2f85/README.md) gripper.

## Interface

- `arm`: 7 joint position targets (rad).
- `gripper`: one channel for both fingers, as in the gripper pack.

The mount between arm and gripper is in [mount.json](mount.json).

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`.

## Use

`ars robots prepare content/robots/assemblies/kuka-iiwa-14-robotiq-2f85/manifest.json --source-root content/robots/assemblies/kuka-iiwa-14-robotiq-2f85 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

iiwa 14: BSD-3-Clause. Robotiq 2F-85: BSD-2-Clause. Components and references: [provenance.json](provenance.json).
