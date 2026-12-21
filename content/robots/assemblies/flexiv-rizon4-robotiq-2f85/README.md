# Flexiv Rizon 4 with Robotiq 2F-85

The 7-axis [Flexiv Rizon 4](../../arms/flexiv-rizon4/README.md) arm with the [Robotiq 2F-85](../../grippers/robotiq-2f85/README.md) gripper.

## Interface

- `arm`: 7 joint position targets (rad).
- `gripper`: one channel for both fingers, as in the gripper pack.
- TCP frames: `default`.

The mount between arm and gripper is in [mount.json](mount.json).

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `grasp`.

## Use

`ars robots prepare content/robots/assemblies/flexiv-rizon4-robotiq-2f85/manifest.json --source-root content/robots/assemblies/flexiv-rizon4-robotiq-2f85 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Rizon 4: Apache-2.0. Robotiq 2F-85: BSD-2-Clause. Components and references: [provenance.json](provenance.json).
