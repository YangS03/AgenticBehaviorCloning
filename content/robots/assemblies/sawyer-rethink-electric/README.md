# Rethink Sawyer with electric gripper

The 7-axis [Rethink Sawyer](../../arms/sawyer/README.md) arm with the [Rethink electric gripper](../../grippers/rethink-electric-gripper/README.md).

## Interface

- `arm`: 7 joint position targets (rad).
- `gripper`: one channel for both fingers, as in the gripper pack.
- TCP frames: `default`.

The mount between arm and gripper is in [mount.json](mount.json).

## Limits

Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/sawyer-rethink-electric/manifest.json --source-root content/robots/assemblies/sawyer-rethink-electric --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Both Apache-2.0. Components and references: [provenance.json](provenance.json).
