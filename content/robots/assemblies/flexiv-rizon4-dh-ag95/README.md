# Flexiv Rizon 4 with DH AG-95

The 7-axis [Flexiv Rizon 4](../../arms/flexiv-rizon4/README.md) arm with the [DH AG-95](../../grippers/dh-ag95/README.md) gripper.

## Interface

- `arm`: 7 joint position targets (rad).
- `gripper`: one channel for both fingers, as in the gripper pack.
- TCP frames: `default`.

The mount between arm and gripper is in [mount.json](mount.json).

## Limits

Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`.

## Use

`ars robots prepare content/robots/assemblies/flexiv-rizon4-dh-ag95/manifest.json --source-root content/robots/assemblies/flexiv-rizon4-dh-ag95 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Rizon 4: Apache-2.0. AG-95: `package.xml` says BSD; the repository has no licence file. Components and references: [provenance.json](provenance.json).
