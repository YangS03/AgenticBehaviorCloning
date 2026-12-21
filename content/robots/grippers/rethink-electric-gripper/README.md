# Rethink electric gripper

The electric parallel gripper of Baxter and Sawyer. On the Sawyer arm: [sawyer-rethink-electric](../../assemblies/sawyer-rethink-electric/README.md).

## Interface

- `gripper`: travel per finger (m); 0 is closed, 0.0208 is open. One channel drives both fingers.

Mass: 0.47 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/rethink-electric-gripper/manifest.json --source-root content/robots/grippers/rethink-electric-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[intera_common](https://github.com/RethinkRobotics/intera_common/blob/a298fec02b8300e23841085a73c2039261c3d43c/intera_tools_description/urdf/electric_gripper/rethink_electric_gripper.xacro), Apache-2.0. Files: [SOURCE.md](SOURCE.md).
