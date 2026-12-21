# Franka FR3 Duo on a column

Two 7-axis FR3 v2 arms on a column, each with a [Franka Hand](../../grippers/franka-hand/README.md). The arms alone: [franka-fr3-duo-spine-nohand](../franka-fr3-duo-spine-nohand/README.md).

## Interface

- `left`, `right`: 7 joint position targets each (rad).
- `left_gripper`, `right_gripper`: 0 (closed) to 255 (open), 0 to 0.04 m per finger.
- TCP `left_tcp`, `right_tcp`: 0.1034 m along +Z of the hand; `default` is `right`.

Grip force 70 N. Gravity compensation is on, as for the arms alone.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/franka-fr3-duo-spine/manifest.json --source-root content/robots/assemblies/franka-fr3-duo-spine --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

The pack is generated from [composition.json](composition.json) by `ars robots compose-tree`.

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/franka_fr3_duo) and its Franka Hand, both Apache-2.0. The meshes are read from the submodule.
