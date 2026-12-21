# Franka FR3 Duo on a column, bare flanges

Two 7-axis FR3 v2 arms on one mount on a column; the mount is 0.914 m above the floor. The column has a bracket for a head camera (site `head_camera`). For a table top: [franka-fr3-duo-nohand](../franka-fr3-duo-nohand/README.md). With two Franka Hands: [franka-fr3-duo-spine](../franka-fr3-duo-spine/README.md).

## Interface

- `left`, `right`: 7 joint position targets each (rad).
- TCP `left`, `right`: the flange faces, 0.107 m along +Z of `link7`; not calibrated grasp points.
- Ports `left_flange`, `right_flange`: `iso9409-1-50-4-M6`, rated load 3 kg. The hole pattern of the base is not published.
- `home`: both arms (0, 0, 0, −π/2, 0, π/2, −π/4).

## Model

- Torque limits 87 and 12 N·m; speed limits as for [franka-fr3-v2](../../arms/franka-fr3-v2/README.md).
- Gravity compensation is on for both arms, as in the Franka controller.

## Limits

Verified physics timestep: 1.25 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/franka-fr3-duo-spine-nohand/manifest.json --source-root third_party/mujoco_menagerie --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/franka_fr3_duo) `fr3_duo_with_spine.xml`, [Apache-2.0](../../../../third_party/mujoco_menagerie/franka_fr3_duo/LICENSE).
