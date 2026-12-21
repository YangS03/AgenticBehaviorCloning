# Unitree Z1 with Dex1-1

The 6-axis [Unitree Z1](../../arms/unitree-z1/README.md) with the [Dex1-1](../../grippers/unitree-dex1-1/README.md) gripper.

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: 0 is closed, 1 is open. The gripper values of the Unitree Z1 datasets work without conversion.
- TCP: middle of the fingertips, 0.19916 m along +X of `link06`. The controller of the vendor uses 0.15 m, which is not at the fingertips.

Two arms, as in the [Z1 dual-arm data](https://huggingface.co/datasets/unitreerobotics/Z1_Dual_Dex1_FoldClothes_Dataset): two instances about 60 cm apart (y = ±0.3 m), facing the same way. The scene sets the distance.

## Model

- The gripper sits on the flange face of the [vendor URDF](https://github.com/unitreerobotics/unitree_ros/blob/157ff950351e5f535e03c5d85a16b7d594b3dbcc/robots/z1_description/xacro/z1.urdf), 0.051 m along +X of `link06`, without an adapter. It opens along Y of `link06`, with the camera on top (inferred from dataset images).
- Gravity compensation is on for the arm and the gripper. The gains of the arm are the defaults of the Z1 SDK, see [unitree-z1](../../arms/unitree-z1/README.md).

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/unitree-z1-dex1/manifest.json --source-root content/robots/assemblies/unitree-z1-dex1 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

Z1 (MuJoCo Menagerie) and Dex1-1: BSD-3-Clause. Mount: [mount.json](mount.json).
