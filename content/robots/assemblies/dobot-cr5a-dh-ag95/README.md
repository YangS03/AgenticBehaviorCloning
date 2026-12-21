# Dobot CR5A with DH AG-95

The 6-axis [Dobot CR5A](../../arms/dobot-cr5a/README.md) with the [DH AG-95](../../grippers/dh-ag95/README.md) gripper. The joint names agree with the dataset [CR5A-Pick_Orange](https://huggingface.co/datasets/Dobot-Official/CR5A-Pick_Orange).

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: drive angle (rad); 0 is open (96 mm), 0.6396 is closed.
- TCP: between the fingertips when open, z = 0.18414 m in the gripper base.

Total mass 26.07 kg. Gravity compensation is on for the links, not for the load.

## Limits

- The gripper sits on a 10 mm adapter plate. Its thickness and the yaw of the gripper are inferred.
- Verified physics timestep: 1 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/dobot-cr5a-dh-ag95/manifest.json --source-root content/robots/assemblies/dobot-cr5a-dh-ag95 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

CR5A: MIT. AG-95: `package.xml` says BSD; the repository has no licence file. Mount: [mount.json](mount.json).
