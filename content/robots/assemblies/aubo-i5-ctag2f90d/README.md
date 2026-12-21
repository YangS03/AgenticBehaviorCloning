# AUBO i5 with CTAG2F90-D

The 6-axis [AUBO i5](../../arms/aubo-i5/README.md) with the [ChangingTek CTAG2F90-D](../../grippers/changingtek-ctag2f90d/README.md) gripper. Datasets such as [LIBERO-lerobotv21-auboi5h](https://huggingface.co/datasets/cindysung/LIBERO-lerobotv21-auboi5h) use the i5H, a different arm.

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: drive angle (rad); 0 is open (90 mm), 0.91 is closed.
- TCP: between the outer finger faces when open, z = 0.205 m in the gripper base.

Total mass 24.41 kg. Gravity compensation is on for the links, not for the load: an extra 5 kg lowers the TCP by 42 mm at `home`.

## Limits

- The gripper sits on a 10 mm adapter plate. Its thickness and the yaw of the gripper are inferred.
- Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/assemblies/aubo-i5-ctag2f90d/manifest.json --source-root content/robots/assemblies/aubo-i5-ctag2f90d --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

AUBO i5: BSD-3-Clause and BSD. CTAG2F90-D: BSD-2-Clause. Mount: [mount.json](mount.json).
