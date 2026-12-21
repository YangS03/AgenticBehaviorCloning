# UFACTORY xArm6 with xArm Gripper

The 6-axis [xArm6](../../arms/ufactory-xarm6/README.md) with the [xArm Gripper G1](../../grippers/ufactory-xarm-gripper/README.md), mounted as in the vendor description: coaxial, without offset or rotation.

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: one channel, as in the gripper pack.
- TCP: the vendor `link_tcp`.

## Limits

- A tall object can hit the palm: at 66 mm opening the pads are only about 46 mm in front of it.
- Cameras are not included.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.return`.

## Use

`ars robots prepare content/robots/assemblies/ufactory-xarm6-gripper/manifest.json --source-root content/robots/assemblies/ufactory-xarm6-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[xarm_ros2](https://github.com/xArm-Developer/xarm_ros2/tree/ac736c92b02de7ca7e0be6f737d77d46707464d8), BSD-3-Clause. Mount: [mount.json](mount.json).
