# RealMan RM75-B with AgileX Pika

The 7-axis [RealMan RM75-B](../../arms/realman-rm75b/README.md) with the robot version of the [AgileX Pika](../../grippers/agilex-pika/README.md) gripper, as in [TacRich-Manip](https://huggingface.co/datasets/Tachin-TachinTech/TacRich-Manip).

## Interface

- `arm`: 7 joint position targets (rad).
- `gripper`: as in the gripper pack.
- TCP: 0.2 m after the flange, turned by +40° about Z (dataset card).

Total mass 8.47 kg.

## Limits

- The tactile fingertips and the wrist camera of the dataset robot are not modelled.
- The yaw of the gripper mesh and the adapter without thickness are inferred.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `sweep`.

## Use

`ars robots prepare content/robots/assemblies/realman-rm75b-pika/manifest.json --source-root content/robots/assemblies/realman-rm75b-pika --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

RM75-B: Apache-2.0. Pika: BSD-3-Clause. Mount: [mount.json](mount.json).
