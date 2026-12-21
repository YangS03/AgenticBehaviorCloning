# Robotiq 2F-85

A parallel gripper with 85 mm stroke. Packs with this gripper on an arm: see the [catalogue](../../../../docs/robots/CATALOG.md).

## Interface

- `gripper`: 0 (open) to 255 (closed), one channel for both fingers.
- Port `mount`: `iso9409-1-50-4-M6`.

Mass: 1.05 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/robotiq-2f85/manifest.json --source-root content/robots/grippers/robotiq-2f85 --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/robotiq_2f85), BSD-2-Clause. Force and speed calibration: [provenance.json](provenance.json).
