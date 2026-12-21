# Galaxea G1Z gripper

The end effector of the [Galaxea R1 Pro](../../mobile_manipulators/galaxea-r1-pro-whole/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/galaxea-r1-pro-whole-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `gripper`: one channel for both fingers.
- Port `mount`, standard `galaxea:r1-pro-wrist`.

Mass: 0.312 kg.

## Limits

Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/grippers/galaxea-g1z-gripper/manifest.json --source-root content/robots/grippers/galaxea-g1z-gripper --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[userguide-galaxea/robot_descriptions](https://github.com/userguide-galaxea/robot_descriptions/tree/a19269bcff8c7924dbdf205184f2934f835d60b8/r1pro_description/r1pro_g1z_2026_description), `package.xml` says BSD; the repository has no licence file.
