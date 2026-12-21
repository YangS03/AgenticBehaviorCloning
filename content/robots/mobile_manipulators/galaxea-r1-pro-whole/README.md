# Galaxea R1 Pro

A wheeled robot with two 7-axis arms, a 4-axis torso and two G1Z parallel grippers (100 mm) on a base with three steered wheels. Mass 92.8 kg.

- Base only: [galaxea-r1-pro](../../mobile_bases/galaxea-r1-pro/README.md)
- Without end effectors: [galaxea-r1-pro-whole-nohand](../galaxea-r1-pro-whole-nohand/README.md)
- End effector only: [galaxea-g1z-gripper](../../grippers/galaxea-g1z-gripper/README.md)

The base moves in every direction by wheel forces (`physics/swerve`). Grip force 49 N. Channels and TCP frames: [semantics.json](semantics.json).

## Limits

- The model weighs 33 kg less than the robot: the vendor states [126 kg with battery](https://docs.galaxea-dynamics.com/R1Pro/en/docs/2026/). The vendor description has no battery and no electronics in the base; the pack does not invent them.
- Verified physics timestep: 1.667 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `drive.turn.wheel_load`.

## Use

`ars robots prepare content/robots/mobile_manipulators/galaxea-r1-pro-whole/manifest.json --source-root content/robots/mobile_manipulators/galaxea-r1-pro-whole --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[robot_descriptions](https://github.com/userguide-galaxea/robot_descriptions/tree/a19269bcff8c7924dbdf205184f2934f835d60b8/r1pro_description/r1pro_g1z_2026_description). `package.xml` says BSD; the repository has no licence file.
