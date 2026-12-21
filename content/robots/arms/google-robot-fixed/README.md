# Google Robot on a fixed base

The 7-axis arm and gripper of the Google Robot used in RT-1. The wheels, the base and the head are fixed, and there is no camera output.

## Interface

- `arm`: `arm_0` to `arm_6` (rad).
- `gripper`: symmetric finger angle (rad); 0.01 is open, 1.3 is closed.
- TCP `grasp_tcp`: 0.13 m along +Z of `link_gripper`.

## Model

- One actuator drives both fingers, as in [RT-1](https://robotics-transformer1.github.io/); force limit ±60 N·m.
- Finger damping, friction and armature are inferred from the finger mass, because the upstream values let the wrist return inaccurately.
- The arm gains are inferred. Gravity compensation is that of the upstream model; no controller document confirms it.

## Limits

- The difference from the RT-1 hardware is not calibrated.
- Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `hold`.

## Use

`ars robots prepare content/robots/arms/google-robot-fixed/manifest.json --source-root content/robots/arms/google-robot-fixed --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie google_robot](https://github.com/google-deepmind/mujoco_menagerie/tree/main/google_robot), [Apache-2.0](../../../../third_party/mujoco_menagerie/google_robot/LICENSE).
