# Hello Robot Stretch 3 on a fixed base

Stretch 3 with fixed wheels and the screw-on fingertips of the Dobb-E stick. Lift, telescopic arm, three-axis wrist, head and gripper move.

## Interface

- `lift` (m, 0 to 1.1); `arm`: total extension of the four segments (m, 0 to 0.52).
- `wrist_yaw`, `wrist_pitch`, `wrist_roll`; `head_pan`, `head_tilt` (rad).
- `gripper`: slider (m, −0.02 to 0.04); the fingertips meet near 0.
- TCP site `tcp` in `link_grasp_center`.

## Model

- The model starts from the Menagerie Stretch 3. The wheel joints are removed; `home` has the lift at 0.6 m and the arm at 0.1 m.
- Force limits: lift 70 N, arm 56 N, wrist 1.9, 10.6, 4.1 N·m, gripper 100 N (inferred).
- The wrist gains are converted from the vendor [servo settings](https://github.com/hello-robot/stretch_body/blob/master/body/stretch_body/robot_params_SE3.py) (inferred). There is no gravity compensation except a constant lift force, so the wrist pitch sags by about 2.5°, as on the real robot.
- Total mass 23.7 kg; the vendor states 24.5 kg.

## Limits

- There is no TCP inverse kinematics: the solver needs one actuator per joint, but one actuator drives the four arm segments.
- The Dobb-E data were recorded on a Stretch RE1 with DexWrist, whose links and cameras differ.
- No physics timestep is verified: every tested timestep fails a check ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.health`, `actuation.rest`, `actuation.return`, `hold`, `sweep`.

## Use

`ars robots prepare content/robots/arms/hello-robot-stretch-3-fixed/manifest.json --source-root content/robots/arms/hello-robot-stretch-3-fixed --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/hello_robot_stretch_3/README.md), Apache-2.0. Fingertips: [Dobb-E](https://github.com/notmahi/dobb-e/tree/cf06a27e180625754c3508411117c157c615a2a7/hardware), MIT. Files: [SOURCE.md](SOURCE.md).
