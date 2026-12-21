# I2RT YAM with the linear 4310 gripper, upstream values

The 6-axis I2RT YAM arm with the linear_4310 gripper as in MuJoCo Menagerie `i2rt_yam/yam_linear_4310.xml`. For the parameters of the real controller use [yam-v1-linear-4310](../yam-v1-linear-4310/README.md).

## Interface

- `arm`: 6 joint position targets (rad).
- `gripper`: the upstream gripper input, not normalised. Its value at `home` is −0.005.
- TCP `default`: the upstream site `grasp_site`.

## Limits

- The wrist camera is declared but gives no image.
- Verified physics timestep: 5 ms ([timestep_checks.json](timestep_checks.json)). Checks that fail even at the finest tested timestep: `actuation.rest`, `hold`, `sweep`.

## Use

`ars robots prepare content/robots/arms/yam-linear-4310/manifest.json --source-root third_party/mujoco_menagerie --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

A complete scene: [yam-linear-4310.json](../../../../examples/mobile-robots/multi_robots/scenes/yam-linear-4310.json).

## Source and licence

[MuJoCo Menagerie](../../../../third_party/mujoco_menagerie/i2rt_yam), [licence](../../../../third_party/mujoco_menagerie/i2rt_yam/LICENSE).
